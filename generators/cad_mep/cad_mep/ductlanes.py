"""Полосы воздуховодов в коридоре с учётом ширины короба (v16).

Коридорные деревья вентиляции и горизонтали ДП смещаются от оси коридора. Раньше смещение было
постоянным по слою (VZH −550, МО −400 мм) при ширине короба 400 мм: короба соседних систем и
разных сетей одного слоя накладывались друг на друга. Теперь смещение выбирается из кандидатов
с шагом «ширина короба + vent_lane_gap_mm»: наименьшее наложение в плане с уже проложенными
коробами на той же отметке, затем — наименьший выход полосы за проходимую область (в стену),
затем — ближе к смещению слоя.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from cad_mep.result import Line3D, Pt
from cad_mep.routes3d import default_duct_w, parse_size
from cad_mep.treeoff import offset_tree

if TYPE_CHECKING:
    from cad_mep.systems import Planner

# слои коробов: вентиляция и противодымная вентиляция
DUCT_LAYERS = (
    "M-OV-VZH",
    "M-OV-MO",
    "M-OV-VMOP",
    "M-OV-PMOP",
    "M-OV-TR",
    "M-PD-DU",
    "M-PD-KDU",
    "M-PD-DP",
)
OUTSIDE_STEP_MM = 100.0


def duct_width(pl: Planner, ln: Line3D) -> float:
    """Ширина короба в плане: сечение линии, иначе стояка по реестру, иначе умолчание.

    Ввод в квартиру (линия вентиляции с номером квартиры) — круглая труба vent_leadin_dn_mm.
    """
    if ln.apt is not None and ln.layer.startswith("M-OV-") and ln.kind != "riser":
        return pl.p.num("vent_leadin_dn_mm")
    for size in (ln.size, ln.stack_size):
        parsed = parse_size(size)
        if parsed is not None:
            return float(parsed[1])
    return float(default_duct_w(ln.layer, pl.p))


def footprints(pl: Planner, z: float) -> list[Polygon]:
    """Проложенные горизонтальные участки коробов, чей габарит по высоте пересекает отметку z."""
    h = pl.p.num("vent_duct_h_mm")
    out: list[Polygon] = []
    for ln in pl.res.lines:
        if ln.layer not in DUCT_LAYERS or ln.kind == "riser":
            continue
        w = duct_width(pl, ln)
        for a, b in pairwise(ln.pts):
            if abs(a[2] - b[2]) > 1.0 or abs(a[2] - z) >= h:
                continue
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 1.0:
                continue
            poly = LineString([a[:2], b[:2]]).buffer(w / 2, cap_style="flat")
            if isinstance(poly, Polygon) and not poly.is_empty:
                out.append(poly)
    return out


def _outside_mm(pl: Planner, chains: Sequence[Sequence[Pt]]) -> float:
    """Длина полосы вне проходимой области сетки (в стене или за пределами помещений), мм."""
    rg = pl.rg
    total = 0.0
    for ch in chains:
        for a, b in pairwise(ch):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, math.ceil(seg / OUTSIDE_STEP_MM))
            for i in range(n):
                t = (i + 0.5) / n
                iy = int((a[1] + (b[1] - a[1]) * t) // rg.step)
                ix = int((a[0] + (b[0] - a[0]) * t) // rg.step)
                inside = 0 <= iy < rg.pas.shape[0] and 0 <= ix < rg.pas.shape[1]
                if not inside or not rg.pas[iy, ix]:
                    total += seg / n
    return total


def _overlap_mm2(chains: Sequence[Sequence[Pt]], width: float, tree: STRtree | None) -> float:
    if tree is None:
        return 0.0
    polys = [
        LineString(ch).buffer(width / 2, cap_style="flat", join_style="mitre")
        for ch in chains
        if len(ch) >= 2
    ]
    if not polys:
        return 0.0
    mine = unary_union(polys)
    hits = [tree.geometries[int(i)] for i in tree.query(mine)]
    if not hits:
        return 0.0
    return float(mine.intersection(unary_union(hits)).area)


def candidates(pl: Planner, base: float, width: float, extra: Sequence[float] = ()) -> list[float]:
    """Смещения-кандидаты: смещение слоя, extra и сдвиги на шаг «ширина + зазор» в обе стороны."""
    pitch = width + pl.p.num("vent_lane_gap_mm")
    out = [base, *extra]
    for k in range(1, pl.p.count("vent_lane_try_steps") + 1):
        out += [base + k * pitch, base - k * pitch]
    seen: list[float] = []
    for v in out:
        if all(abs(v - s) > 1.0 for s in seen):
            seen.append(v)
    return seen


def best_offset(
    pl: Planner,
    chains: Sequence[Sequence[Pt]],
    root: Pt,
    width: float,
    z: float,
    offsets: Sequence[float],
    base: float,
    reject: Sequence[bool] = (),
) -> float | None:
    """Смещение из offsets с наименьшим наложением, выходом в стену и отходом от base.

    reject[i] — кандидат i не годится (новые пересечения со своей сетью). Все отвергнуты — None.
    """
    placed = footprints(pl, z)
    tree = STRtree(placed) if placed else None
    best: tuple[float, float, float, float] | None = None
    for i, off in enumerate(offsets):
        if i < len(reject) and reject[i]:
            continue
        shifted = offset_tree(chains, root, off, False) if abs(off) > 1e-6 else list(chains)
        overlap = _overlap_mm2(shifted, width, tree)
        # наложение и выход в стену — в одних единицах (мм²): выход × ширина короба
        bad = overlap + _outside_mm(pl, shifted) * width
        key = (round(bad / 10000.0), abs(off - base), off, 0.0)
        if best is None or key < best:
            best = key
    return None if best is None else best[2]


# кто уходит вниз на пересечении: больший ранг; при равенстве — линия, проложенная позже
DIP_RANK = {
    "M-OV-VZH": 0,
    "M-PD-DU": 0,
    "M-PD-KDU": 0,
    "M-OV-VMOP": 1,
    "M-OV-PMOP": 1,
    "M-OV-TR": 1,
    "M-OV-MO": 2,
    "M-PD-DP": 2,
}


def _near_vertex(p: Pt, pts: Sequence[tuple[float, float, float]], tol: float) -> bool:
    return any(math.hypot(p[0] - q[0], p[1] - q[1]) <= tol for q in pts)


def dip_crossings(pl: Planner) -> int:
    """«Утки» на пересечениях коробов в плане (v16): короб младшей системы уходит вниз.

    Коридорные короба вентиляции и ДП идут на одной отметке оси; там, где их оси пересекаются
    в плане (не в общей вершине — тройники одной сети не трогаются), линия младшей системы
    (DIP_RANK; при равенстве — проложенная позже) опускается на vent_duct_h_mm + vent_tier_gap_mm
    на ширину встречного короба плюс зазор с каждой стороны, вертикальными участками. Остальная
    трасса остаётся на своей отметке (проход над дверями не меняется). Возвращает число уток.
    """
    h = pl.p.num("vent_duct_h_mm")
    gap = pl.p.num("vent_lane_gap_mm")
    drop = h + pl.p.num("vent_tier_gap_mm")
    lines = [
        ln
        for ln in pl.res.lines
        if ln.layer in DUCT_LAYERS and ln.kind != "riser" and ln.apt is None and len(ln.pts) >= 2
    ]
    order = {id(ln): k for k, ln in enumerate(lines)}
    dips: dict[int, list[tuple[int, float, float]]] = {}  # линия -> (сегмент, t мм, полуширина)
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            if a.net is not None and a.net == b.net and a.layer == b.layer:
                continue
            low, high = (
                (b, a)
                if (DIP_RANK.get(b.layer, 1), order[id(b)])
                > (DIP_RANK.get(a.layer, 1), order[id(a)])
                else (a, b)
            )
            w_high = duct_width(pl, high)
            for si, (p, q) in enumerate(pairwise(low.pts)):
                if abs(p[2] - q[2]) > 1.0:
                    continue
                seg = LineString([p[:2], q[:2]])
                if seg.length < 1.0:
                    continue
                for r, s in pairwise(high.pts):
                    if abs(r[2] - s[2]) > 1.0 or abs(r[2] - p[2]) >= h:
                        continue
                    hit = seg.intersection(LineString([r[:2], s[:2]]))
                    if not isinstance(hit, Point):
                        continue
                    pt = (float(hit.x), float(hit.y))
                    if _near_vertex(pt, low.pts, 5.0) or _near_vertex(pt, high.pts, 5.0):
                        continue
                    dips.setdefault(id(low), []).append(
                        (si, float(seg.project(hit)), w_high / 2 + gap)
                    )
    count = 0
    for ln in lines:
        found = dips.get(id(ln))
        if not found:
            continue
        ln.pts = _apply_dips(ln.pts, found, drop)
        count += len(found)
    if count:
        pl.issue(
            "vent_duct_dip",
            f"справка: пересечений коробов в плане {count} — короб младшей системы уходит вниз "
            f"«уткой» на {drop:.0f} мм на ширину встречного короба (уточнить в РД)",
        )
    return count


def _apply_dips(
    pts: list[tuple[float, float, float]], dips: list[tuple[int, float, float]], drop: float
) -> list[tuple[float, float, float]]:
    """Вставить утки в сегменты линии: (сегмент, положение вдоль него, полуширина)."""
    by_seg: dict[int, list[tuple[float, float]]] = {}
    for si, t, half in dips:
        by_seg.setdefault(si, []).append((t, half))
    out: list[tuple[float, float, float]] = [pts[0]]
    for si in range(len(pts) - 1):
        p, q = pts[si], pts[si + 1]
        length = math.hypot(q[0] - p[0], q[1] - p[1])
        spans: list[tuple[float, float]] = []
        for t, half in sorted(by_seg.get(si, [])):
            lo, hi = max(t - half, 0.0), min(t + half, length)
            if spans and lo <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
            else:
                spans.append((lo, hi))
        ux, uy = ((q[0] - p[0]) / length, (q[1] - p[1]) / length) if length > 0 else (0.0, 0.0)
        z = p[2]
        for lo, hi in spans:
            a = (p[0] + ux * lo, p[1] + uy * lo)
            b = (p[0] + ux * hi, p[1] + uy * hi)
            out += [
                (a[0], a[1], z),
                (a[0], a[1], z - drop),
                (b[0], b[1], z - drop),
                (b[0], b[1], z),
            ]
        out.append(q)
    clean: list[tuple[float, float, float]] = []
    for v in out:
        if not clean or math.dist(v, clean[-1]) > 1e-6:
            clean.append(v)
    return clean
