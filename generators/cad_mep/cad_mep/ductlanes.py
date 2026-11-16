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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from cad_mep.clearance import envelope_mm
from cad_mep.params import Params
from cad_mep.result import Line3D, Pt
from cad_mep.routes3d import default_duct_w, half_extent, parse_size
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


def _self_overlap_mm2(chains: Sequence[Sequence[Pt]], width: float) -> float:
    """Наложение цепочек одного дерева друг на друга сверх стыка, мм² (v16.3).

    При смещении дерева на линию, где кончаются ветки (дверные узлы у стены коридора), ветка
    ложится вдоль своей же магистрали. Пара цепочек, сходящихся в общей точке (тройник, отвод),
    перекрывается на стыке не больше width²: это не наложение.
    """
    polys = [
        (LineString(ch).buffer(width / 2, cap_style="flat", join_style="mitre"), ch)
        for ch in chains
        if len(ch) >= 2
    ]
    total = 0.0
    for k, (pa, ca) in enumerate(polys):
        for pb, cb in polys[k + 1 :]:
            if not pa.intersects(pb):
                continue
            area = float(pa.intersection(pb).area)
            ends = (ca[0], ca[-1], cb[0], cb[-1])
            touch = any(
                LineString(other).distance(Point(e)) < 1.0
                for e, other in ((ends[0], cb), (ends[1], cb), (ends[2], ca), (ends[3], ca))
            )
            total += max(0.0, area - width * width) if touch else area
    return total


def candidates(pl: Planner, base: float, width: float, extra: Sequence[float] = ()) -> list[float]:
    """Смещения-кандидаты: смещение слоя, extra, сдвиги на шаг «ширина + зазор» в обе стороны и
    (v16.2) плотный перебор поперёк коридора от −vent_lane_sweep_mm до +vent_lane_sweep_mm с шагом
    vent_lane_sweep_step_mm: свободная полоса между уже проложенными коробами находится, даже
    если она не кратна шагу от смещения слоя."""
    pitch = width + pl.p.num("vent_lane_gap_mm")
    out = [base, *extra]
    for k in range(1, pl.p.count("vent_lane_try_steps") + 1):
        out += [base + k * pitch, base - k * pitch]
    sweep, sstep = pl.p.num("vent_lane_sweep_mm"), pl.p.num("vent_lane_sweep_step_mm")
    out += [k * sstep for k in range(-math.floor(sweep / sstep), math.floor(sweep / sstep) + 1)]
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
    reject: Callable[[float], bool] | None = None,
) -> float | None:
    """Смещение из offsets с наименьшим наложением, выходом в стену и отходом от base.

    reject(off) — кандидат не годится (новые пересечения со своей сетью); проверяется по порядку
    качества, до первого годного. Все отвергнуты — None.
    """
    placed = footprints(pl, z)
    tree = STRtree(placed) if placed else None
    keys: list[tuple[int, int, float, float]] = []
    for off in offsets:
        shifted = offset_tree(chains, root, off, False) if abs(off) > 1e-6 else list(chains)
        overlap = _overlap_mm2(shifted, width, tree) + _self_overlap_mm2(shifted, width)
        # наложение и выход в стену — в одних единицах (мм²): выход × ширина короба
        bad = overlap + _outside_mm(pl, shifted) * width
        # косой отрезок (ветка, идущая назад вдоль родителя, ушла на другую сторону) — в конец
        skew = 1 if abs(off) > 1e-6 and _diagonal(shifted) else 0
        keys.append((skew, round(bad / 10000.0), abs(off - base), off))
    for _skew, _bad, _dist, off in sorted(keys):
        if reject is None or not reject(off):
            return off
    return None


def _diagonal(chains: Sequence[Sequence[Pt]]) -> bool:
    """Есть косой отрезок (не по осям) — так бывает, если ветка-продолжение ушла с полосы."""
    return any(
        abs(b[0] - a[0]) > 1.0 and abs(b[1] - a[1]) > 1.0 for ch in chains for a, b in pairwise(ch)
    )


def refine(
    pl: Planner,
    chains: Sequence[Sequence[Pt]],
    root: Pt,
    width: float,
    z: float,
    off: float,
    reject: Callable[[dict[int, float]], bool] | None = None,
) -> dict[int, float]:
    """Свои смещения веток дерева, которые при общем смещении off ложатся на чужие короба (v16.2).

    Общее смещение одно на дерево, а ветки разных систем идут по разным рядам сетки: часть
    веток остаётся на чужом коробе. Ветки — по убыванию наложения; для ветки перебирается
    плотный ряд смещений (vent_lane_sweep_mm), остальные — как есть. Берётся вариант с
    наименьшим наложением всего дерева (стыковка на тройниках меняет соседей) и выходом в стену,
    если он лучше хотя бы на vent_lane_refine_min_mm2, без косых отрезков и без новых
    пересечений со своей сетью (reject).
    """
    placed = footprints(pl, z)
    if not chains:
        return {}
    tree = STRtree(placed) if placed else None
    gain = pl.p.num("vent_lane_refine_min_mm2")
    sweep, sstep = pl.p.num("vent_lane_sweep_mm"), pl.p.num("vent_lane_sweep_step_mm")
    ring = [k * sstep for k in range(-math.floor(sweep / sstep), math.floor(sweep / sstep) + 1)]

    def score(per: dict[int, float]) -> tuple[float, list[list[Pt]]]:
        shifted = offset_tree(chains, root, off, False, per)
        own = _self_overlap_mm2(shifted, width)
        return _overlap_mm2(shifted, width, tree) + own + _outside_mm(pl, shifted) * width, shifted

    per: dict[int, float] = {}
    cur, shifted = score(per)
    if cur < gain:
        return {}

    def branch_bad(i: int) -> float:
        c = shifted[i]
        others = [o for j, o in enumerate(shifted) if j != i]
        mine = _self_overlap_mm2([c, *others], width) - _self_overlap_mm2(others, width)
        return _overlap_mm2([c], width, tree) + mine

    each = sorted(((branch_bad(i), i) for i in range(len(shifted))), reverse=True)
    for ov, i in each:
        if ov < gain:
            break
        mine = per.get(i, off)
        best_val, best_off = cur, mine
        for o in ring:
            if abs(o - mine) < 1.0:
                continue
            trial = {**per, i: o}
            val, sh = score(trial)
            if val + gain > best_val or _diagonal(sh):
                continue
            if reject is not None and reject(trial):
                continue
            best_val, best_off = val, o
        if best_off != mine:
            per[i], cur = best_off, best_val
    return per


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


def _junior(a: Line3D, b: Line3D, order: dict[int, int]) -> tuple[Line3D, Line3D]:
    """(кто уходит вниз, кто остаётся): больший DIP_RANK, при равенстве — проложенная позже."""
    if (DIP_RANK.get(b.layer, 1), order[id(b)]) > (DIP_RANK.get(a.layer, 1), order[id(a)]):
        return b, a
    return a, b


def _side_by_side(
    p: Sequence[float], q: Sequence[float], r: Sequence[float], s: Sequence[float], reach: float
) -> tuple[float, float] | None:
    """Общий отрезок двух параллельных участков по осям, чьи полосы перекрываются поперёк.

    reach — полусумма ширин коробов: оси ближе — короба лежат друг на друге. Возвращает
    (начало, конец) общего отрезка вдоль p→q в мм от p или None.
    """
    along_x = abs(q[1] - p[1]) < 1.0 and abs(s[1] - r[1]) < 1.0
    along_y = abs(q[0] - p[0]) < 1.0 and abs(s[0] - r[0]) < 1.0
    if not (along_x or along_y):
        return None
    k, c = (0, 1) if along_x else (1, 0)
    if abs(p[c] - r[c]) >= reach - 1.0:
        return None
    lo = max(min(p[k], q[k]), min(r[k], s[k]))
    hi = min(max(p[k], q[k]), max(r[k], s[k]))
    if hi <= lo:
        return None
    sign = 1.0 if q[k] >= p[k] else -1.0
    a, b = sorted(((lo - p[k]) * sign, (hi - p[k]) * sign))
    return a, b


def tier_side_by_side(pl: Planner) -> int:
    """Нижний ярус там, где короба легли друг на друга вдоль (v16.4).

    Полосы коридорных деревьев выбираются по очереди (best_offset): дерево, проложенное раньше,
    не уступает следующим, а встречные ветки одного дерева при общем смещении сходятся в одну
    полосу. Сдвиг полос меняет раскладку всего этажа, поэтому оставшиеся наложения вдоль
    решаются по месту, как пересечения (dip_crossings): на общем отрезке (у линий одной сети
    одного слоя — длиннее ширины большего короба: короче — стык) короб младшей системы уходит
    вниз на vent_duct_h_mm + vent_tier_gap_mm, с заходом vent_lane_gap_mm с каждой стороны.
    Остальная трасса остаётся на своей отметке. Возвращает число опущенных отрезков.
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
    width = {id(ln): duct_width(pl, ln) for ln in lines}
    found: dict[int, list[tuple[int, float, float]]] = {}
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            low, high = _junior(a, b, order)
            reach = (width[id(low)] + width[id(high)]) / 2
            # стык (отвод, тройник, переход) бывает только у линий одной сети одного слоя
            joint = a.layer == b.layer and a.net == b.net
            least = max(width[id(low)], width[id(high)]) if joint else 1.0
            for si, (p, q) in enumerate(pairwise(low.pts)):
                if abs(p[2] - q[2]) > 1.0:
                    continue
                for r, s in pairwise(high.pts):
                    if abs(r[2] - s[2]) > 1.0 or abs(r[2] - p[2]) >= h:
                        continue
                    span = _side_by_side(p, q, r, s, reach)
                    if span is None or span[1] - span[0] < least:
                        continue
                    mid, half = (span[0] + span[1]) / 2, (span[1] - span[0]) / 2 + gap
                    found.setdefault(id(low), []).append((si, mid, half))
    count = 0
    for ln in lines:
        spans = found.get(id(ln))
        if not spans:
            continue
        ln.pts = _apply_dips(ln.pts, spans, drop)
        count += len(spans)
    if count:
        pl.issue(
            "vent_duct_tier",
            f"справка: короба легли друг на друга вдоль на {count} отрезках — короб младшей "
            f"системы уходит на нижний ярус на {drop:.0f} мм на длину наложения (уточнить в РД)",
        )
    return count


def dip_crossings(pl: Planner) -> int:
    """«Утки» на пересечениях коробов в плане (v16): короб младшей системы уходит вниз.

    Коридорные короба вентиляции и ДП идут на одной отметке оси; там, где их оси пересекаются
    в плане (не в общей вершине — тройники одной сети не трогаются), линия младшей системы
    (DIP_RANK; при равенстве — проложенная позже) опускается на vent_duct_h_mm + vent_tier_gap_mm
    на ширину встречного короба плюс зазор с каждой стороны, вертикальными участками. Остальная
    трасса остаётся на своей отметке (проход над дверями не меняется). Возвращает число уток.

    v16.4: пересечение через вершину только одной из линий (короб проходит через тройник или
    отвод другой системы) — тоже пересечение; общая вершина обеих линий пропускается только у
    линий одного слоя, где сеть не различается (стык), а общий угол разных сетей — тоже
    пересечение (v16.4.1).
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
                    # общая вершина линий одного слоя без различения сетей — стык; через вершину
                    # одной линии или общий угол разных сетей — пересечение (v16.4, v16.4.1)
                    shared = _near_vertex(pt, low.pts, 5.0) and _near_vertex(pt, high.pts, 5.0)
                    one_net = low.layer == high.layer and None in (low.net, high.net)
                    if shared and one_net:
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


def duct_boxes(pl: Planner) -> list[tuple[Polygon, float, float]]:
    """Габариты коробов: полигон в плане и диапазон высот (низ, верх), мм.

    Горизонтальный участок — полоса с квадратными концами: угол поворота, тройник и торец
    короба заняты (v16.4.3; с плоскими концами квадрат угла оставался свободным, и вертикаль
    утки фреона вставала в отвод короба). Вертикальный участок (утка или нижний ярус короба,
    ductlanes.dip_crossings, tier_side_by_side) — квадрат сечения на всю высоту участка.
    """
    out: list[tuple[Polygon, float, float]] = []
    for ln in pl.res.lines:
        if ln.layer in DUCT_LAYERS and ln.kind != "riser":
            out += line_boxes(ln, pl.p)
    return out


def lane_extent(ln: Line3D, params: Params) -> tuple[float, float]:
    """Полугабарит линии: в плане и по высоте, мм.

    По высоте - не меньше половины габарита проверки высот (clearance.envelope_mm): утки и
    проверка считают одно и то же, иначе утка оказывается "впритык" по проверке.
    """
    half_w, half_h = half_extent(ln, params)
    return half_w, max(half_h, envelope_mm(params, ln) / 2)


def line_boxes(
    ln: Line3D, params: Params, *, skip_end_verticals: bool = False
) -> list[tuple[Polygon, float, float]]:
    """Габариты одной линии: полоса по горизонтальному участку, квадрат по вертикальному.

    skip_end_verticals — не брать вертикаль на первом и последнем участке линии: это спуск
    трубы из потолочного пространства (к узлу учёта, в квартиру), под ним не пройти.
    """
    out: list[tuple[Polygon, float, float]] = []
    half_w, half_h = lane_extent(ln, params)
    last = len(ln.pts) - 2
    for i, (a, b) in enumerate(pairwise(ln.pts)):
        flat = math.hypot(b[0] - a[0], b[1] - a[1])
        if abs(a[2] - b[2]) <= 1.0 and flat >= 1.0:
            poly = LineString([a[:2], b[:2]]).buffer(half_w, cap_style="square")
            lo, hi = a[2] - half_h, a[2] + half_h
        elif abs(a[2] - b[2]) > 1.0 and flat < 1.0:
            if skip_end_verticals and i in (0, last):
                continue
            poly = Point(a[:2]).buffer(half_w, cap_style="square")
            lo, hi = min(a[2], b[2]) - half_h, max(a[2], b[2]) + half_h
        else:
            continue
        if isinstance(poly, Polygon) and not poly.is_empty:
            out.append((poly, lo, hi))
    return out


@dataclass
class _Span:
    """Промежуток утки на отрезке: t0…t1 вдоль него, ось на отметке z, hits — номера коробов."""

    t0: float
    t1: float
    z: float
    hits: set[int]


@dataclass(frozen=True)
class PipeDip:
    """Построенная утка: линия, отметка оси на дне, полугабарит по высоте, номера коробов."""

    line: Line3D
    z: float
    half_h: float
    hits: frozenset[int]


Near = tuple[float, float, float, float, int]  # (t0, t1, низ, верх, номер короба) вдоль отрезка


def _conflict(lo: float, hi: float, z: float, hh: float, gap: float) -> bool:
    """Короб (низ lo, верх hi) тесен для трубы с осью z и полугабаритом hh (допуск 0,5 мм)."""
    return lo - gap < z + hh - 0.5 and hi + gap > z - hh + 0.5


def _settle(spans: list[_Span], near: list[Near], gap: float, hh: float) -> list[_Span]:
    """Опускает и расширяет промежутки до устойчивости, сливает пересекающиеся.

    Утка под коробом не должна задеть короб ниже (его собственную утку): ось уходит ниже него,
    а промежуток расширяется на промежуток этого короба с запасом, и так до устойчивости.
    """
    changed = True
    while changed:
        changed = False
        for sp in spans:
            for t0, t1, lo, hi, j in near:
                if t1 < sp.t0 or t0 > sp.t1 or not _conflict(lo, hi, sp.z, hh, gap):
                    continue
                sp.z = min(sp.z, lo - gap - hh)
                sp.t0, sp.t1 = min(sp.t0, t0), max(sp.t1, t1)
                sp.hits.add(j)
                changed = True
        spans.sort(key=lambda x: (x.t0, x.t1))
        for k in range(len(spans) - 1):
            a, b = spans[k], spans[k + 1]
            if b.t0 <= a.t1 + gap:
                a.t1 = max(a.t1, b.t1)
                a.z = min(a.z, b.z)
                a.hits |= b.hits
                del spans[k + 1]
                changed = True
                break
    return spans


def _plateaus(pts: list[tuple[float, float, float]]) -> list[tuple[int, int, float, float]]:
    """Горизонтальные площадки ломаной: (первая точка, последняя, отметка, длина в плане)."""
    out: list[tuple[int, int, float, float]] = []
    i = 0
    while i < len(pts):
        j, length = i, 0.0
        while j + 1 < len(pts) and abs(pts[j + 1][2] - pts[i][2]) <= 1.0:
            length += math.hypot(pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1])
            j += 1
        out.append((i, j, pts[i][2], length))
        i = j + 1
    return out


def _merge_humps(
    pts: list[tuple[float, float, float]], home: float, limit: float, dip_zs: set[float]
) -> list[tuple[float, float, float]]:
    """«Утка → домашняя отметка → утка» короче limit сливается в одну: пик не нужен.

    Соседи — только площадки уток (их отметки dip_zs): нижний конец линии (опуск к двери, к узлу
    учёта) уткой не является.
    """
    while True:
        plats = _plateaus(pts)
        for k in range(1, len(plats) - 1):
            a, h, b = plats[k - 1], plats[k], plats[k + 1]
            if (
                abs(h[2] - home) <= 1.0
                and h[3] < limit
                and any(abs(a[2] - d) <= 1.0 for d in dip_zs)
                and any(abs(b[2] - d) <= 1.0 for d in dip_zs)
                and a[3] > 1.0
                and b[3] > 1.0
            ):
                z = min(a[2], b[2])
                pts = [(x, y, z if h[0] <= n <= h[1] else w) for n, (x, y, w) in enumerate(pts)]
                break
        else:
            return pts


def dip_pipes(
    pl: Planner,
    lines: Sequence[Line3D],
    gap: float,
    boxes: list[tuple[Polygon, float, float]] | None = None,
) -> list[PipeDip]:
    """Утки труб под коробами boxes (по умолчанию — короба вентиляции и ДП) с зазором gap.

    Горизонтальный участок трубы на высоте короба, чей габарит (с изоляцией) в плане ближе gap
    к коробу, на этом промежутке опускается так, чтобы верх трубы был на gap ниже низа короба;
    вертикали — на краях промежутка. Участок, уже прошедший под коробом с зазором gap, не
    трогается (допуск 0,5 мм). Промежуток, дошедший до конца линии, опускает сам конец — без
    вертикали на конце: линии одного слоя, сходящиеся в точке, опускаются на одну отметку (габарит
    общий на слой — максимум по его линиям). Два промежутка ближе ширины короба + зазор
    сливаются. Возвращает построенные утки.
    """
    if boxes is None:
        boxes = duct_boxes(pl)
    lines = [ln for ln in lines if len(ln.pts) >= 2]
    if not boxes or not lines:
        return []
    tree = STRtree([b[0] for b in boxes])
    width = [min(b[0].bounds[2] - b[0].bounds[0], b[0].bounds[3] - b[0].bounds[1]) for b in boxes]
    ext: dict[str, tuple[float, float]] = {}
    for ln in lines:
        w, h = lane_extent(ln, pl.p)
        cw, ch = ext.get(ln.layer, (0.0, 0.0))
        ext[ln.layer] = (max(cw, w), max(ch, h))
    dips: list[PipeDip] = []
    for ln in lines:
        r, hh = ext[ln.layer]
        flat = [p[2] for p, q in pairwise(ln.pts) if abs(p[2] - q[2]) <= 1.0]
        home = max(flat, default=ln.pts[0][2])
        out: list[tuple[float, float, float]] = [ln.pts[0]]
        last_seg = len(ln.pts) - 2
        line_hits: set[int] = set()
        dip_zs: set[float] = set()
        made = 0
        for si, (p, q) in enumerate(pairwise(ln.pts)):
            seg = LineString([p[:2], q[:2]])
            if abs(p[2] - q[2]) > 1.0 or seg.length < 1.0:
                out.append(q)
                continue
            near: list[Near] = []
            for j in tree.query(seg.buffer(r + gap)):
                poly, lo, hi = boxes[int(j)]
                hit = seg.intersection(poly.buffer(r + gap))
                for g in getattr(hit, "geoms", [hit]):
                    if g.is_empty or g.length < 1.0:
                        continue
                    ts = [seg.project(Point(c)) for c in g.coords]
                    near.append((min(ts), max(ts), lo, hi, int(j)))
            spans = [
                _Span(t0, t1, p[2], {j})
                for t0, t1, lo, hi, j in sorted(near)
                if _conflict(lo, hi, p[2], hh, gap)
            ]
            ended = False
            for span in _settle(spans, near, gap, hh):
                a, b = seg.interpolate(span.t0), seg.interpolate(span.t1)
                if si == 0 and span.t0 < 1.0:
                    out[0] = (p[0], p[1], span.z)  # начало линии опускается само
                else:
                    out += [(a.x, a.y, p[2]), (a.x, a.y, span.z)]
                if si == last_seg and span.t1 > seg.length - 1.0:
                    out.append((q[0], q[1], span.z))  # конец линии опускается сам
                    ended = True
                else:
                    out += [(b.x, b.y, span.z), (b.x, b.y, p[2])]
                dips.append(PipeDip(ln, span.z, hh, frozenset(span.hits)))
                line_hits |= span.hits
                dip_zs.add(span.z)
                made += 1
            if not ended:
                out.append(q)
        if made:
            limit = max(width[i] for i in line_hits) + gap
            out = _merge_humps(out, home, limit, dip_zs)
        clean: list[tuple[float, float, float]] = []
        for v in out:
            if clean and math.dist(v, clean[-1]) <= 1e-6:
                continue
            # подъём и тут же спуск в одной точке (утки соседних участков на углу) — остаётся низ
            if (
                len(clean) >= 2
                and math.dist(v, clean[-2]) <= 1e-6
                and math.hypot(v[0] - clean[-1][0], v[1] - clean[-1][1]) <= 1e-6
            ):
                clean.pop()
                continue
            clean.append(v)
        ln.pts = clean
    return dips


def pipes_under_ducts(
    pl: Planner,
    lines: Sequence[Line3D],
    gap: float,
    boxes: list[tuple[Polygon, float, float]] | None = None,
) -> int:
    """Трубы не проходят сквозь короб (v16.2): «утка» под коробом с зазором gap, число уток.

    boxes — готовые габариты (полигон в плане, низ, верх); None — короба вентиляции и ДП.
    """
    return len(dip_pipes(pl, lines, gap, boxes))
