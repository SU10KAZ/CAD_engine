"""Зазоры по высоте между системами в местах пересечения трасс в плане (v13).

topology считает пересечения линий в плане внутри одной системы. Здесь — пересечения линий разных
слоёв: в точке пересечения берутся отметки осей обоих отрезков и габариты линий; зазор в свету
= |z1 − z2| − (h1 + h2) / 2. Меньше нуля — столкновение, меньше gap_vertical_mm — «впритык».
Воздуховоды разных сетей, пересекающиеся на одной отметке, считаются отдельно
(СП 60.13330 п. 7.11.13).
Проверка справочная: кандидат она не блокирует.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point

from cad_mep.issues import Issue
from cad_mep.layers import SYSTEM_OF_LAYER
from cad_mep.params import Params
from cad_mep.result import Line3D, Pt, Pt3, Result
from cad_mep.topology import _flat, _is_crossing, _Line

JsonObj = dict[str, object]

# слои воздуховодов: высота габарита — vent_duct_h_mm
DUCT_LAYERS = ("M-OV-VZH", "M-OV-MO", "M-OV-VMOP", "M-OV-PMOP", "M-OV-TR")
# вытяжка квартир и МОП: пересечение воздуховодов друг с другом не допускается
VENT_NET_LAYERS = ("M-OV-VZH", "M-OV-MO", "M-OV-VMOP")
# слои, которые могут лежать в стяжке пола: вода и отопление (К1 считается по габаритам)
SCREED_LAYERS = ("M-VK-V1", "M-VK-T3", "M-VK-T4", "M-OV-T1", "M-OV-T2")
WORST_LIMIT = 10
SAMPLE_LIMIT = 5
_RECT = re.compile(r"^\s*(\d+)\s*[xXхХ×]\s*(\d+)\s*$")
_ROUND = re.compile(r"^\s*[Øø]\s*(\d+)\s*$")


@dataclass(frozen=True)
class Crossing:
    """Пересечение двух линий в плане: точка, слои, отметки осей и габариты в этой точке."""

    p: Pt
    layer_a: str
    layer_b: str
    net_a: str | None
    net_b: str | None
    gap_mm: float
    z_a: float
    z_b: float


def height_of_size(size: str) -> float | None:
    """Высота сечения: «AxB» — B (ширина×высота), «ØD» — D."""
    m = _RECT.match(size)
    if m:
        return float(m.group(2))
    m = _ROUND.match(size)
    return float(m.group(1)) if m else None


def envelope_mm(params: Params, ln: Line3D) -> float:
    """Высота габарита линии: свой размер (сечение, dn с изоляцией), иначе по слою."""
    if ln.size is not None:
        h = height_of_size(ln.size)
        if h is not None:
            return h
    if ln.dn_mm is not None:
        return float(ln.dn_mm) + 2 * params.num_map("riser_insulation_mm").get(ln.layer, 0.0)
    if ln.layer in DUCT_LAYERS:
        return params.num("vent_duct_h_mm")
    return params.num_map("layer_envelope_mm").get(ln.layer, params.num("riser_default_d_mm"))


def _z_at(a: Pt3, b: Pt3, p: Pt) -> float:
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    t = math.hypot(p[0] - a[0], p[1] - a[1]) / length if length > 0 else 0.0
    return a[2] + min(max(t, 0.0), 1.0) * (b[2] - a[2])


def crossings(res: Result, params: Params) -> list[Crossing]:
    """Пересечения в плане линий разных слоёв (и разных сетей одного слоя) с зазором по высоте.

    Концы линий и общие вершины не считаются — как в topology; вертикальные участки и стояки
    в плане точки, а не линии, в проверку не входят.
    """
    tol = params.num("topo_end_tol_mm")
    lines: list[tuple[Line3D, _Line]] = []
    for ln in res.lines:
        if ln.layer not in SYSTEM_OF_LAYER or ln.kind == "riser":
            continue
        pts = _flat(ln.pts)
        if len(pts) >= 2:
            lines.append((ln, _Line(ln.layer, pts, LineString(pts), ln.net)))
    segs: list[tuple[int, Pt3, Pt3, LineString]] = []
    for i, (ln, _) in enumerate(lines):
        for a, b in zip(ln.pts, ln.pts[1:], strict=False):
            if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6:
                segs.append((i, a, b, LineString([(a[0], a[1]), (b[0], b[1])])))
    if not segs:
        return []
    geoms = np.array([s[3] for s in segs], dtype=object)
    pairs = STRtree(geoms).query(geoms, predicate="intersects")
    height = [envelope_mm(params, ln) for ln, _ in lines]
    out: list[Crossing] = []
    found: set[tuple[int, int, int, int]] = set()
    for si, sj in sorted(zip(pairs[0].tolist(), pairs[1].tolist(), strict=True)):
        i, a3, b3, ga = segs[si]
        j, c3, d3, gc = segs[sj]
        if si >= sj or i == j:
            continue
        inter = ga.intersection(gc)
        if not isinstance(inter, Point):
            continue
        p = (float(inter.x), float(inter.y))
        la, lb = lines[i][1], lines[j][1]
        key = (min(i, j), max(i, j), round(p[0]), round(p[1]))
        if key in found or not _is_crossing(la, lb, p, tol):
            continue
        found.add(key)
        if la.layer == lb.layer and (la.net is None or lb.net is None or la.net == lb.net):
            continue  # одна сеть слоя: самопересечение считает topology
        za, zb = _z_at(a3, b3, p), _z_at(c3, d3, p)
        gap = abs(za - zb) - (height[i] + height[j]) / 2
        out.append(Crossing(p, la.layer, lb.layer, la.net, lb.net, gap, za, zb))
    return out


def _pair(c: Crossing) -> str:
    return "×".join(sorted((c.layer_a, c.layer_b)))


def in_screed(c: Crossing, floor_mm: float) -> bool:
    """Обе линии — вода или отопление с осью ниже чистого пола (в стяжке)."""
    return (
        c.layer_a in SCREED_LAYERS
        and c.layer_b in SCREED_LAYERS
        and c.z_a < floor_mm
        and c.z_b < floor_mm
    )


def vertical_clearance(
    res: Result, params: Params, shift: Pt = (0.0, 0.0), floor_mm: float = 0.0
) -> JsonObj:
    """Блок checks.vertical_clearance: пересечения в плане, столкновения, «впритык», худшие.

    Пересечения, где обе линии лежат в стяжке (вода и отопление ниже чистого пола floor_mm),
    не столкновения: трубы расходятся друг над другом в толщине стяжки; они считаются отдельно
    (screed_crossings), в crossings_in_plan, clashes и tight не входят.
    """
    gap_min = params.num("gap_vertical_mm")
    cross = crossings(res, params)
    screed = [c for c in cross if in_screed(c, floor_mm)]
    screed_ids = {id(c) for c in screed}
    layers_differ = [c for c in cross if c.layer_a != c.layer_b and id(c) not in screed_ids]
    clashes = [c for c in layers_differ if c.gap_mm < 0]
    tight = [c for c in layers_differ if 0 <= c.gap_mm < gap_min]
    screed_pairs: dict[str, int] = {}
    for c in screed:
        screed_pairs[_pair(c)] = screed_pairs.get(_pair(c), 0) + 1
    by_pair: dict[str, int] = {}
    for c in (*clashes, *tight):
        by_pair[_pair(c)] = by_pair.get(_pair(c), 0) + 1
    worst = sorted(
        (*clashes, *tight), key=lambda c: (c.gap_mm, round(c.p[0]), round(c.p[1]), _pair(c))
    )[:WORST_LIMIT]
    ducts = sorted(
        (
            c
            for c in cross
            if c.layer_a in VENT_NET_LAYERS and c.layer_b in VENT_NET_LAYERS and c.gap_mm < 0
        ),
        key=lambda c: (round(c.p[0]), round(c.p[1])),
    )
    bad = bool(clashes or tight or ducts)
    return {
        "passed": True,  # справочная проверка: кандидат не блокирует
        "status": "WARN" if bad else "PASS",
        "gap_vertical_mm": gap_min,
        "crossings_in_plan": len(layers_differ),
        "clashes": len(clashes),
        "tight": len(tight),
        "by_pair": dict(sorted(by_pair.items())),
        "screed_crossings": {"count": len(screed), "by_pair": dict(sorted(screed_pairs.items()))},
        "worst": [
            {
                "x": round(c.p[0] + shift[0]),
                "y": round(c.p[1] + shift[1]),
                "layers": sorted((c.layer_a, c.layer_b)),
                "gap_mm": round(c.gap_mm, 1),
            }
            for c in worst
        ],
        "vent_duct_crossings": {
            "count": len(ducts),
            "points": [
                [round(c.p[0] + shift[0]), round(c.p[1] + shift[1])] for c in ducts[:SAMPLE_LIMIT]
            ],
        },
    }


def issues(block: JsonObj) -> list[Issue]:
    """Справка о столкновениях по высоте (одно замечание) и пересечениях воздуховодов."""
    out: list[Issue] = []
    clashes, tight = int(str(block["clashes"])), int(str(block["tight"]))
    if clashes or tight:
        by_pair = block["by_pair"]
        pairs = (
            ", ".join(f"{k}: {v}" for k, v in list(by_pair.items())[:5])
            if isinstance(by_pair, dict)
            else ""
        )
        out.append(
            Issue(
                "route_vertical_clash",
                f"справка: из {block['crossings_in_plan']} пересечений слоёв в плане "
                f"столкновений по высоте {clashes}, зазор меньше {block['gap_vertical_mm']} мм "
                f"у {tight}; пары слоёв: {pairs}; худшие точки — checks.vertical_clearance.worst",
            )
        )
    ducts = block["vent_duct_crossings"]
    if isinstance(ducts, dict) and int(str(ducts["count"])):
        out.append(
            Issue(
                "vent_duct_crossing",
                f"{ducts['count']} пересечений воздуховодов на одной отметке "
                f"(СП 60.13330 п. 7.11.13), первые (мм DXF): {ducts['points']}",
            )
        )
    return out
