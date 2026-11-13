"""Гильзы routes3d.v2 (`type = "sleeve"`): в стенах (subtype wall) и в перекрытии (slab).

Чистые функции над полилиниями v2 (целые мм вида DXF, Z от чистого пола) и полигонами стен.

Стена: каждый горизонтальный участок трубы и воздуховода, пересекающий полигон стены, получает
гильзу на каждое пересечение. Pos — середина отрезка внутри стены на оси; длина = длина
отрезка по оси + 2 × sleeve_wall_protrusion_mm. Круглая: внутренний Ø = наружный Ø трубы +
2 изоляции + sleeve_gap_mm, наружный Ø = внутренний + 2 × sleeve_wall_mm. Прямоугольный
воздуховод: сечение + 2 × duct_sleeve_gap_mm, наружного Ø нет. Проём (стена прервана) гильзы
не получает: пересечения считаются по полигонам стен.

Перекрытие: каждый стояк трубы (kind = riser, круглое сечение, не воздуховод и не дымоудаление)
получает гильзу в перекрытии под этажом: низ заподлицо с потолком нижнего этажа, верх — на
sleeve_slab_above_floor_mm над чистым полом. Толщина «плита + пирог пола» = высота этажа минус
отметка низа плиты от чистого пола (Levels). Уровни неизвестны — гильза не ставится, замечание.

Труба без известного Ø (dn_mm = null) гильзы не получает: размер гильзы не вывести, замечание.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise

from shapely import STRtree, get_parts
from shapely.affinity import translate
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_mep import fittings3d
from cad_mep.geom3d import PlanProfile, is_horizontal, plan_profile, unit_axis
from cad_mep.issues import Issue
from cad_mep.layers import SYSTEM_OF_LAYER
from cad_mep.levels import Levels
from cad_mep.params import Params
from cad_mep.routes3d import DUCT_SYSTEMS
from cad_mep.routes3d_types import Element, IPt3, RoutePolyline

MIN_PIECE_MM = 1.0  # отрезок внутри стены короче — касание, не пересечение


def _runs(pts: Sequence[IPt3]) -> list[list[IPt3]]:
    """Серии подряд идущих горизонтальных участков полилинии."""
    out: list[list[IPt3]] = []
    cur: list[IPt3] = []
    for a, b in pairwise(pts):
        if is_horizontal(a, b):
            if not cur:
                cur = [a]
            cur.append(b)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _sleeve(
    p: RoutePolyline,
    subtype: str,
    pos: IPt3,
    axis: IPt3,
    length: float,
    params: Params,
) -> Element | None:
    """Гильза на трубе или воздуховоде p; Ø трубы неизвестен — None."""
    if p.shape == "rect":
        if p.w_mm is None or p.h_mm is None:
            return None
        gap = params.num("duct_sleeve_gap_mm")
        return Element(
            "sleeve",
            subtype,
            p.layer,
            pos,
            axis,
            None,
            round(p.w_mm + 2 * gap),
            round(p.h_mm + 2 * gap),
            round(length),
            None,
            p.apt,
        )
    if p.dn_mm is None:
        return None
    inner = p.dn_mm + 2 * p.insulation_mm + params.num("sleeve_gap_mm")
    outer = inner + 2 * params.num("sleeve_wall_mm")
    return Element(
        "sleeve",
        subtype,
        p.layer,
        pos,
        axis,
        round(inner),
        None,
        None,
        round(length),
        round(outer),
        p.apt,
    )


def _wall_pieces(
    profile: PlanProfile, tree: STRtree, parts: Sequence[BaseGeometry]
) -> list[tuple[float, float]]:
    """Отрезки ломаной внутри стен: (начало, конец) по длине плана."""
    out: list[tuple[float, float]] = []
    line = profile.line
    for i in tree.query(line):
        wall = parts[int(i)]
        for piece in get_parts(line.intersection(wall)):
            if not isinstance(piece, LineString) or piece.length < MIN_PIECE_MM:
                continue
            if not wall.contains(piece.interpolate(0.5, normalized=True)):
                continue  # идёт по грани стены, внутрь не входит
            s0 = line.project(Point(piece.coords[0]))
            s1 = line.project(Point(piece.coords[-1]))
            out.append((min(s0, s1), max(s0, s1)))
    return sorted(out)


def _wall_sleeves(
    polys: Sequence[RoutePolyline],
    walls: Sequence[BaseGeometry],
    shift: tuple[float, float],
    params: Params,
) -> tuple[list[Element], dict[str, int]]:
    if not walls:
        return [], {}
    merged = unary_union([translate(w, shift[0], shift[1]) for w in walls])
    parts = list(get_parts(merged))
    tree = STRtree(parts)
    protrusion = params.num("sleeve_wall_protrusion_mm")
    out: list[Element] = []
    unknown: dict[str, int] = defaultdict(int)
    for p in polys:
        if p.kind == "riser":
            continue
        for run in _runs(p.pts):
            profile = plan_profile(run)
            if profile is None:
                continue
            for s0, s1 in _wall_pieces(profile, tree, parts):
                a, b = profile.at(s0), profile.at(s1)
                mid = profile.at((s0 + s1) / 2)
                dz = b[2] - a[2]
                axis_len = ((s1 - s0) ** 2 + dz**2) ** 0.5
                sleeve = _sleeve(p, "wall", mid, unit_axis(a, b), axis_len + 2 * protrusion, params)
                if sleeve is None:
                    unknown[p.layer] += 1
                else:
                    out.append(sleeve)
    return out, unknown


def _slab_sleeves(
    polys: Sequence[RoutePolyline], levels: Levels | None, params: Params
) -> tuple[list[Element], dict[str, int], list[Issue]]:
    risers = [
        p
        for p in polys
        if p.kind == "riser"
        and p.shape == "round"
        and SYSTEM_OF_LAYER.get(p.layer) not in DUCT_SYSTEMS
    ]
    if not risers:
        return [], {}, []
    thickness: float | None = None
    if levels is not None:
        thickness = levels.height_mm - (levels.slab_bottom_mm - levels.floor_mm)
    if thickness is None or thickness <= 0:
        return (
            [],
            {},
            [
                Issue(
                    "sleeve_slab_levels_unknown",
                    f"гильзы в перекрытии не поставлены ({len(risers)} стояков): толщина "
                    "перекрытия с полом неизвестна — не заданы высота этажа и отметка низа плиты",
                )
            ],
        )
    above = params.num("sleeve_slab_above_floor_mm")
    out: list[Element] = []
    unknown: dict[str, int] = defaultdict(int)
    for p in risers:
        x, y = p.pts[0][0], p.pts[0][1]
        pos = (x, y, round((above - thickness) / 2))
        sleeve = _sleeve(p, "slab", pos, (0, 0, 1000), thickness + above, params)
        if sleeve is None:
            unknown[p.layer] += 1
        else:
            out.append(sleeve)
    return out, unknown, []


def build_sleeves(
    polylines: Sequence[RoutePolyline],
    wall_polys: Sequence[BaseGeometry],
    shift: tuple[float, float],
    levels: Levels | None,
    params: Params,
) -> tuple[list[Element], list[Issue]]:
    """Гильзы в стенах и перекрытии и замечания; wall_polys — в локальных мм плана (до сдвига)."""
    wall, wall_unknown = _wall_sleeves(polylines, wall_polys, shift, params)
    slab, slab_unknown, issues = _slab_sleeves(polylines, levels, params)
    if wall_unknown or slab_unknown:
        issues.append(
            Issue(
                "sleeve_pipe_dn_unknown",
                "справка: гильзы не поставлены, у труб не задан Ø"
                + _rows(" в стенах", wall_unknown)
                + _rows(" в перекрытии", slab_unknown),
            )
        )
    return fittings3d.dedupe([*wall, *slab]), issues


def _rows(title: str, unknown: dict[str, int]) -> str:
    if not unknown:
        return ""
    return f";{title}: " + ", ".join(f"{layer} — {n}" for layer, n in sorted(unknown.items()))
