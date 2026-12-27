"""Данные для 3D-вида этажа (ADR-0039): контур плиты, отверстия-кандидаты, перемычки.

Контур плиты — наружный контур объединения стен после морфологического замыкания: разрывы фасада
(окна, балконные двери) закрываются, внутренние кольца отбрасываются. Отверстие-кандидат — замкнутый
стенами контур без дверного проёма: двери прерывают кладку, поэтому комнаты с дверями дыр в
объединении не дают, а шахты и другие глухие объёмы дают. Если задан контур зон помещений
(квартиры, МОП), он входит в объединение перед замыканием: зоны закрывают лоджии и участки
фасада, которых замыкание стен не берёт.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from cad_walls.errors import Issue
from cad_walls.params import Params

MITRE = "mitre"
BASIS_ZONES = "zones"
BASIS_WALLS_ONLY = "walls_only"
SIMPLIFY_TOL_MM = 0.05


@dataclass(frozen=True)
class SlabData:
    """Контур плиты (None, если стен нет) и отверстия-кандидаты по порядку (minx, miny)."""

    shell: Polygon | None
    holes: list[Polygon]
    close_radius: float
    issues: list[Issue]
    # основа контура: `zones` — зоны вошли в контур, `walls_only` — зон нет, контур по стенам
    basis: str = BASIS_WALLS_ONLY
    # отверстия по кольцам union(стены, перемычки) вне зон помещений; пусто без зон (v1.14)
    lintel_holes: list[Polygon] = field(default_factory=list)
    # все принятые части плиты по убыванию площади, первая = `shell` (v1.27); пусто, если плиты нет
    parts: list[Polygon] = field(default_factory=list)

    def __post_init__(self) -> None:
        # одна часть по умолчанию: `shell` без `parts` — плита из одного контура
        if self.shell is not None and not self.parts:
            object.__setattr__(self, "parts", [self.shell])

    @property
    def area_mm2(self) -> float:
        """Площадь плиты: сумма площадей наружных контуров всех принятых частей."""
        return float(sum(part.area for part in self.parts))

    @property
    def footprint(self) -> BaseGeometry:
        """Объединение всех частей плиты (пустой полигон, если плиты нет)."""
        return shapely.union_all(self.parts) if self.parts else Polygon()


def _union(polygons: list[Polygon]) -> BaseGeometry:
    return shapely.union_all(polygons)


def _closed(geom: BaseGeometry, radius: float) -> BaseGeometry:
    """Морфологическое замыкание: расширение и обратное сжатие с острыми углами."""
    grown = geom.buffer(radius, join_style=MITRE)
    return grown.buffer(-radius, join_style=MITRE)


def _parts(geom: BaseGeometry) -> list[Polygon]:
    return [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty]


def _outline(poly: Polygon) -> Polygon:
    """Только наружное кольцо, против часовой стрелки, без шума вершин."""
    shell = orient(Polygon(poly.exterior), 1.0)
    clean = shell.simplify(SIMPLIFY_TOL_MM, preserve_topology=True)
    if isinstance(clean, Polygon) and clean.is_valid and not clean.is_empty:
        return orient(clean, 1.0)
    return shell


def _sort_key(poly: Polygon) -> tuple[float, float, float]:
    x0, y0, _, _ = poly.bounds
    return (round(x0, 1), round(y0, 1), round(poly.area, 1))


def _slab_shell(union: BaseGeometry, radius: float) -> Polygon | None:
    parts = _parts(_closed(union, radius))
    if not parts:
        return None
    biggest = max(parts, key=lambda g: (Polygon(g.exterior).area, -g.bounds[0], -g.bounds[1]))
    return _outline(biggest)


def _slab_shells(union: BaseGeometry, radius: float, p: Params) -> list[Polygon]:
    """Контуры частей плиты по убыванию площади (v1.27).

    Часть принимается, если её площадь не меньше `slab_part_min_area_mm2` и не меньше
    `slab_part_min_ratio` от площади самой большой; остальное — мусор (обрезки, одиночные стены).
    """
    closed = _parts(_closed(union, radius))
    if not closed:
        return []
    ranked = sorted(closed, key=lambda g: (-Polygon(g.exterior).area, g.bounds[0], g.bounds[1]))
    biggest = Polygon(ranked[0].exterior).area
    floor = max(p.num("slab_part_min_area_mm2"), p.num("slab_part_min_ratio") * biggest)
    # самая большая часть принимается всегда: прежнее поведение для малых листов
    kept = [g for i, g in enumerate(ranked) if i == 0 or Polygon(g.exterior).area >= floor]
    return [_outline(g) for g in kept]


def _holes(union: BaseGeometry, shell: BaseGeometry, p: Params) -> list[Polygon]:
    lo, hi = p.num("slab_hole_min_area_mm2"), p.num("slab_hole_max_area_mm2")
    joined = _closed(union, p.num("hole_join_radius_mm"))
    out: list[Polygon] = []
    for part in _parts(joined):
        for ring in part.interiors:
            hole = Polygon(ring)
            if lo <= hole.area <= hi and shell.contains(hole):
                out.append(_outline(hole))
    out.sort(key=_sort_key)
    return out


def _lintel_holes(
    union: BaseGeometry,
    lintels: Sequence[Polygon],
    shell: BaseGeometry,
    p: Params,
    rooms: Sequence[Polygon],
    stairs: Sequence[Polygon],
    existing: Sequence[Polygon],
) -> list[Polygon]:
    """Отверстия-кандидаты по кольцам union(стены, перемычки): шахты лифтов и другие глухие объёмы.

    Перемычки замыкают проёмы, поэтому шахта с дверным разрывом даёт кольцо. Кольцо — отверстие,
    если оно не пересекает по площади (> `slab_lintel_overlap_ratio`) ни одну зону помещения и не
    захватывает зону лестницы, а также не повторяет уже найденное отверстие по стенам.
    """
    lo, hi = p.num("slab_hole_min_area_mm2"), p.num("slab_hole_max_area_mm2")
    ratio = p.num("slab_lintel_overlap_ratio")
    joined = _closed(_union([union, *lintels]), p.num("hole_join_radius_mm"))
    rooms_all = shapely.union_all(list(rooms)) if rooms else None
    known = shapely.union_all(list(existing)) if existing else None
    out: list[Polygon] = []
    for part in _parts(joined):
        for ring in part.interiors:
            hole = Polygon(ring)
            if not (lo <= hole.area <= hi and shell.contains(hole)):
                continue
            if rooms_all is not None and hole.intersection(rooms_all).area > ratio * hole.area:
                continue
            if any(hole.intersection(st).area > ratio * min(hole.area, st.area) for st in stairs):
                continue
            if known is not None and hole.intersection(known).area > 0.5 * hole.area:
                continue
            out.append(_outline(hole))
    out.sort(key=_sort_key)
    return out


def build_slab(
    polygons: list[Polygon],
    p: Params,
    zones: Sequence[Polygon] = (),
    lintels: Sequence[Polygon] = (),
    stairs: Sequence[Polygon] = (),
) -> SlabData:
    """Контур плиты и отверстия-кандидаты по полигонам стен (кладка и монолит вместе).

    Плита — все части контура, прошедшие порог площади (`SlabData.parts`, v1.27); `shell` — самая
    большая из них. Отверстия ищутся внутри объединения всех частей.

    Зоны помещений расширяются на `slab_zone_buffer_mm` и входят в контур плиты. Отверстия-кандидаты
    ищутся по стенам; при заданных зонах — ещё и по кольцам union(стены, перемычки) вне зон
    помещений и лестниц (`SlabData.lintel_holes`, ссылки на них идут после отверстий по стенам).
    Без зон контур строится только по стенам: он режет комнаты у фасада, поэтому выход помечается
    `basis = walls_only` и предупреждением `slab_without_zones`, а отверстия по перемычкам не
    ищутся.
    """
    radius = p.num("slab_close_radius_mm")
    if not polygons:
        issue = Issue("slab_missing", "нет стен: контур плиты не построен")
        return SlabData(None, [], radius, [issue])
    union = _union(polygons)
    buffer = p.num("slab_zone_buffer_mm")
    grown = [z.buffer(buffer, join_style=MITRE) for z in zones if not z.is_empty]
    contour_src = _union([union, *grown]) if grown else union
    contour_src, dense = _closed_dense(contour_src, p)
    shell, radius, issues = _contour(contour_src, radius, p)
    issues.extend(dense)
    if shell is None:
        return SlabData(None, [], radius, [Issue("slab_missing", "контур плиты не построен")])
    # многочастность — только после выбора радиуса: части берутся при выбранном радиусе (v1.27)
    parts = _slab_shells(contour_src, radius, p) or [shell]
    footprint = shapely.union_all(parts)
    if not grown:
        issues.append(
            Issue(
                "slab_without_zones",
                "зоны помещений не переданы: контур плиты построен только по стенам и может "
                "резать комнаты у фасада, объём плиты требует проверки",
            )
        )
    basis = BASIS_ZONES if grown else BASIS_WALLS_ONLY
    holes = _holes(union, footprint, p)
    lintel_holes = (
        _lintel_holes(union, lintels, footprint, p, zones, stairs, holes)
        if grown and lintels
        else []
    )
    return SlabData(shell, holes, radius, issues, basis, lintel_holes, parts)


def thinned(geom: BaseGeometry, p: Params) -> BaseGeometry:
    """Контур плотнее `slab_dense_points` — упрощённый, остальные — как есть."""
    if shapely.get_num_coordinates(geom) <= p.count("slab_dense_points"):
        return geom
    return geom.simplify(p.num("slab_dense_simplify_mm"), preserve_topology=True)


def _closed_dense(src: BaseGeometry, p: Params) -> tuple[BaseGeometry, list[Issue]]:
    """Очень плотный контур стен (автостоянка на листе А0) перед замыканием упрощается (v1.34).

    Расширение на метры с острыми углами перебирает пересечения соседних отрезков: на сотне тысяч
    мелких вершин оно не укладывается в память. Дальше по радиусам идёт контур, уже замкнутый
    наименьшим из них: больший радиус закрывает и то, что закрыл меньший. Стены, проёмы и отверстия
    берутся с прежнего контура.
    """
    thin = thinned(src, p)
    if thin is src:
        return src, []
    points, tol = shapely.get_num_coordinates(src), p.num("slab_dense_simplify_mm")
    issue = Issue(
        "slab_dense_outline",
        f"в контуре стен {points} вершин: контур плиты построен по линиям, "
        f"упрощённым на {tol:g} мм",
    )
    return _closed(thin, p.num("slab_close_radius_mm")), [issue]


def _compactness(shell: Polygon | None, hull_area: float) -> float:
    if shell is None or hull_area <= 0:
        return 0.0
    return shell.area / hull_area


def _contour(
    src: BaseGeometry, radius: float, p: Params
) -> tuple[Polygon | None, float, list[Issue]]:
    """Контур плиты: радиус по умолчанию, а при рваном периметре — ступенчатое замыкание.

    Компактность — площадь контура к площади выпуклой оболочки объединения. Ниже
    `slab_compact_ratio_min` периметр порван широкими разрывами (проезды, въезды): радиусы из
    `slab_close_steps_mm` пробуются по порядку, берётся первый с достаточной компактностью, иначе —
    радиус с наибольшей компактностью (радиус по умолчанию участвует в сравнении).
    """
    shell = _slab_shell(src, radius)
    hull_area = src.convex_hull.area
    ratio = _compactness(shell, hull_area)
    threshold = p.num("slab_compact_ratio_min")
    if shell is None or ratio >= threshold:
        return shell, radius, []
    best = (ratio, shell, radius)
    for step in p.nums("slab_close_steps_mm"):
        cand = _slab_shell(src, step)
        cand_ratio = _compactness(cand, hull_area)
        if cand is not None and cand_ratio > best[0]:
            best = (cand_ratio, cand, step)
        if cand is not None and cand_ratio >= threshold:
            break
    best_ratio, best_shell, best_radius = best
    if best_radius == radius:
        return shell, radius, []
    issue = Issue(
        "slab_close_radius_stepped",
        f"периметр рвут широкие разрывы: радиус замыкания контура плиты {best_radius:g} мм "
        f"вместо {radius:g} мм, компактность {ratio:.2f} -> {best_ratio:.2f}",
    )
    return best_shell, best_radius, [issue]


def lintel_shell(
    center: tuple[float, float],
    direction: tuple[float, float] | None,
    width: float,
    thickness: float | None,
) -> list[tuple[float, float]] | None:
    """Прямоугольник перемычки в плане (против часовой): длина вдоль оси, глубина поперёк."""
    if direction is None or thickness is None:
        return None
    dx, dy = direction
    hw, ht = width / 2, thickness / 2
    cx, cy = center
    nx, ny = -dy, dx
    return [
        (cx - dx * hw - nx * ht, cy - dy * hw - ny * ht),
        (cx + dx * hw - nx * ht, cy + dy * hw - ny * ht),
        (cx + dx * hw + nx * ht, cy + dy * hw + ny * ht),
        (cx - dx * hw + nx * ht, cy - dy * hw + ny * ht),
    ]


Pt = tuple[float, float]
Seg = tuple[Pt, Pt]


def lintel_strip(
    sections: tuple[Seg, Seg] | None,
    direction: tuple[float, float] | None,
    origin: Pt,
    coaxial: tuple[bool, bool],
    host_thickness: float | None,
) -> tuple[list[Pt], Seg] | None:
    """Прямоугольная перемычка и ось полотна двери в системе (d, n = (-dy, dx)) с началом `origin`.

    Вдоль d — от торцевого сечения одной стороны разрыва до сечения другой. Поперёк n — объединение
    интервалов сечений только тех сторон, чья стена соосна проёму (`coaxial` — по порядку
    `sections`); перпендикулярная стена или обрезок в ширину не входят. Соосных сторон нет — полоса
    по оси хоста: `origin` ± толщина хоста / 2. Кольцо — 4 точки против часовой, стороны строго
    параллельны d и n. Ось полотна — середина полосы, от одного торца до другого. Вырождение — None.
    """
    if sections is None or direction is None:
        return None
    dx, dy = direction
    nx, ny = -dy, dx
    ox, oy = origin

    def along(pt: Pt) -> float:
        return (pt[0] - ox) * dx + (pt[1] - oy) * dy

    def across(pt: Pt) -> float:
        return (pt[0] - ox) * nx + (pt[1] - oy) * ny

    sides = [
        ((along(seg[0]) + along(seg[1])) / 2, [across(seg[0]), across(seg[1])], flag)
        for seg, flag in zip(sections, coaxial, strict=True)
    ]
    sides.sort(key=lambda side: side[0])
    s0, s1 = sides[0][0], sides[1][0]
    us = [u for _, pair, flag in sides if flag for u in pair]
    if us:
        lo, hi = min(us), max(us)
    elif host_thickness is not None:
        lo, hi = -host_thickness / 2, host_thickness / 2
    else:
        return None
    if s1 - s0 < 1.0 or hi - lo < 1.0:
        return None

    def world(s: float, u: float) -> Pt:
        return (round(ox + dx * s + nx * u, 3), round(oy + dy * s + ny * u, 3))

    mid = (lo + hi) / 2
    return [world(s0, lo), world(s1, lo), world(s1, hi), world(s0, hi)], (
        world(s0, mid),
        world(s1, mid),
    )


def rect_along(start: Pt, end: Pt, thickness: float) -> list[Pt] | None:
    """Прямоугольник вдоль отрезка start-end заданной толщины, против часовой."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1.0:
        return None
    nx, ny = -dy / length * thickness / 2, dx / length * thickness / 2
    return [
        (start[0] - nx, start[1] - ny),
        (end[0] - nx, end[1] - ny),
        (end[0] + nx, end[1] + ny),
        (start[0] + nx, start[1] + ny),
    ]
