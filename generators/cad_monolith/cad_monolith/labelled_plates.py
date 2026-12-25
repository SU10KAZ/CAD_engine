"""Плиты по подписи «отметка / t=…»: область толстой линии, внутри которой стоит подпись.

Работает там, где единого контура этажа нет: плита занимает часть плана, на листе несколько
уровней либо колонны стоят снаружи плиты. Пороги общего контура не смягчаются — опора другая:
подпись толщины в замкнутой области своих толстых линий.
"""

from __future__ import annotations

from collections.abc import Sequence

from shapely import STRtree, union_all
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from cad_monolith.geom import parts_of, polygons_of
from cad_monolith.stroke_contacts import peel_outline, round_contacts

type Pen = tuple[LineString, float]
# Доля расхождения области при разной точности узлов: та же, что у общего контура.
_SAME = 0.005
# Ячейка меньше — рамка подписи, приямок или ниша, а не плита.
_MIN_PLATE_MM2 = 2e6
# Пустота меньше — щель между линией и гранью стены.
_MIN_VOID_MM2 = 2e4


def _faces(
    lines: Sequence[LineString], step: float, labels: Sequence[Point]
) -> list[Polygon | None]:
    """Область каждой подписи. Подпись на границе или вне областей ничего не подтверждает."""
    faces = list(polygonize(union_all(list(lines), grid_size=step)))
    if not faces:
        return [None] * len(labels)
    tree = STRtree(faces)
    found = [tree.query(p, predicate="within") for p in labels]
    return [faces[int(hit[0])] if len(hit) == 1 else None for hit in found]


def _steady(runs: Sequence[Polygon | None]) -> Polygon | None:
    known = [g for g in runs if g is not None]
    for g in known:
        if sum(g.symmetric_difference(h).area < _SAME * g.area for h in known) >= 3:
            return g
    return None


def _with_walls(face: Polygon, walls: Sequence[Polygon], small: float) -> Polygon | None:
    """Область до граней стен дополняется толщиной стен вдоль неё.

    Стена за пределами области плиту не удлиняет. Замкнутый толстой линией контур без подписи —
    не плита: он остаётся пустым, если это не сечение вертикали.
    """
    solid = union_all(list(walls)) if walls else Polygon()
    near = [
        w.intersection(face.buffer(2.2 * w.area / w.exterior.length + 1))
        for w in walls
        if w.distance(face) <= 1
    ]
    whole = union_all([face, *near]).buffer(0.6).buffer(-0.6)
    parts = sorted(polygons_of(whole), key=lambda g: g.area, reverse=True)
    if not parts:
        return None
    voids = [
        ring
        for ring in parts[0].interiors
        if (hole := Polygon(ring)).area > small
        and hole.difference(solid).area > max(small, 0.1 * hole.area)
    ]
    return Polygon(parts[0].exterior, voids)


def plates(
    pens: Sequence[Pen],
    labels: Sequence[Point],
    walls: BaseGeometry,
    window: Polygon,
    k: float,
    *,
    steps: Sequence[float],
    share: float,
) -> list[Polygon]:
    """Плиты, чей край целиком начерчен переданными линиями. Вложенная плита вырезает внешнюю."""
    if not pens or not labels:
        return []
    own = polygons_of(walls)
    net = [g for g, _ in pens] + round_contacts(pens, 0.5)
    net += [LineString(ring.coords) for w in own for ring in (w.exterior, *w.interiors)]
    runs = [_faces(net, step, labels) for step in steps]
    found: list[Polygon] = []
    for row in zip(*runs, strict=True):
        face = _steady(row)
        if (
            face is None
            or face.area * k * k < _MIN_PLATE_MM2
            or face.intersection(window).area < 0.8 * face.area
            or any(face.symmetric_difference(g).area < _SAME * face.area for g in found)
        ):
            continue
        found.append(face)
    result: list[Polygon] = []
    for face in found:
        shape = _with_walls(face, own, _MIN_VOID_MM2 / k / k)
        if shape is None or shape.area > share * window.area:
            continue
        inner = [
            g
            for g in found
            if g is not face and g.area < face.area and shape.contains(g.representative_point())
        ]
        # Соседние плиты делят стену: она остаётся за той, что построена раньше.
        rest = shape.difference(union_all([*inner, *result]))
        parts = [g for g in polygons_of(rest) if g.area * k * k >= _MIN_PLATE_MM2]
        if len(parts) == 1:
            result.append(parts[0])
    return result


def drawn_edge(shape: Polygon, ink: BaseGeometry) -> tuple[Polygon, ...]:
    """Участки края без толстой линии и без грани стены."""
    gaps = [g for g in parts_of(shape.exterior.difference(ink)) if g.length > 1]
    return tuple(polygons_of(union_all(gaps).buffer(3))) if gaps else ()


def roof(
    pens: Sequence[Pen],
    thick: BaseGeometry,
    labels: Sequence[Point],
    window: Polygon,
    *,
    steps: Sequence[float],
    share: float,
) -> Polygon | None:
    """Плита покрытия: стен на листе нет, наружный край с парапетом содержит подпись толщины."""
    if not pens or not labels:
        return None
    net = [g for g, _ in pens] + round_contacts(pens, 0.5)
    runs: list[Polygon | None] = []
    for step in steps:
        cover = [
            g
            for g in polygons_of(peel_outline(net, thick, step))
            if any(g.contains(p) for p in labels)
            and g.intersection(window).area >= 0.8 * g.area
            and 0.45 <= g.area / window.area <= share
        ]
        runs.append(Polygon(cover[0].exterior) if len(cover) == 1 else None)
    return _steady(runs)
