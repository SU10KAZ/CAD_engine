"""Ложный бетон в принятых гранях: слитая со стеной шахта и ячейка, где вместо штриха выноска.

Грань собирается по линиям пера контура. Если общую границу стены и шахты начертили другим пером,
обе попадают в одну грань, а средняя плотность штриховки всё ещё проходит порог бетона.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from cad_monolith.geom import polygons_of
from cad_monolith.tick_halves import Seg
from cad_monolith.unhatched import opening_reason

# Бетон не дальше шага от своего штриха, один пропущенный штрих даёт полтора. Замер на 11 томах
# и 37 листах Veer: дальше двух шагов в стенах до 0,5 квадрата шага, в слитых пустотах — от 7.
_BLANK_STEPS = 2.0
_BLANK_AREA = 1.0
# Обрезки между осями и размерами уже половины шага: пустотой сами по себе не считаются.
_CHIP = 0.5
# Не шире стен той же грани пустота бывает стеной, у которой штриховку закрыли.
_WIDER = 1.25
# Больше посторонних линий того же пера и угла в одной грани не бывает.
_FEW = 4
_ROUNDING_PT = 0.5
# Шире стен и без знака: лестница, шахта или место, где штриховку закрыла надпись.
OPENING = "opening_unconfirmed"


@dataclass(frozen=True)
class Voids:
    """Грань без пустот, сами пустоты, они же с причиной и оставшиеся бетоном места под надписью."""

    solid: list[Polygon]
    empty: list[Polygon] = field(default_factory=list)
    doubtful: list[tuple[str, Polygon]] = field(default_factory=list)
    covered: list[Polygon] = field(default_factory=list)


def _blank(face: Polygon, strokes: Sequence[LineString], step: float) -> float:
    """Площадь мест, где штрих обязан был пройти, но его нет."""
    return float(face.difference(unary_union(strokes).buffer(_BLANK_STEPS * step)).area)


def _width(shape: BaseGeometry) -> float:
    """Диаметр наибольшей вписанной окружности."""
    return max(
        (2 * shapely.maximum_inscribed_circle(g).length for g in polygons_of(shape)), default=0.0
    )


def _cells(face: Polygon, lines: Sequence[LineString], precision: float) -> list[Polygon]:
    """Грань, разрезанная всеми линиями листа, а не только пером контура."""
    net = unary_union(
        [
            shapely.set_precision(MultiLineString(list(lines)), precision),
            shapely.set_precision(face.boundary, precision),
        ]
    )
    return [cell for cell in polygonize(net) if face.contains(cell.representative_point())]


def _in_wall(cell: Polygon, void: Sequence[Polygon], solid: BaseGeometry) -> bool:
    """Обрезок стены без своего штриха: с бетоном граничит не меньше, чем с пустотой."""
    edge = cell.boundary
    empty = sum(edge.intersection(c.boundary).length for c in void if c is not cell)
    return bool(edge.intersection(solid.boundary).length >= empty)


def _with_chips(void: BaseGeometry, rest: list[Polygon]) -> BaseGeometry:
    """Добавить обрезки, которые граничат с пустотой больше чем половиной обвода."""
    left = [cell for cell in rest if not cell.within(void)]
    while True:
        edge = void.boundary
        own = [cell for cell in left if cell.boundary.intersection(edge).length > 0.5 * cell.length]
        if not own:
            return void
        void = unary_union([void, *own])
        left = [cell for cell in left if not any(cell is taken for taken in own)]


def _under_text(void: BaseGeometry, face: Polygon, texts: Sequence[Point]) -> bool:
    """Подпись в рамке посреди пилона: кругом бетон той же грани, внутри текст."""
    return void.distance(face.boundary) > _ROUNDING_PT and any(void.contains(at) for at in texts)


def without_voids(
    face: Polygon,
    strokes: Sequence[LineString],
    lines: Sequence[LineString],
    marks: Sequence[Seg],
    texts: Sequence[Point],
    *,
    step: float,
    cover_min: float,
    precision: float,
) -> Voids:
    """Вынуть из грани пустоты. Грань без явной пустоты возвращается как есть."""
    if _blank(face, strokes, step) <= _BLANK_AREA * step * step:
        return Voids([face])
    cells = _cells(face, lines, precision)
    tree = STRtree(cells)
    cover = [0.0] * len(cells)
    for stroke in strokes:
        middle: Point = stroke.interpolate(0.5, normalized=True)
        for i in tree.query(middle, predicate="within"):
            cover[int(i)] += stroke.length
    hatched = [c for c, total in zip(cells, cover, strict=True) if total >= cover_min * c.area]
    plain = [c for c, total in zip(cells, cover, strict=True) if total < cover_min * c.area]
    if not hatched or not plain:
        return Voids([face])
    solid = unary_union(hatched)
    wall = _width(solid)
    chip = _CHIP * step
    taken: list[BaseGeometry] = []
    doubtful: list[tuple[str, Polygon]] = []
    covered: list[Polygon] = []
    for core in polygons_of(unary_union(plain).buffer(-chip).buffer(chip)):
        own = [c for c in plain if c.intersection(core).area >= 0.5 * c.area]
        for void in polygons_of(unary_union(own)):
            reason = opening_reason(void, solid, marks)
            if reason != "opening_mark" and _blank(void, strokes, step) <= 0:
                # Штрих в такой обрезок мог и не попасть.
                continue
            region: BaseGeometry = void
            if _width(void) <= _WIDER * wall:
                if reason is None:
                    continue
            else:
                reason = reason if reason == "opening_mark" else OPENING
                part = [c for c in own if void.covers(c)]
                sure = [
                    c for c in part if _blank(c, strokes, step) > 0 or not _in_wall(c, part, solid)
                ]
                region = _with_chips(unary_union(sure), [c for c in plain if c not in part])
            if reason != "opening_mark" and _under_text(region, face, texts):
                covered.extend(polygons_of(region))
                continue
            taken.append(region)
            doubtful.extend((reason, g) for g in polygons_of(region))
    if not taken:
        return Voids([face], covered=covered)
    gone = unary_union(taken)
    return Voids(polygons_of(face.difference(gone)), polygons_of(gone), doubtful, covered)


def crossed_only(faces: Sequence[Polygon], strokes: Sequence[LineString], step: float) -> set[int]:
    """Грани без своей штриховки: через них проходит линия того же пера и угла — выноска, стрелка.

    Штрих кончается на контуре бетона. Линия, которая выходит из грани дальше шага штриховки туда,
    где бетона нет, — не штрих; часть за соседней принятой гранью вылетом не считается.
    """
    lines, near = STRtree(strokes), STRtree(faces)
    found: set[int] = set()
    for i, face in enumerate(faces):
        own = [
            strokes[int(j)]
            for j in lines.query(face, predicate="intersects")
            if face.contains(strokes[int(j)].interpolate(0.5, normalized=True))
        ]
        if not 0 < len(own) <= _FEW:
            continue
        place = face.buffer(_ROUNDING_PT)
        out = [line.difference(place) for line in own]
        if min(g.length for g in out) <= step:
            continue
        around = unary_union(out)
        rest = [
            faces[int(j)]
            for j in near.query(around, predicate="intersects")
            if int(j) != i and faces[int(j)].intersection(face).area < 0.5 * face.area
        ]
        solid = unary_union(rest).buffer(_ROUNDING_PT)
        if min(g.difference(solid).length for g in out) > step:
            found.add(i)
    return found
