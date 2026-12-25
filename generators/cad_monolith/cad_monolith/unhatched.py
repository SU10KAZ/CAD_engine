"""Незаштрихованная полоса в линиях стены: проём это или стена без штриховки."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from shapely.geometry import MultiPoint, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import min_rect
from cad_monolith.tick_halves import PointXY, Seg

_RECT_FILL = 0.98
_END_COVER = 0.9
_REACH_PT = 1.5
# Знак отверстия: конец на контуре, до угла не больше 1/10 длины грани, между концами — от половины.
_EDGE_PT = 0.5
_CORNER_SHARE = 0.1
_MARK_SHARE = 0.5


def _between_hatched_ends(face: Polygon, solid: BaseGeometry) -> bool:
    """Прямая полоса, за обоими торцами которой сразу стоит заштрихованный бетон."""
    length, width, q = min_rect(face)
    if width <= 0 or face.area < _RECT_FILL * length * width:
        return False
    # Стороны прямоугольника идут парами: короткие — через одну.
    first = 0 if math.dist(q[0], q[1]) < math.dist(q[1], q[2]) else 1
    for i in (first, first + 2):
        a, b, back = q[i], q[(i + 1) % 4], q[i - 1]
        dx, dy = (a[0] - back[0]) / length * _REACH_PT, (a[1] - back[1]) / length * _REACH_PT
        ahead = Polygon([a, b, (b[0] + dx, b[1] + dy), (a[0] + dx, a[1] + dy)])
        if ahead.intersection(solid).area < _END_COVER * ahead.area:
            return False
    return True


def _has_opening_mark(face: Polygon, marks: Sequence[Seg]) -> bool:
    """Знак отверстия: два отрезка с изломом внутри грани, концами у её противоположных углов."""
    length = min_rect(face)[0]
    x0, y0, x1, y1 = face.buffer(_EDGE_PT).bounds
    corners = MultiPoint(face.exterior.coords)
    tips: dict[PointXY, list[PointXY]] = defaultdict(list)
    for s in marks:
        a, b = s[:2], s[2:4]
        if not all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in (a, b)):
            continue
        for joint, tip in ((a, b), (b, a)):
            end = Point(tip)
            if (
                face.exterior.distance(end) <= _EDGE_PT
                and corners.distance(end) <= _CORNER_SHARE * length
            ):
                tips[round(joint[0], 1), round(joint[1], 1)].append(tip)
    inner = face.buffer(-_EDGE_PT)
    return any(
        max(math.dist(p, q) for p in ends for q in ends) >= _MARK_SHARE * length
        and inner.contains(Point(joint))
        for joint, ends in tips.items()
    )


def opening_reason(face: Polygon, solid: BaseGeometry, marks: Sequence[Seg]) -> str | None:
    """Почему полосу без штриховки нельзя принять за стену. None — признаков проёма нет."""
    if _has_opening_mark(face, marks):
        return "opening_mark"
    return "unhatched_gap" if _between_hatched_ends(face, solid) else None
