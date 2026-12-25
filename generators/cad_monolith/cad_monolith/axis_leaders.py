"""Кружок оси, отведённый от своей линии: положение оси — конец излома, а не центр кружка."""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace

import pymupdf

from cad_monolith.axis_markers import Bubble, Marks

type Point = tuple[float, float]

# Стык звеньев выноски, pt.
_JOINT_PT = 0.1
# Допуск начала полки на ободе и её смещения от центра, доля радиуса.
_RIM = 0.1
_CENTER = 0.05
# Наибольшая длина косого звена, радиусов.
_KINK = 4.0


def _segments(paths: Iterable[Mapping[str, object]]) -> list[tuple[Point, Point]]:
    result: list[tuple[Point, Point]] = []
    for path in paths:
        items = path.get("items")
        if path.get("type") != "s" or not isinstance(items, list):
            continue
        for item in items:
            if item[0] == "l" and isinstance(item[1], pymupdf.Point):
                a, b = item[1], item[2]
                result.append(((a.x, a.y), (b.x, b.y)))
    return result


def _continues(end: Point, along: int, side: float, reach: float,
               near: list[tuple[Point, Point]]) -> bool:
    """От конца излома наружу идёт линия самой оси, а не конец размерной засечки."""
    across = 1 - along
    return any(
        abs(a[across] - end[across]) <= _JOINT_PT and abs(b[across] - end[across]) <= _JOINT_PT
        and abs(a[along] - b[along]) > _JOINT_PT
        and -_JOINT_PT <= min(side * (a[along] - end[along]), side * (b[along] - end[along]))
        <= reach
        for a, b in near
    )


def _moved(ring: Bubble, near: list[tuple[Point, Point]]) -> Bubble | None:
    """Полка от обода через центр, косое звено наружу и линия оси. Два разных конца — отказ."""
    r = ring.radius
    center = (ring.x, ring.y)
    ends: set[tuple[int, float]] = set()
    for a, b in near:
        for start, corner in ((a, b), (b, a)):
            if abs(math.dist(start, center) - r) > _RIM * r or math.dist(corner, center) <= r:
                continue
            for along in (0, 1):
                across = 1 - along
                if (abs(start[across] - center[across]) > _CENTER * r
                        or abs(corner[across] - center[across]) > _CENTER * r):
                    continue
                side = math.copysign(1, corner[along] - center[along])
                for c, d in near:
                    for joint, end in ((c, d), (d, c)):
                        if (math.dist(joint, corner) <= _JOINT_PT
                                and _JOINT_PT < math.dist(joint, end) <= _KINK * r
                                and side * (end[along] - corner[along]) > _JOINT_PT
                                and abs(end[across] - corner[across]) > _CENTER * r
                                and _continues(end, along, side, 2 * r, near)):
                            ends.add((across, round(end[across], 2)))
    if len(ends) != 1:
        return None
    across, value = ends.pop()
    return replace(ring, y=value) if across else replace(ring, x=value)


def follow_leaders(marks: Marks, paths: Iterable[Mapping[str, object]]) -> Marks:
    """Марки с изломом перенесены на свою ось. Линию самой оси проверяет привязка сетки."""
    cells: dict[tuple[int, int], set[tuple[Point, Point]]] = defaultdict(set)
    for a, b in _segments(paths):
        for x, y in (a, b):
            cells[math.floor(x / 64), math.floor(y / 64)].add((a, b))
    result: Marks = {}
    for label, rings in marks.items():
        result[label] = []
        for ring in rings:
            reach = (2 + _KINK) * ring.radius
            near = {
                s
                for i in range(math.floor((ring.x-reach)/64), math.floor((ring.x+reach)/64) + 1)
                for j in range(math.floor((ring.y-reach)/64), math.floor((ring.y+reach)/64) + 1)
                for s in cells.get((i, j), ())
            }
            result[label].append(_moved(ring, sorted(near)) or ring)
    return result
