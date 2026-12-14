"""Признаки шахт и лестниц на линейном плане. Не вычитать из плиты автоматически."""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, isfinite

from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

PointXY = tuple[float, float]
Stroke = tuple[PointXY, PointXY, float]


@dataclass(frozen=True)
class ShaftMark:
    shape: Polygon
    elbow: PointXY
    sides: tuple[float, ...]
    wall_share: float
    overlap: float


def shaft_marks(
    strokes: Sequence[Stroke], walls: BaseGeometry, mm_per_pt: float, *,
    min_side_mm: float = 500.,
) -> list[ShaftMark]:
    """Два наклонных отрезка с общим изломом и независимая опора четырёх сторон."""
    if not isfinite(mm_per_pt) or mm_per_pt <= 0:
        raise ValueError("invalid_scale")
    if not isfinite(min_side_mm) or not 0 < min_side_mm <= 6500:
        raise ValueError("invalid_side")
    joints: dict[tuple[PointXY, float], set[PointXY]] = defaultdict(set)
    edges: list[tuple[LineString, float]] = []
    for a, b, pen in strokes:
        dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
        if min(dx, dy) < .1:
            if max(dx, dy) > 1:
                edges.append((LineString([a, b]), pen))
        elif hypot(dx, dy)*mm_per_pt >= .7*min_side_mm:
            joints[a, pen].add(b)
            joints[b, pen].add(a)
    result: dict[tuple[float, ...], ShaftMark] = {}
    tree = STRtree([edge for edge, _ in edges])
    wall_band = walls.buffer(.5)
    for (joint, pen), tips in joints.items():
        if len(tips) != 2:
            continue
        a, b = sorted(tips)
        dx, dy = b[0]-a[0], b[1]-a[1]
        if min(abs(dx), abs(dy))*mm_per_pt < min_side_mm or max(abs(dx), abs(dy))*mm_per_pt > 6500:
            continue
        u, v = (joint[0]-a[0])/dx, (joint[1]-a[1])/dy
        if not (.025 < min(u, v) < .35 and .65 < max(u, v) < .975):
            continue
        shape = box(a[0], min(a[1], b[1]), b[0], max(a[1], b[1]))
        sides = []
        for start, end in pairwise(shape.exterior.coords):
            side = LineString([start, end])
            left = side
            for idx in tree.query(side.buffer(.35)):
                edge, width = edges[int(idx)]
                if width > pen and edge.distance(side) < .35:
                    left = left.difference(edge.buffer(.35, cap_style=2))
            sides.append(1-left.length/side.length)
        if min(sides) < .90:
            continue
        result[shape.bounds] = ShaftMark(
            shape, joint, tuple(sides),
            shape.boundary.intersection(wall_band).length/shape.length,
            shape.intersection(walls).area/shape.area,
        )
    return list(result.values())


def stair_runs(strokes: Sequence[Stroke], mm_per_pt: float) -> list[Polygon]:
    """Полоса регулярных ступеней — только ориентир для проверки лестницы."""
    if not isfinite(mm_per_pt) or mm_per_pt <= 0:
        raise ValueError("invalid_scale")
    groups: dict[tuple[int, float, float, float], set[float]] = defaultdict(set)
    for a, b, pen in strokes:
        for axis in (0, 1):
            if abs(a[axis]-b[axis]) > .1:
                continue
            lo, hi = sorted((a[1-axis], b[1-axis]))
            if 750 <= (hi-lo)*mm_per_pt <= 2400:
                groups[axis, round(lo, 1), round(hi, 1), pen].add(a[axis])
    found: list[Polygon] = []
    for (axis, lo, hi, _), values in groups.items():
        positions = sorted(values)
        first = 0
        for i in range(1, len(positions)+1):
            if i < len(positions):
                gap = (positions[i]-positions[i-1])*mm_per_pt
                pitch = (positions[first+1]-positions[first])*mm_per_pt
                if 220 <= gap <= 360 and abs(gap-pitch) <= 15:
                    continue
            if i-first >= 6:
                x, y = positions[first], positions[i-1]
                found.append(box(x, lo, y, hi) if axis == 0 else box(lo, x, hi, y))
            first = i
    return found
