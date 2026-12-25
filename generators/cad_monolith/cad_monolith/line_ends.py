"""Линии обводки: сшитые цепочки, их свободные концы и толстый пунктир."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot
from typing import Final

from shapely import STRtree, union_all
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge

from cad_monolith.geom import parts_of

FREE_PT: Final = 0.1
_TAIL_PT: Final = 4.0
_DASH_PT: Final = 15.0
_DASH_GAP_PT: Final = 10.0
# Встречные концы: наибольшее смещение поперёк и косинус между ними.
OFFSET_PT: Final = 0.4
_FACING: Final = 0.995


@dataclass(frozen=True)
class End:
    """Конец толстой линии и единичное направление, в котором она из него выходит."""

    at: Point
    dx: float
    dy: float


def split(lines: Sequence[BaseGeometry], step: float) -> list[LineString]:
    joined = union_all(list(lines), grid_size=step)
    return [g for g in parts_of(joined) if isinstance(g, LineString) and g.length > 0]


def chains_of(lines: Sequence[LineString]) -> list[LineString]:
    """Отрезки, сшитые в ломаные между развилками: у ломаной только два конца."""
    return [
        g
        for g in parts_of(linemerge(MultiLineString(list(lines))))
        if isinstance(g, LineString) and g.length > 0
    ]


def _end(at: Point, back: Point) -> End:
    size = hypot(at.x - back.x, at.y - back.y)
    return End(at, (at.x - back.x) / size, (at.y - back.y) / size)


def _tail(line: LineString, at: Point) -> End:
    """Направление конца — по последним пунктам линии: узел сетки сдвигает её кончик."""
    step = min(_TAIL_PT, line.length)
    first = Point(line.coords[0]).distance(at) <= Point(line.coords[-1]).distance(at)
    return _end(at, line.interpolate(step if first else line.length - step))


def free_ends(chains: Sequence[LineString]) -> list[tuple[int, End]]:
    tree = STRtree(list(chains))
    found = []
    for i, line in enumerate(chains):
        if line.is_closed:
            continue
        for at in (Point(line.coords[0]), Point(line.coords[-1])):
            if len(tree.query(at, predicate="dwithin", distance=FREE_PT)) == 1:
                found.append((i, _tail(line, at)))
    return found


def undashed(lines: Sequence[LineString]) -> list[LineString]:
    """Линии без толстого пунктира: его ряд — скрытые балки, а не край.

    Штрих короток, свободен с обоих концов и продолжает соседний такой же штрих; одинокий
    короткий отрезок остаётся — это кусок обводки между двумя разрывами.
    """
    if not lines:
        return []
    chains = chains_of(lines)
    ends: dict[int, list[End]] = {}
    for i, end in free_ends(chains):
        ends.setdefault(i, []).append(end)
    short = {i: pair for i, pair in ends.items() if len(pair) == 2 and chains[i].length < _DASH_PT}
    if not short:
        return chains
    ids = list(short)
    tree = STRtree([chains[i] for i in ids])
    dashes = {
        i
        for i, pair in short.items()
        for end in pair
        for j in tree.query(end.at, predicate="dwithin", distance=_DASH_GAP_PT)
        if ids[int(j)] != i and any(facing(end, other) for other in short[ids[int(j)]])
    }
    return [g for i, g in enumerate(chains) if i not in dashes]


def facing(a: End, b: End) -> bool:
    """Концы смотрят друг на друга по одной прямой."""
    gx, gy = b.at.x - a.at.x, b.at.y - a.at.y
    return (
        a.dx * b.dx + a.dy * b.dy < -_FACING
        and gx * a.dx + gy * a.dy > 0
        and max(abs(gx * a.dy - gy * a.dx), abs(gx * b.dy - gy * b.dx)) <= OFFSET_PT
    )


def along(end: End, step: float) -> Point:
    return Point(end.at.x + end.dx * step, end.at.y + end.dy * step)


def half_open(chains: Sequence[LineString]) -> list[Polygon]:
    """Области, обведённые ломаной с двумя свободными концами и замкнутые хордой."""
    ends = [i for i, _ in free_ends(chains)]
    loops = [
        Polygon(line.coords)
        for i, line in enumerate(chains)
        if ends.count(i) == 2 and len(line.coords) > 2
    ]
    return [g for g in loops if g.is_valid and not g.is_empty]
