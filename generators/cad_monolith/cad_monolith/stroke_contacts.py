"""Локальная проверка связности осевых линий пера с круглыми концами."""
from collections.abc import Sequence
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from shapely import (
    STRtree,
    dwithin,
    get_coordinates,
    get_rings,
    intersects,
    points,
    prepare,
    union_all,
)
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, polygonize

from cad_monolith.geom import parts_of, polygons_of


def round_contacts(
    strokes: Sequence[tuple[LineString, float]], max_fraction: float
) -> list[LineString]:
    """Вернуть только короткие соединения внутри перекрытия круглых перьев.

    Передавать сплошные отрезки одного вида. Не замыкать боковой зазор
    между параллельными линиями и не использовать уже построенные связи.
    """
    if not isfinite(max_fraction) or not 0 < max_fraction <= 1:
        raise ValueError("invalid_contact_fraction")
    if not strokes:
        return []
    for line, width in strokes:
        if (not isfinite(width) or width <= 0 or len(line.coords) != 2
                or not line.is_valid or not line.length):
            raise ValueError("invalid_stroke")
    lines = [g for g, _ in strokes]
    tree = STRtree(lines)
    links: dict[tuple[tuple[float, ...], tuple[float, ...]], LineString] = {}
    for i, (a, width) in enumerate(strokes):
        for raw in tree.query(a, predicate="dwithin", distance=width*max_fraction):
            j = int(raw)
            if j <= i:
                continue
            b, other = strokes[j]
            gap = a.distance(b)
            if gap <= 0 or gap > min(width, other)*max_fraction:
                continue
            if gap*2 >= min(a.length, b.length):
                continue
            p, q = nearest_points(a, b)
            if p.distance(a.boundary) > 1e-7 and q.distance(b.boundary) > 1e-7:
                continue
            # Для параллельных штрихов разрешено лишь продолжение вдоль линии.
            ax, ay = a.coords[0]
            bx, by = a.coords[-1]
            cx, cy = b.coords[0]
            dx, dy = b.coords[-1]
            cross = (bx-ax)*(dy-cy) - (by-ay)*(dx-cx)
            if abs(cross) < .01*a.length*b.length:
                offset = abs((bx-ax)*(cy-ay) - (by-ay)*(cx-ax))/a.length
                if offset > .01*gap:
                    continue
            start, end = sorted((p.coords[0], q.coords[0]))
            links[start, end] = LineString([start, end])
    return [links[key] for key in sorted(links)]


def peel_outline(lines: Sequence[LineString], ink: BaseGeometry, step: float) -> BaseGeometry:
    """Внешний контур граней толстых и средних линий без пристроек среднего пера.

    ink — полоса толстых линий. Снаружи снимается грань, у которой наружу смотрят в основном
    средние линии, а под ней лежит толстый край (размерная цепочка, рамка листа, плита ниже).
    """
    faces = list(polygonize(union_all(list(lines), grid_size=step)))
    # Рёбра граней после узлования однородны: толщину и положение решает середина ребра.
    ends, owner = get_coordinates(get_rings(faces), return_index=True)
    if not len(ends):
        return Polygon()
    ring_face = get_rings(faces, return_index=True)[1]
    same = owner[1:] == owner[:-1]
    face = ring_face[owner[1:][same]]
    a, b = ends[:-1][same], ends[1:][same]
    size = np.hypot(*(b - a).T)
    mid = points((a + b) / 2)
    prepare(ink)
    thick = intersects(ink, mid)
    kept = np.ones(len(faces), dtype=bool)

    def total(edges: NDArray[np.bool_]) -> NDArray[np.float64]:
        return np.bincount(face[edges], size[edges], len(faces))

    while kept.any():
        cover = union_all(
            [Polygon(g.exterior) for g in polygons_of(union_all(np.asarray(faces)[kept]))]
        )
        rim = cover.boundary
        prepare(rim)
        outside = dwithin(rim, mid, 0.05)
        out, inner = total(outside), total(~outside)
        drop = (kept & (out >= 0.2) & (total(outside & thick) < 0.5 * out)
                & (total(~outside & thick) >= 0.5 * inner))
        if not drop.any():
            return cover
        kept &= ~drop
    return Polygon()


def longest_gap(outline: Polygon, ink: BaseGeometry) -> float:
    """Самый длинный участок контура без толстой линии."""
    return max((g.length for g in parts_of(outline.exterior.difference(ink))), default=0.0)
