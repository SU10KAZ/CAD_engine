"""Локальная проверка связности осевых линий пера с круглыми концами."""
from collections.abc import Sequence
from math import isfinite

from shapely import STRtree
from shapely.geometry import LineString
from shapely.ops import nearest_points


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
