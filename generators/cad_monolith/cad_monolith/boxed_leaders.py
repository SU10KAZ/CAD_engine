"""Выноски от разделителя двухстрочной марки. Координаты визуального листа, pt."""

from collections.abc import Sequence
from math import dist, isfinite

type XY = tuple[float, float]
type Segment = tuple[XY, XY]
type Bounds = tuple[float, float, float, float]


def boxed_leaders(
    label: Bounds, segments: Sequence[Segment], *, tolerance: float = 0.4
) -> list[tuple[XY, ...]]:
    """Вернуть все прямые и одноколенные выноски от рамки, без выбора ближайшей.

    label — охват текста двух строк, segments — тонкие линии выбранного пера.
    Проверяем горизонтальный разделитель с выступом за текст по обе стороны.
    Не принимать вертикальные стороны рамки и продолжение в месте ветвления.
    """
    x0, y0, x1, y1 = label
    if not all(map(isfinite, label)) or x1 <= x0 or y1 <= y0:
        raise ValueError("invalid_label")
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid_tolerance")
    height = y1 - y0
    mid = (y0 + y1) / 2
    edges = {(a, b) for a, b in segments if dist(a, b) > tolerance}
    edges |= {(b, a) for a, b in edges}
    anchors = {
        (a, b)
        for a, b in edges
        if abs(a[1] - b[1]) <= tolerance
        and abs(a[1] - mid) <= height * 0.1
        and 0 < x0 - a[0] < height * 0.4
        and 0 < b[0] - x1 < height * 0.4
    }
    if len(anchors) != 1:
        return []
    left, right = next(iter(anchors))
    paths: set[tuple[XY, ...]] = set()
    for anchor, sign in ((left, -1), (right, 1)):
        for start, end in edges:
            if dist(start, anchor) > tolerance or sign * (end[0] - start[0]) <= tolerance:
                continue
            if abs(end[1] - start[1]) > tolerance:
                if dist(start, end) >= height * 0.5:
                    paths.add((start, end))
                continue
            following = {
                q for p, q in edges if dist(p, end) <= tolerance and dist(q, start) > tolerance
            }
            if len(following) == 1:
                tip = next(iter(following))
                if abs(tip[1] - end[1]) >= height * 0.5:
                    paths.add((start, end, tip))
    return sorted(paths)
