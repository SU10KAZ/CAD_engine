"""Раскладка стояков в шахте (v13): ряд вдоль длинной стороны контура, шаг по наружному габариту.

Шаг между соседями — (D_i + D_j) / 2 + зазор. Не помещается в длину — следующий ряд по короткой
стороне; не помещается и так — раскладки нет (None): вызывающий оставляет прежний шаг по центру.
Порядок стояков в раскладке равен порядку на входе.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import Point, Polygon

from cad_mep.result import Pt

CONTOUR_TOL_MM = 1.0  # допуск на попадание круга стояка в контур (растр контура, мм)


@dataclass(frozen=True)
class Frame:
    """Минимальный повёрнутый прямоугольник контура: центр, орты вдоль длинной и короткой сторон."""

    center: Pt
    u: Pt
    v: Pt
    length: float
    width: float


def frame_of(contour: Polygon) -> Frame | None:
    rect = contour.minimum_rotated_rectangle
    if not isinstance(rect, Polygon) or rect.is_empty:
        return None
    ring = list(rect.exterior.coords)[:4]
    e0 = (ring[1][0] - ring[0][0], ring[1][1] - ring[0][1])
    e1 = (ring[2][0] - ring[1][0], ring[2][1] - ring[1][1])
    l0, l1 = math.hypot(*e0), math.hypot(*e1)
    if min(l0, l1) <= 0:
        return None
    long_e, short_e, length, width = (e0, e1, l0, l1) if l0 >= l1 else (e1, e0, l1, l0)
    u = (long_e[0] / length, long_e[1] / length)
    v = (short_e[0] / width, short_e[1] / width)
    c = rect.centroid
    return Frame((float(c.x), float(c.y)), u, v, length, width)


def total_mm(sizes: list[float], gap: float) -> float:
    """Сумма габаритов и зазоров одного ряда: столько длины нужно, чтобы поставить всё в ряд."""
    return sum(sizes) + gap * max(len(sizes) - 1, 0)


def _rows(sizes: list[float], gap: float, length: float) -> list[list[int]]:
    rows: list[list[int]] = [[]]
    extent = 0.0
    for i, d in enumerate(sizes):
        if rows[-1] and extent + gap + d > length:
            rows.append([i])
            extent = d
        else:
            extent += d if not rows[-1] else gap + d
            rows[-1].append(i)
    return rows


def layout(contour: Polygon, sizes: list[float], gap: float) -> list[Pt] | None:
    """Центры стояков по контуру в порядке sizes; None — по габаритам не помещаются."""
    frame = frame_of(contour)
    if frame is None or not sizes:
        return None
    rows = _rows(sizes, gap, frame.length)
    heights = [max(sizes[i] for i in row) for row in rows]
    total_h = sum(heights) + gap * (len(rows) - 1)
    if total_h > frame.width:
        return None
    out: dict[int, Pt] = {}
    v_at = -total_h / 2
    area = contour.buffer(CONTOUR_TOL_MM)
    for row, h in zip(rows, heights, strict=True):
        vc = v_at + h / 2
        v_at += h + gap
        extent = total_mm([sizes[i] for i in row], gap)
        pos = -extent / 2
        for i in row:
            uc = pos + sizes[i] / 2
            pos += sizes[i] + gap
            p = (
                frame.center[0] + uc * frame.u[0] + vc * frame.v[0],
                frame.center[1] + uc * frame.u[1] + vc * frame.v[1],
            )
            if not area.contains(Point(p).buffer(sizes[i] / 2)):
                return None
            out[i] = p
    return [out[i] for i in range(len(sizes))]
