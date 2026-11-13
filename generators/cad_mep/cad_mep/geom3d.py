"""Общая геометрия для арматуры и гильз routes3d.v2: движение вдоль полилинии, единичная ось."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from shapely.geometry import LineString

from cad_mep.routes3d_types import IPt3


def is_horizontal(a: IPt3, b: IPt3) -> bool:
    """Участок с ходом в плане, не круче 45°: вертикальные подъёмы и спуски не считаются."""
    return math.hypot(b[0] - a[0], b[1] - a[1]) > abs(b[2] - a[2])


def seg_len(a: IPt3, b: IPt3) -> float:
    return math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)


def unit_axis(a: IPt3, b: IPt3) -> IPt3:
    """Единичный вектор a -> b, умноженный на 1000, целые."""
    n = seg_len(a, b)
    if n <= 0:
        return (0, 0, 1000)
    return (
        round((b[0] - a[0]) / n * 1000),
        round((b[1] - a[1]) / n * 1000),
        round((b[2] - a[2]) / n * 1000),
    )


def horizontal_length(pts: Sequence[IPt3]) -> float:
    """Длина горизонтальных участков полилинии, мм (по 3D); вертикальные не считаются."""
    return sum(seg_len(a, b) for a, b in pairwise(pts) if is_horizontal(a, b))


def point_along(pts: Sequence[IPt3], dist: float) -> tuple[IPt3, IPt3] | None:
    """Точка на расстоянии dist от начала по горизонтальным участкам и ось участка в ней.

    Вертикальные участки пропускаются без учёта длины. Дальше конца полилинии — None.
    """
    left = dist
    for a, b in pairwise(pts):
        if not is_horizontal(a, b):
            continue
        n = seg_len(a, b)
        if left <= n:
            t = left / n
            pos = (
                round(a[0] + (b[0] - a[0]) * t),
                round(a[1] + (b[1] - a[1]) * t),
                round(a[2] + (b[2] - a[2]) * t),
            )
            return pos, unit_axis(a, b)
        left -= n
    return None


def chain_offsets(length: float, count: int, step: float) -> list[float]:
    """Расстояния count элементов подряд от начала участка длиной length.

    Элементы стоят на step, 2 step, ...; цепочка не помещается — шаг сжимается пропорционально
    так, чтобы последний элемент остался внутри участка (шаг = length / (count + 1)).
    """
    if count * step > length:
        step = length / (count + 1)
    return [step * (k + 1) for k in range(count)]


@dataclass(frozen=True)
class PlanProfile:
    """Ломаная в плане без стоячих точек: длина по плану от начала и Z вершин."""

    line: LineString
    cum: list[float]
    zs: list[float]

    def at(self, s: float) -> IPt3:
        """Точка на расстоянии s от начала по плану; Z — линейно между вершинами."""
        pt = self.line.interpolate(s)
        z = self.zs[-1]
        for i in range(len(self.cum) - 1):
            if s <= self.cum[i + 1]:
                span = self.cum[i + 1] - self.cum[i]
                z = self.zs[i] + (self.zs[i + 1] - self.zs[i]) * (
                    (s - self.cum[i]) / span if span > 0 else 0.0
                )
                break
        return (round(pt.x), round(pt.y), round(z))


def plan_profile(pts: Sequence[IPt3]) -> PlanProfile | None:
    """Профиль ломаной в плане; меньше двух различных точек плана — None."""
    xy: list[tuple[float, float]] = []
    zs: list[float] = []
    cum: list[float] = []
    for q in pts:
        pt = (float(q[0]), float(q[1]))
        if xy and pt == xy[-1]:
            continue
        cum.append(cum[-1] + math.hypot(pt[0] - xy[-1][0], pt[1] - xy[-1][1]) if xy else 0.0)
        xy.append(pt)
        zs.append(float(q[2]))
    if len(xy) < 2:
        return None
    return PlanProfile(LineString(xy), cum, zs)
