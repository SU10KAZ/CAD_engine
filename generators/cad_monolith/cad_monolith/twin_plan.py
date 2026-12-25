"""Сдвиг между двумя планами одного листа по их общим осям."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from statistics import median
from typing import Final

from cad_monolith.ray_grid import turn

# Сетка вида: позиции вертикальных и горизонтальных осей в пунктах и наклон.
type Axes = tuple[Mapping[str, float], Mapping[str, float], float]

_SPREAD_PT: Final = 0.4
_MIN_COMMON: Final = 2
# Наклон сетки измерен по её осям, и у двух планов он расходится на сотые доли градуса.
_TILT_DEG: Final = 0.1


def _crossings(
    grid: Axes, across: Sequence[str], along: Sequence[str]
) -> list[tuple[float, float]]:
    x, y, tilt = grid
    return [turn((x[a], y[b]), -tilt) for a, b in product(across, along)]


def plan_shift(mine: Sequence[Axes], other: Sequence[Axes]) -> tuple[float, float] | None:
    """Перенос точки плана `other` на план `mine`; None — планы не совмещаются однозначно.

    Сдвиг меряется по пересечениям общих осей в пунктах листа. Все пересечения всех сеток
    обязаны сойтись: у видов в разном масштабе общего сдвига нет.
    """
    steps: list[tuple[float, float]] = []
    for a, b in zip(mine, other, strict=False):
        across, along = sorted(a[0].keys() & b[0].keys()), sorted(a[1].keys() & b[1].keys())
        if abs(a[2] - b[2]) > _TILT_DEG or min(len(across), len(along)) < _MIN_COMMON:
            continue
        steps += [
            (p[0] - q[0], p[1] - q[1])
            for p, q in zip(_crossings(a, across, along), _crossings(b, across, along), strict=True)
        ]
    if not steps:
        return None
    dx, dy = (median(step[i] for step in steps) for i in (0, 1))
    if any(max(abs(x - dx), abs(y - dy)) > _SPREAD_PT for x, y in steps):
        return None
    return dx, dy
