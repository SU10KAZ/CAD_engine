"""Укладка кабелей в сечении лотка: место каждого кабеля от оси, мм.

Ряды от дна, толстые кабели внизу. Внутри ряда порядок списка сохраняется слева направо: кто раньше
уходит вправо, тот правее. Лоток подходит, если все места внутри бортов (`fits`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

GAP = 1.0  # просвет между кабелями на модели, если место есть; в выборе ширины не участвует
EPS = 0.05


@dataclass(frozen=True)
class Slot:
    u: float
    v: float


def rows(ods: Sequence[float], inner: float) -> list[list[int]]:
    """Номера кабелей по рядам: каждый - в первый ряд, где есть место, начиная с толстых."""
    out: list[list[int]] = []
    left: list[float] = []
    for i in sorted(range(len(ods)), key=lambda i: (-ods[i], i)):
        n = next((n for n, free in enumerate(left) if ods[i] <= free + EPS), None)
        if n is None:
            out.append([])
            left.append(inner)
            n = len(out) - 1
        out[n].append(i)
        left[n] -= ods[i]
    return [sorted(r) for r in out]


def halves(ods: Sequence[float]) -> list[int]:
    """Отсек каждого кабеля при перегородке посередине: первые - слева, поровну по площади."""
    area = [d * d for d in ods]
    total, run, out = sum(area), 0.0, []
    for a in area:
        out.append(0 if run + a / 2 <= total / 2 + 1e-9 else 1)
        run += a
    return out


def in_tray(
    ods: Sequence[float], w: float, h: float, t: float, *, split: Sequence[int] | None = None
) -> list[Slot]:
    """Место каждого кабеля. `split` - отсек кабеля (0 - левый, 1 - правый) при перегородке."""
    if split is not None:
        out: list[Slot | None] = [None] * len(ods)
        half = w / 2
        for side in (0, 1):
            idx = [i for i, k in enumerate(split) if k == side]
            part = in_tray([ods[i] for i in idx], half, h, t)
            for i, s in zip(idx, part, strict=True):
                out[i] = Slot(s.u + (half / 2 if side else -half / 2), s.v)
        return [s for s in out if s is not None]
    inner = w - 2 * t
    slots = [Slot(0.0, 0.0)] * len(ods)
    base = -h / 2 + t
    lay = rows(ods, inner)
    spare = h - t - sum(max(ods[i] for i in row) for row in lay)
    up = min(GAP, max(0.0, spare) / max(1, len(lay) - 1))
    for row in lay:
        gap = min(GAP, max(0.0, inner - sum(ods[i] for i in row)) / max(1, len(row) - 1))
        total = sum(ods[i] + gap for i in row) - gap
        free = max(0.0, inner - total)
        # свободное место - промежутками, но не шире диаметра: кабели лежат рядом, а не россыпью
        step = min(free / (len(row) + 1), max(ods[i] for i in row))
        x = -(total + step * (len(row) - 1)) / 2
        for i in row:
            slots[i] = Slot(x + ods[i] / 2, base + ods[i] / 2)
            x += ods[i] + gap + step
        base += max(ods[i] for i in row) + up
    return slots


def fits(
    ods: Sequence[float], w: float, h: float, t: float, *, split: Sequence[int] | None = None
) -> bool:
    """Все ли кабели внутри бортов: ни один не шире отсека и не выше борта."""
    part = (
        [ods]
        if split is None
        else [[d for d, k in zip(ods, split, strict=True) if k == n] for n in (0, 1)]
    )
    inner = (w if split is None else w / 2) - 2 * t
    for q in part:
        if any(d > inner + EPS for d in q):
            return False
        if t + sum(max(q[i] for i in r) for r in rows(q, inner)) > h + EPS:
            return False
    return True
