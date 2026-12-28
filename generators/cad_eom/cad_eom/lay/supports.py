"""Опоры лотков: места вдоль трассы по шагу, у поворотов - с обеих сторон, подвес до плиты.

Шаг - из правила места (params/trays.v1.json). У фасонной детали опора стоит не дальше
`NEAR_BEND` от её края: ГОСТ Р 52868 испытывает поворот с опорами рядом со стыком, РД требует
дополнительных опор на поворотах.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from .path import Joint, Vec, add, at, frames, length, norm, sub
from .trays import params

NEAR_BEND = float(params()["supports"]["near_bend"])
NEAR_END = float(params()["supports"]["near_end"])
STEEP = 0.9  # круче 64° к горизонту - лоток вертикальный: спуск под 45° висит на подвесах


@dataclass(frozen=True)
class Support:
    """Опора: `pos` - середина планки, `axis` - вдоль планки, `rod` - от планки до плиты."""

    kind: str  # hanger | bracket
    pos: Vec
    axis: Vec
    w: int
    rod: int


def stations(total: float, step: float, bends: Sequence[tuple[float, float]] = ()) -> list[float]:
    """Расстояния опор от начала трассы; `bends` - начало и конец каждой фасонной детали."""
    if total <= 2 * NEAR_END:
        return [total / 2] if total > 0 else []
    fixed = [NEAR_END, total - NEAR_END]
    for a, b in bends:
        if a - NEAR_BEND > NEAR_END:
            fixed.append(a - NEAR_BEND)
        if b + NEAR_BEND < total - NEAR_END:
            fixed.append(b + NEAR_BEND)
    fixed.sort()
    out = [fixed[0]]
    for s in fixed[1:]:
        if s - out[-1] < NEAR_BEND:
            continue
        n = max(1, math.ceil((s - out[-1]) / step - 1e-6))
        a = out[-1]
        out += [a + (s - a) * k / n for k in range(1, n + 1)]
    if total - out[-1] > step / 2 + NEAR_END:
        out.append(total - NEAR_END)
    return out


def profile_length(w: float) -> int:
    """Длина П-профиля под лоток: на 100 мм шире лотка, ближайшая из ряда."""
    h = params()["hanger"]
    need = w + 2 * h["side"]
    return int(next((x for x in h["lengths"] if x >= need), round(need)))


def _bend_spans(pts: Sequence[Vec], joints: Sequence[Joint]) -> list[tuple[float, float]]:
    s = [0.0]
    for a, b in itertools.pairwise(pts):
        s.append(s[-1] + norm(sub(b, a)))
    out = []
    for j in joints:
        first = j.first if j.first >= 0 else max(0, j.at - 1)
        last = j.last if j.last >= 0 else min(len(s) - 1, j.at + 1)
        out.append((s[first], s[last]))
    return out


def along(
    pts: Sequence[Vec],
    joints: Sequence[Joint],
    *,
    w: float,
    h: float,
    step: float,
    slab: float | None,
    up: Vec | None = None,
) -> list[Support]:
    """Опоры лотка: на горизонтальном и наклонном участке - подвес к плите, на вертикальном - скоба.

    `slab` - низ плиты; его нет или лоток выше - подвес не строится (стоит на консоли или на полу).
    """
    fr = frames(pts, up)
    out: list[Support] = []
    bar = profile_length(w)
    for s in stations(length(pts), step, _bend_spans(pts, joints)):
        p, i = at(pts, s)
        d, side, n = fr[i]
        if abs(d[2]) > STEEP:
            out.append(Support("bracket", add(p, n, -(h / 2 + 12)), side, round(w + 80), 24))
        elif slab is not None and slab - p[2] > h / 2:
            # под наклонным лотком планка ниже: по вертикали до его дна дальше
            base = add(p, (0.0, 0.0, 1.0), -(h / 2 / math.sqrt(1 - d[2] ** 2) + 10))
            flat = (side[0], side[1], 0.0)
            out.append(Support("hanger", base, flat, bar, round(slab - base[2])))
    return out
