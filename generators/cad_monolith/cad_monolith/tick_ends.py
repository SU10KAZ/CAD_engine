"""Спорный конец размера: вторая засечка вплотную к первой на той же размерной линии.

Размер читается между соседними засечками. Когда у его конца стоят две засечки вплотную
(привязка к оси и к грани в 50 мм от неё), середина подписи не различает, до какой из них
размер: её допуск 1 pt пропускает оба варианта. Если варианты дают разный масштаб, такой размер
контролем не становится: выбрать конец по одной подписи нельзя.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

# Сдвиг конца на 2 pt сдвигает середину размера на 1 pt — допуск середины подписи.
NEAR_PT: Final = 2.
MID_TOLERANCE_PT: Final = 1.
# Допуск согласия масштаба: варианты ближе этого на проверку не влияют.
SCALE_TOLERANCE: Final = .005


def contested(positions: Sequence[float], start: float, end: float, mid: float) -> bool:
    """Есть другой вариант концов под той же подписью, и он меняет масштаб сверх допуска."""
    length = end-start
    if length <= 0:
        return False
    starts = [p for p in positions if abs(p-start) <= NEAR_PT]
    ends = [p for p in positions if abs(p-end) <= NEAR_PT]
    return any(
        (a, b) != (start, end) and b > a
        and abs(mid-(a+b)/2) <= MID_TOLERANCE_PT
        and abs((b-a)/length-1) > SCALE_TOLERANCE
        for a in starts for b in ends
    )
