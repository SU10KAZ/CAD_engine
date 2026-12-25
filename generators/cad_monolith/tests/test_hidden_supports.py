"""Опора под балкой: пара невидимых черт обязана повторить размер вертикали листа."""

from __future__ import annotations

import pytest
from shapely import union_all
from shapely.geometry import LineString, box

from cad_monolith.hidden_supports import find
from cad_monolith.sheet_marks import Seg

K = 35.28
B300, L900 = 300 / K, 900 / K
STRIP = box(100, 100, 400, 100 + B300)
PYLONS = union_all([box(x, 300, x + L900, 300 + B300) for x in (100, 200)])


def _bar(x: float, pen: float = 2.0, y0: float = 100, y1: float = 100 + B300) -> Seg:
    return Seg(LineString([(x, y0), (x, y1)]), pen, True, 0.0)


def test_pair_of_hidden_lines_of_the_pylon_size_is_a_support() -> None:
    (found,) = find([STRIP], [_bar(150), _bar(150 + L900)], PYLONS, K)
    assert found.bounds == pytest.approx((150, 100, 150 + L900, 100 + B300))


def test_line_with_two_partners_proves_nothing() -> None:
    # Просвет между пилонами равен их длине: где опора, а где пролёт, не видно.
    bars = [_bar(150 + i * L900) for i in range(4)]
    assert find([STRIP], bars, PYLONS, K) == []


@pytest.mark.parametrize(
    "bars",
    [
        [_bar(150), _bar(150 + 1100 / K)],
        [_bar(150, 1.0), _bar(150 + L900, 1.0)],
        [_bar(150, y1=104), _bar(150 + L900, y1=104)],
        [_bar(150, y0=60, y1=160), _bar(150 + L900, y0=60, y1=160)],
        [_bar(150)],
    ],
)
def test_other_strokes_are_not_supports(bars: list[Seg]) -> None:
    assert find([STRIP], bars, PYLONS, K) == []


def test_size_seen_once_proves_nothing() -> None:
    once = box(100, 300, 100 + L900, 300 + B300)
    assert find([STRIP], [_bar(150), _bar(150 + L900)], once, K) == []
