"""Шахта, у которой проём в стене начерчен толстым пунктиром."""

import pytest
from shapely import union_all
from shapely.geometry import box

from cad_monolith.opening_marks import Stroke, shaft_marks

K = 35.278
PEN, WALL = 0.24, 1.38
X0, Y0, X1, Y1 = 100.0, 100.0, 150.0, 175.0


def _line(a: tuple[float, float], b: tuple[float, float], pen: float = WALL) -> Stroke:
    return a, b, pen


def _strokes(gap: float, *, dash: float = 6.0, pen: float = WALL) -> list[Stroke]:
    result = [
        _line((X0, Y0), (X1, Y0)), _line((X1, Y0), (X1, Y1)), _line((X0, Y1), (X1, Y1)),
        # Знак шахты: два отрезка с общим изломом.
        _line((X0, Y1), (X0+10, Y0+10), PEN), _line((X0+10, Y0+10), (X1, Y0), PEN),
    ]
    y = Y0
    while y < Y1:
        result.append(_line((X0, y), (X0, min(Y1, y+dash)), pen))
        y += dash+gap
    return result


WALLS = union_all([box(X0-6, Y0-6, X1+6, Y0), box(X1, Y0, X1+6, Y1), box(X0-6, Y1, X1+6, Y1+6)])


def test_bold_dashes_between_walls_close_the_shaft() -> None:
    marks = shaft_marks(_strokes(2.0), WALLS, K)
    assert len(marks) == 1
    assert marks[0].framed
    assert marks[0].shape.equals(box(X0, Y0, X1, Y1))


@pytest.mark.parametrize("strokes", [_strokes(12.0), _strokes(2.0, pen=0.48)])
def test_wide_gaps_or_medium_pen_do_not_close_it(strokes: list[Stroke]) -> None:
    unsure: list[object] = []
    assert not shaft_marks(strokes, WALLS, K, unframed=unsure)
    assert len(unsure) == 1


def test_dashes_ending_in_the_open_do_not_close_it() -> None:
    walls = union_all([box(X1, Y0, X1+6, Y1)])
    unsure: list[object] = []
    assert not shaft_marks(_strokes(2.0), walls, K, unframed=unsure)
