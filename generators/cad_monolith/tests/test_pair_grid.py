"""Автостоянка: сетка из осей «П.31», чьи кружки стоят с двух сторон плана."""

import pytest

from cad_monolith import line_plans
from cad_monolith.axis_markers import Bubble, Marks
from cad_monolith.hatch_family import HatchStyle
from cad_monolith.pair_grid import pair_grid, parking_words

R = 10.0


def _marks(*, letters: str = "АТФЭ") -> Marks:
    marks: Marks = {}
    for i, n in enumerate((1, 8, 31, 33, 48)):
        marks[f"П/{n}"] = [Bubble(200+300*i, 80, R), Bubble(200+300*i, 900, R)]
    for i, ch in enumerate(letters):
        marks[f"П/{ch}"] = [Bubble(100, 800-200*i, R), Bubble(1500, 800-200*i, R)]
    return marks


def test_only_axes_marked_on_both_sides_are_taken() -> None:
    marks = _marks()
    marks["П/2"] = [Bubble(260, 900, R)]
    marks["П/15"] = [Bubble(700, 80, R), Bubble(860, 900, R)]  # ось второй сетки под углом
    found = pair_grid(marks)
    assert found is not None
    grid, local, _ = found
    assert sorted(grid.x_by_num) == [1, 8, 31, 33, 48]
    assert grid.y_by_let == {"А": 800, "Т": 600, "Ф": 400, "Э": 200}
    assert set(local) == set(grid.x_labels.values()) | set(grid.y_labels.values())


def test_inset_with_the_same_axes_does_not_spoil_the_main_plan() -> None:
    marks = _marks()
    for i, ch in enumerate("АТФЭ"):
        marks[f"П/{ch}"] += [Bubble(150, 1400-90*i, R), Bubble(700, 1400-90*i, R)]
    found = pair_grid(marks)
    assert found is not None
    assert found[0].y_by_let == {"А": 800, "Т": 600, "Ф": 400, "Э": 200}


def test_broken_order_of_axes_is_refused() -> None:
    assert pair_grid(_marks(letters="АФТЭ")) is None


def test_few_repeated_axes_are_not_a_parking_plan() -> None:
    words = [(0., 0., 9., 9., s) for s in ("П.1", "П.1", "П.47", "П.47", "П.А", "П.Ч")]
    assert parking_words(words) == []
    names = ("П.1", "П.8", "П.31", "П.48", "П.А", "П.Т", "П.Ф", "П.Э")
    assert len(parking_words([(0., 0., 9., 9., s) for s in names*2])) == 16


@pytest.mark.parametrize("other", [None, HatchStyle(0.24, 45, (0., 0., 0.))])
def test_two_parking_sheets_must_agree_on_the_hatch(other: HatchStyle | None) -> None:
    own = HatchStyle(0.24, 135, (0., 0., 0.))
    assert line_plans._mutual_style({4: own, 5: own}, 4) == (own, [5])
    assert line_plans._mutual_style({4: own, 5: other}, 4) == (None, [])
    assert line_plans._mutual_style({4: own}, 4) == (None, [])
