"""Сдвиг между планами одного листа — только по общим осям."""

from __future__ import annotations

import pytest

from cad_monolith.ray_grid import turn
from cad_monolith.twin_plan import plan_shift

X = {"1": 100.0, "2": 180.0, "3": 300.0}
Y = {"А": 400.0, "Б": 250.0}


def moved(points: dict[str, float], step: float, scale: float = 1.0) -> dict[str, float]:
    return {name: at * scale + step for name, at in points.items()}


def test_shift_is_measured_between_common_axes() -> None:
    other = (moved(X, 700), moved(Y, 30), 0.0)
    assert plan_shift([(X, Y, 0.0)], [other]) == pytest.approx((-700, -30))


def test_tilted_plans_shift_in_sheet_points() -> None:
    tilt = 12.0
    # Повёрнутая сетка того же плана, перенесённого по листу на (700, 0).
    dx, dy = turn((700.0, 0.0), tilt)
    found = plan_shift([(X, Y, tilt)], [(moved(X, dx), moved(Y, dy), tilt)])
    assert found == pytest.approx((-700, 0), abs=1e-6)


@pytest.mark.parametrize(
    "other",
    [
        (moved(X, 700, 0.5), moved(Y, 30, 0.5), 0.0),
        ({**moved(X, 700), "2": 885.0}, moved(Y, 30), 0.0),
        (moved(X, 700), moved(Y, 30), 5.0),
        ({"1": 800.0, "7": 900.0}, moved(Y, 30), 0.0),
    ],
    ids=["другой масштаб", "сдвинутая ось", "другой наклон", "одна общая ось"],
)
def test_plans_that_do_not_match_have_no_shift(
    other: tuple[dict[str, float], dict[str, float], float],
) -> None:
    assert plan_shift([(X, Y, 0.0)], [other]) is None
