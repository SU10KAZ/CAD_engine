"""cad_walls v1.34: очень плотный контур стен упрощается перед замыканием плиты."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from cad_walls import slab
from cad_walls.params import Params, load_params

PARAMS = Path(__file__).resolve().parents[1] / "params" / "v1.json"


@pytest.fixture(name="p")
def _params() -> Params:
    return load_params(PARAMS)


def _toothed_wall(x0: float, y0: float, x1: float, y1: float, teeth: int) -> Polygon:
    """Стена, у которой длинные грани изрезаны зубцами по 1 мм: шум штриховки исходного листа."""
    step = (x1 - x0) / teeth
    low = [(x0 + i * step, y0 - (i % 2)) for i in range(teeth + 1)]
    high = [(x0 + i * step, y1 + (i % 2)) for i in range(teeth, -1, -1)]
    return Polygon([*low, *high])


def _floor(teeth: int) -> list[Polygon]:
    wall = 300.0
    return [
        _toothed_wall(0, 0, 60_000, wall, teeth),
        _toothed_wall(0, 40_000 - wall, 60_000, 40_000, teeth),
        Polygon([(0, 0), (wall, 0), (wall, 40_000), (0, 40_000)]),
        Polygon([(60_000 - wall, 0), (60_000, 0), (60_000, 40_000), (60_000 - wall, 40_000)]),
    ]


def test_dense_outline_is_thinned_and_named(p: Params) -> None:
    data = slab.build_slab(_floor(20_000), p)
    assert "slab_dense_outline" in [i.code for i in data.issues]
    assert data.shell is not None
    assert math.isclose(data.shell.area, 60_000 * 40_000, rel_tol=1e-3)


def test_ordinary_outline_is_untouched(p: Params) -> None:
    src = slab._union(_floor(50))
    same, issues = slab._closed_dense(src, p)
    assert same is src and issues == []
