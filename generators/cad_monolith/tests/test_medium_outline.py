"""Край плиты средним пером, когда толстым обведены только стены."""

from itertools import pairwise

import pytest
from shapely import union_all
from shapely.geometry import LineString, Polygon, box

from cad_monolith.line_plans import medium_outline

K = 35.278
NET = box(100, 100, 500, 400)
WINDOW = NET.buffer(28, join_style="mitre")
WALLS = [box(100, 180, 106, 220), box(494, 180, 500, 220), box(250, 200, 350, 206)]


def _ring(shape: Polygon) -> list[LineString]:
    points = list(shape.exterior.coords)
    return [LineString(pair) for pair in pairwise(points)]


def _edge(gap_mm: float = 0.0) -> list[LineString]:
    lines = _ring(box(100, 100, 500, 400))
    cut = box(280, 90, 280 + gap_mm / K, 110)
    parts: list[LineString] = []
    for line in lines:
        rest = line.difference(cut) if gap_mm else line
        parts += [g for g in getattr(rest, "geoms", [rest]) if isinstance(g, LineString)]
    return parts


def _outline(
    medium: list[LineString], extra_thick: list[LineString] | None = None
) -> Polygon | None:
    thick = [line for wall in WALLS for line in _ring(wall)] + (extra_thick or [])
    return medium_outline(thick, medium, WINDOW, NET, union_all(WALLS), K)


@pytest.mark.parametrize("gap", [0.0, 60.0, 100.0])
def test_closed_medium_edge_is_the_slab(gap: float) -> None:
    shape = _outline(_edge(gap))
    assert shape is not None
    assert shape.area == pytest.approx(400*300, rel=0.002)


def test_wide_gap_is_not_closed() -> None:
    assert _outline(_edge(600.0)) is None


def test_thick_lines_away_from_walls_mean_another_edge_pen() -> None:
    assert _outline(_edge(), [LineString([(110, 390), (490, 390)])]) is None


def test_outline_cutting_off_a_wall_is_refused() -> None:
    assert _outline(_ring(box(100, 100, 400, 400))) is None


def test_dimension_tick_on_the_edge_does_not_change_the_slab() -> None:
    shape = _outline([*_edge(), LineString([(300, 100), (304, 94)])])
    assert shape is not None
    assert shape.area == pytest.approx(400*300, rel=0.002)
