"""Плита по подписи толщины: область своих толстых линий, стены, пустоты, покрытие."""

from __future__ import annotations

from itertools import pairwise

import pytest
from shapely import union_all
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith.labelled_plates import plates, roof

K = 35.0
# Округление узлов сетки сдвигает край до половины шага.
TOL = 1e-3
STEPS = (0.12, 0.24, 0.36, 0.48)
WINDOW = box(-20, -20, 420, 320)


def _ring(x0: float, y0: float, x1: float, y1: float) -> list[tuple[LineString, float]]:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return [(LineString(pair), 0.84) for pair in pairwise(pts)]


def _plates(
    pens: list[tuple[LineString, float]], *labels: Point, walls: Polygon | None = None
) -> list[Polygon]:
    solid = walls if walls is not None else Polygon()
    return plates(pens, labels, solid, WINDOW, K, steps=STEPS, share=1.2)


def test_only_the_labelled_region_is_a_plate() -> None:
    pens = _ring(0, 0, 150, 300) + _ring(250, 0, 400, 100)
    (one,) = _plates(pens, Point(40, 40))
    assert one.area == pytest.approx(150 * 300, rel=TOL)
    assert len(_plates(pens, Point(40, 40), Point(300, 50))) == 2
    assert _plates(pens, Point(200, 200)) == [] and _plates(pens) == []


def test_open_edge_gives_no_plate() -> None:
    assert _plates(_ring(0, 0, 150, 300)[:-1], Point(40, 40)) == []


def test_closed_region_without_a_label_stays_empty_but_a_column_does_not() -> None:
    column = box(100, 100, 110, 110)
    pens = _ring(0, 0, 200, 300) + _ring(50, 50, 80, 90) + _ring(100, 100, 110, 110)
    (one,) = _plates(pens, Point(20, 200), walls=column)
    assert len(one.interiors) == 1
    assert one.area == pytest.approx(200 * 300 - 30 * 40, rel=TOL)


def test_plate_takes_the_wall_it_rests_on_but_not_its_continuation() -> None:
    wall = box(-10, 0, 0, 300)
    pens = _ring(0, 0, 150, 100)
    (one,) = _plates(pens, Point(40, 40), walls=wall)
    x0, _, _, y1 = one.bounds
    assert x0 < -9 and y1 < 130


def test_nested_plate_is_cut_from_the_outer_one() -> None:
    pens = _ring(0, 0, 200, 300) + _ring(50, 50, 120, 120)
    big, small = sorted(_plates(pens, Point(20, 200), Point(80, 80)), key=lambda g: -g.area)
    assert big.intersection(small).area < 1e-6
    assert big.area + small.area == pytest.approx(200 * 300, rel=TOL)


def test_roof_edge_needs_a_label_and_a_single_contour() -> None:
    pens = _ring(0, 0, 400, 300)
    ink = union_all([g for g, _ in pens]).buffer(1)

    def outline(*labels: Point) -> Polygon | None:
        return roof(pens, ink, labels, WINDOW, steps=STEPS, share=1.2)

    found = outline(Point(100, 100))
    assert found is not None and found.area == pytest.approx(400 * 300, rel=TOL)
    assert outline() is None and outline(Point(410, 310)) is None
