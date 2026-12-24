"""Вертикали за крайними осями: целый контур, плита как опора, узлы и разрезы — не вертикали."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import pymupdf
import pytest
from shapely import union_all
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith import page_cache
from cad_monolith.axes import Axes
from cad_monolith.context import Ctx
from cad_monolith.elements import El
from cad_monolith.geom import polygons_of
from cad_monolith.hatch_family import HatchStyle
from cad_monolith.line_plans import Plan, extract
from cad_monolith.params import load_params

K = 35.28
NET = (200.0, 200.0, 600.0, 600.0)
SLAB = box(80, 180, 620, 620)
INNER = [box(x, y, x + 24, y + 24) for x in (240, 340, 440, 540) for y in (240, 340, 440, 540)]
STYLE = HatchStyle(0.24, 45, (0.0, 0.0, 0.0))


def _concrete(
    page: pymupdf.Page, shape: Polygon, step: float = 4.5, pen: float | None = 1.08,
    blank: Polygon | None = None,
) -> None:
    """Штриховка с контуром пером pen; blank — место под текстом, где штрихов нет."""
    draw = page.new_shape()
    for a, b in pairwise(shape.exterior.coords) if pen else ():
        draw.draw_line(a, b)
        draw.finish(width=pen, color=(0, 0, 0))
    x0, y0, x1, y1 = shape.bounds
    at = x0 - y1
    while at < x1 - y0:  # прямые x - y = at под 45°
        cut = (shape.difference(blank) if blank else shape).intersection(
            LineString([(y0 + at, y0), (y1 + at, y1)])
        )
        for part in getattr(cut, "geoms", [cut]):
            if part.length > 0.5:
                draw.draw_line(*part.coords)
                draw.finish(width=0.24, color=(0, 0, 0))
        at += step * math.sqrt(2)
    draw.commit()


def _line(page: pymupdf.Page, a: tuple[float, float], b: tuple[float, float], pen: float) -> None:
    page.draw_line(a, b, width=pen, color=(0, 0, 0))


def _extract(page: pymupdf.Page) -> tuple[list[El], dict[str, object]]:
    x0, y0, x1, y1 = NET
    window = (x0 - 28, y0 - 28, x1 + 28, y1 + 28)
    axes = Axes({1: x0, 2: x1}, {"А": y1, "Б": y0}, [y0], [x0])
    ctx = Ctx(page, load_params(None), page_cache.drawings(page), window, K, None)
    return extract(ctx, Plan(axes, window, NET, window, STYLE, (1, 2, 3)), K), ctx.log


def _run(
    shapes: Sequence[Polygon], *, slab: Polygon | None = SLAB
) -> tuple[list[El], dict[str, object]]:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in [*INNER, *shapes]:
            _concrete(page, shape)
        if slab:
            for a, b in pairwise(slab.exterior.coords):
                _line(page, a, b, 1.0)
        return _extract(page)


def _class_of(items: list[El], shape: Polygon) -> set[str]:
    return {
        e.cls for e in items
        if e.cls in ("vertical", "review") and e.geom.intersection(shape).area > 0.9 * shape.area
    }


def test_wall_beyond_outer_axis_is_not_cut() -> None:
    wall = box(84, 300, 300, 312)
    items, _ = _run([wall])
    own = [e for e in items if e.cls == "vertical" and e.geom.intersects(wall)]
    assert len(own) == 1 and own[0].geom.symmetric_difference(wall).area < 0.02 * wall.area
    assert [e.cls for e in items].count("slab") == 1


def test_detached_column_needs_slab_under_it() -> None:
    column = box(100, 500, 120, 520)
    beside = box(660, 400, 680, 420)
    items, _ = _run([column, beside])
    assert _class_of(items, column) == {"vertical"}
    assert _class_of(items, beside) == {"review"}
    # Без контура плиты опоры нет: колонна остаётся на проверку, а не пропадает.
    items, log = _run([column], slab=None)
    assert log["line_warning"] == "unstable_perimeter"
    assert _class_of(items, column) == {"review"}


def test_section_far_from_axes_is_only_counted() -> None:
    section = box(735, 100, 790, 160)
    items, log = _run([section])
    assert not any(e.geom.intersects(section) for e in items)
    assert log["hatch_far_contours"] == 1
    assert sum(e.cls == "vertical" for e in items) == len(INNER)


def test_wall_cut_by_sheet_edge_goes_to_review() -> None:
    wall = box(0, 300, 300, 312)
    items, _ = _run([wall])
    assert _class_of(items, wall) == {"review"}
    assert {e.details["reason"] for e in items if e.cls == "review"} == {"edge_cut"}


def test_style_and_slab_share_do_not_depend_on_drawings_around_plan() -> None:
    base, _ = _run([])
    table = [box(20 + 60 * i, 640 + 30 * j, 70 + 60 * i, 662 + 30 * j)
             for i in range(12) for j in range(5)]
    items, log = _run(table)
    assert log["hatch_selected"] == {"pen": 0.24, "angle": 45, "color": [0.0, 0.0, 0.0]}
    for cls in ("vertical", "slab"):
        a, b = (union_all([e.geom for e in run if e.cls == cls]) for run in (base, items))
        assert a.area > 0 and a.symmetric_difference(b).area < 1e-6


@pytest.mark.parametrize("pen", [1.32, 1.08])
def test_axis_does_not_quarter_round_column(pen: float) -> None:
    ring = Point(400, 200).buffer(9)
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in INNER:
            _concrete(page, shape)
        for x in (300.0, 400.0, 500.0):
            _concrete(page, translate(ring, x - 400), pen=pen, blank=box(x - 9, 191, x, 200))
            _line(page, (x, 150), (x, 650), 0.24)
        _line(page, (150, 200), (650, 200), 0.24)
        items, _ = _extract(page)
    columns = [e.geom for e in items if e.cls == "vertical" and e.geom.intersects(ring)]
    assert len(columns) == 1
    assert polygons_of(columns[0])[0].symmetric_difference(ring).area < 0.05 * ring.area


def test_filled_contour_beyond_window_is_whole() -> None:
    wall = box(84, 300, 300, 312)
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        page.draw_rect(pymupdf.Rect(*wall.bounds), color=(0, 0, 0), fill=(1, 1, 1), width=1.08)
        _concrete(page, wall, pen=None)
        for shape in INNER:
            _concrete(page, shape)
        for a, b in pairwise(SLAB.exterior.coords):
            _line(page, a, b, 1.0)
        assert _class_of(_extract(page)[0], wall) == {"vertical"}


def test_doubtful_gap_beyond_window_is_not_lost() -> None:
    gap = box(110, 300, 145, 312)
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in [*INNER, box(84, 300, 110, 312), box(145, 300, 300, 312)]:
            _concrete(page, shape)
        for y in (300, 312):
            _line(page, (110, y), (145, y), 1.08)
        for a, b in pairwise(SLAB.exterior.coords):
            _line(page, a, b, 1.0)
        items, _ = _extract(page)
        assert _class_of(items, gap) == {"review"}
        assert "unhatched_gap" in {e.details.get("reason") for e in items if e.cls == "review"}
