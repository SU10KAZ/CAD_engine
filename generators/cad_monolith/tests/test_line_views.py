"""Несколько линейных планов на листе: своя сетка, рамка и штриховка у каждого. Только синтетика."""

from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import pymupdf
import pytest
from shapely.geometry import box

from cad_monolith import line_plans, line_views
from cad_monolith.axes import Axes
from cad_monolith.elements import El
from cad_monolith.hatch_family import HatchStyle, same_family, upright
from cad_monolith.line_views import Family, families, view_masks, view_style
from cad_monolith.params import load_params
from cad_monolith.pipeline import _safe_page
from cad_monolith.plan_regions import Region
from tests.test_plan_grids import Place, _grid, _page

type Rec = dict[str, Any]

TOP, BOTTOM = (0., 0., 1., .47), (0., .48, 1., 1.)
BLACK, GRAY = (0., 0., 0.), (.75, .75, .75)
STYLE = HatchStyle(.24, 135, BLACK)


def _record(
    second: list[Place] | None = None, *, rows: int = 4, partial: bool = False,
    regions: tuple[Region, ...] = (TOP, BOTTOM), rotation: int = 0, single: bool = False,
) -> Rec:
    """Запись прохода по рамкам для листа 1000 × 1700 с планами сверху и снизу."""
    with pymupdf.open() as pdf, ExitStack() as patches:
        page = pdf.new_page(width=1000, height=1700)
        places = _grid(page, 60, 40, 150)
        if not single:
            places += _grid(page, 60, 860, 150, rows=rows) + (second or [])
        words = _page(page, places)
        page.set_rotation(rotation)
        text = "Схема расположения несущих конструкций 5 этажа"
        patches.enter_context(patch.object(line_plans, "words", return_value=words))
        patches.enter_context(patch.object(line_plans.page_cache, "text", return_value=text))
        return _safe_page(pdf, 1, None, load_params(), regions=regions, partial_views=partial)


def test_each_region_gets_the_grid_of_its_own_plan() -> None:
    record = _record()
    assert record["status"] == "scale_unconfirmed" and record["axes"] is None
    views = record["diagnostics"]["region_candidates"]
    assert [v["roi"] for v in views] == [1, 2]
    for view, y in zip(views, (640, 1460), strict=True):
        assert view["building_axes"] == {"5": view["axes"]}
        assert view["axes"]["y_pt"]["5/А"] == pytest.approx(y, abs=.5)
        x0, y0, x1, y1 = view["line_frame"]["net"]
        assert x0 < x1 and y0 < y < y1 + 1
        assert set(view["line_confirmed_marks"]) == {f"5/{c}" for c in "12345АБВГ"}
    # Порядок видов задаёт разметка листа, а не положение планов.
    swapped = _record(regions=(BOTTOM, TOP))["diagnostics"]["region_candidates"]
    assert [v["axes"] for v in swapped] == [views[1]["axes"], views[0]["axes"]]


def test_regions_are_visual_when_the_page_is_turned() -> None:
    # Поворот на 90°: верх листа PDF уходит вправо.
    right, left = (.53, 0., 1., 1.), (0., 0., .52, 1.)
    views = _record(regions=(right, left), rotation=90)["diagnostics"]["region_candidates"]
    assert [round(v["axes"]["y_pt"]["5/А"]) for v in views] == [640, 1460]


@pytest.mark.parametrize(("regions", "reason"), [
    ((TOP, (0., .60, 1., 1.)), "plan_outside_region"),
    (((0., 0., 1., 1.), (0., 0., .1, .01)), "shared_region"),
    ((TOP, BOTTOM, (0., 0., .1, .01)), "region_without_plan"),
])
def test_plan_and_region_must_match_one_to_one(
    regions: tuple[Region, ...], reason: str,
) -> None:
    diag = _record(regions=regions)["diagnostics"]
    assert diag["line_views"]["refused"] == reason
    assert all("line_frame" not in v for v in diag["region_candidates"])


@pytest.mark.parametrize("second", [{"rows": 2}, {"second": [("5/9", 500., 1200.)]}])
def test_unread_plan_refuses_the_sheet_unless_partial_is_asked(second: dict[str, Any]) -> None:
    diag = _record(**second)["diagnostics"]
    assert diag["line_views"]["refused"] == "unread_plan" and diag["line_views"]["read"] == 1
    assert all("line_frame" not in v for v in diag["region_candidates"])

    diag = _record(**second, partial=True)["diagnostics"]
    assert "refused" not in diag["line_views"] and diag["line_views"]["unread"]
    read, lost = diag["region_candidates"]
    assert read["axes"]["y_pt"]["5/А"] == pytest.approx(640, abs=.5) and read["line_frame"]
    # Непрочитанный план не потерян: рамка стоит, причина названа.
    assert (lost["roi"], lost["axes"], lost["building_axes"]) == (2, None, {})
    assert lost["reason"] and "line_frame" not in lost


def test_partial_needs_a_separate_region_for_the_unread_plan() -> None:
    diag = _record(rows=2, partial=True, regions=((0., 0., 1., 1.), (0., 0., .1, .01)))[
        "diagnostics"
    ]
    assert diag["line_views"]["refused"] == "shared_region"


@pytest.mark.parametrize("partial", [False, True])
def test_sheet_with_one_plan_keeps_the_former_path(partial: bool) -> None:
    record = _record(single=True, partial=partial)
    assert "line_views" not in record["diagnostics"]
    views = record["diagnostics"]["region_candidates"]
    assert all("line_frame" not in v for v in views)


def test_failure_of_the_reader_keeps_the_region_record() -> None:
    with patch.object(line_plans, "locate_views", side_effect=ValueError("bad")):
        diag = _record()["diagnostics"]
    assert diag["line_views"] == {"refused": "ValueError: bad"}
    assert len(diag["region_candidates"]) == 2


def test_family_is_compared_as_seen_on_the_sheet() -> None:
    # Лист повёрнут: в PDF угол другой, на бумаге тот же.
    turned = HatchStyle(.24, 45, BLACK)
    assert upright(turned, 90) == STYLE == upright(STYLE, 0) == upright(STYLE, 180)
    assert same_family(HatchStyle(.28, 135, BLACK), STYLE)
    # Чужие штриховки: перо вдвое толще, серая заливка, другой угол — и отказ без голоса.
    for own in (HatchStyle(.48, 135, BLACK), HatchStyle(.24, 135, GRAY),
                HatchStyle(.24, 125, BLACK), upright(turned, 0), None):
        assert not same_family(own, STYLE)


def test_view_style_needs_the_only_family_of_its_building() -> None:
    known = [Family("7", STYLE, (12, 13)), Family("5", HatchStyle(.24, 45, BLACK), (3,))]
    own = HatchStyle(.24, 45, BLACK)
    assert view_style(own, "7", 90, known) == (own, (12, 13))
    assert view_style(own, "7", 0, known) == (None, ())
    assert view_style(own, "6", 90, known) == (None, ())
    assert view_style(own, "7", 90, [*known, Family("7", own, (20,))]) == (None, ())
    assert view_style(None, "7", 90, known) == (None, ())


def _plan(style: HatchStyle | None, peers: tuple[int, ...], building: str = "7") -> line_plans.Plan:
    axes = Axes({1: 10., 2: 90.}, {"А": 10., "Б": 90.}, [90.], [10.], building_suffix=building)
    net = (10., 10., 90., 90.)
    return line_plans.Plan(axes, net, net, net, style=style, peers=peers)


def test_families_merge_turned_sheets_and_keep_buildings_apart() -> None:
    with pymupdf.open() as pdf:
        for rotation in (0, 90, 0, 0):
            pdf.new_page(width=100, height=100).set_rotation(rotation)
        turned = HatchStyle(.24, 45, BLACK)
        plans = {
            1: _plan(STYLE, (1, 3)), 2: _plan(turned, (2,)), 3: _plan(STYLE, (3,), "5"), 4: None,
        }
        assert families(pdf, plans) == [Family("7", STYLE, (1, 2, 3)), Family("5", STYLE, (3,))]
        assert families(pdf, {4: None, 1: _plan(None, ())}) == []


def test_contours_of_the_neighbour_plan_do_not_enter_the_view() -> None:
    own = El("w1", "vertical", box(20, 20, 30, 30), {})
    strange = El("r1", "review", box(150, 20, 160, 30), {})
    with pymupdf.open() as pdf, ExitStack() as patches:
        page = pdf.new_page(width=300, height=100)
        p = load_params()
        patches.enter_context(patch.object(line_views, "leading_style", return_value=STYLE))
        read = patches.enter_context(
            patch.object(line_plans, "extract", return_value=[own, strange])
        )
        known, others = [Family("7", STYLE, (12,))], [(110., 10., 190., 90.)]
        items, log = view_masks(page, _plan(None, ()), 35., p, p, known, others, "Схема")
        assert items == [own] and log["other_view_contours"] == 1
        ctx, plan, _ = read.call_args.args
        assert (plan.style, plan.peers, ctx.title) == (STYLE, (12,), "Схема")
        read.return_value = [own, El("w2", "vertical", box(150, 20, 160, 30), {})]
        with pytest.raises(ValueError, match="overlapping_views"):
            view_masks(page, _plan(None, ()), 35., p, p, known, others, None)


def test_plans_side_by_side_keep_their_own_marks() -> None:
    with pymupdf.open() as pdf, ExitStack() as patches:
        page = pdf.new_page(width=2100, height=1000)
        words = _page(page, _grid(page, 60, 40, 150) + _grid(page, 1100, 100, 150))
        patches.enter_context(patch.object(line_plans, "words", return_value=words))
        patches.enter_context(patch.object(
            line_plans.page_cache, "text", return_value="Схема расположения несущих конструкций"
        ))
        views = line_views.region_views(
            page, load_params(), ((0., 0., .47, 1.), (.5, 0., 1., 1.)),
        )
    assert views is not None
    found = views["region_candidates"]
    assert isinstance(found, list)
    assert [round(v["axes"]["x_pt"]["5/1"]) for v in found] == [210, 1250]
