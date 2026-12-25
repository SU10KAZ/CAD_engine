"""Плита по образцу «контур перекрытия»: синтетические листы."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import pymupdf
import pytest
from shapely.geometry import box

from cad_monolith.contour_plates import ContourPlates, contour_plates, foundation_fill
from cad_monolith.geometry_source import probe

K = 70.55
THICK, THIN = 1.13, 0.51


def sheet(*, legend: bool = True, samples: int = 1) -> pymupdf.Page:
    page = pymupdf.open().new_page(width=1000, height=900)
    if legend:
        for i in range(samples):
            y = 800 + 30 * i
            put(page, 860, y, "- контур перекрытия")
            page.draw_rect((820, y - 8, 850, y), color=(0, 0, 0), width=0.99 - 0.3 * i)
    return page


def put(page: pymupdf.Page, x: float, y: float, text: str) -> None:
    page.insert_text((x, y), text, fontname="F0", fontsize=9, fontfile=_font_file())


def _font_file() -> str:
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(name).exists():
            return name
    pytest.skip("нет шрифта с кириллицей")


def path(page: pymupdf.Page, points: Sequence[tuple[float, float]], width: float = THICK) -> None:
    for a, b in pairwise(points):
        page.draw_line(a, b, color=(0, 0, 0), width=width)


def run(page: pymupdf.Page) -> ContourPlates | None:
    window = tuple(page.rect)
    return contour_plates(page, window, box(*window), K)


SQUARE = [(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)]


def test_closed_contour_with_capital_marks_is_a_plate() -> None:
    page = sheet()
    path(page, SQUARE)
    put(page, 300, 300, "Кп6")
    found = run(page)
    assert found is not None
    assert [g.area for g in found.slabs] == pytest.approx([160_000], rel=1e-3)
    assert not found.unsure and not found.cuts


@pytest.mark.parametrize(("legend", "samples"), [(False, 1), (True, 2)])
def test_without_a_single_legend_sample_nothing_is_built(legend: bool, samples: int) -> None:
    page = sheet(legend=legend, samples=samples)
    path(page, SQUARE)
    put(page, 300, 300, "Кп6")
    assert run(page) is None


def test_area_of_another_volume_is_not_a_plate() -> None:
    page = sheet()
    path(page, SQUARE)
    path(page, [(500, 100), (800, 100), (800, 500), (500, 500)])
    put(page, 300, 300, "Кп6")
    put(page, 600, 300, "Конструкции пристроек")
    put(page, 600, 330, "t=300")
    found = run(page)
    assert found is not None
    assert [g.bounds[2] for g in found.slabs] == pytest.approx([500], abs=1)
    assert not found.unsure


def test_labelled_area_without_capitals_is_only_shown() -> None:
    page = sheet()
    path(page, SQUARE)
    path(page, [(500, 100), (800, 100), (800, 500), (500, 500)])
    put(page, 300, 300, "Кп6")
    put(page, 600, 300, "t=200")
    found = run(page)
    assert found is not None
    assert len(found.slabs) == 1 and len(found.unsure) == 1


def test_thickness_label_is_enough_when_the_sheet_has_no_capitals() -> None:
    page = sheet()
    path(page, SQUARE)
    put(page, 300, 300, "t=200")
    found = run(page)
    assert found is not None and len(found.slabs) == 1


@pytest.mark.parametrize("bridge", [True, False])
def test_gap_is_closed_only_along_a_drawn_line(bridge: bool) -> None:
    page = sheet()
    path(page, [(300, 100), (500, 100), (500, 500), (100, 500), (100, 100), (270, 100)])
    if bridge:
        path(page, [(270, 102), (300, 102)], THIN)
    put(page, 300, 300, "Кп6")
    assert (run(page) is not None) is bridge


@pytest.mark.parametrize("step", [16, 30])
def test_hidden_edge_follows_an_even_dash_chain(step: int) -> None:
    page = sheet()
    path(page, [(100, 500), (100, 100), (500, 100), (500, 500), (100, 500)][:4])
    path(page, [(100, 500), (102, 500)])
    x = 102
    while x < 500:
        path(page, [(x, 500), (min(x + 10, 500), 500)], THIN)
        x += step
    put(page, 300, 300, "Кп6")
    assert (run(page) is not None) is (step == 16)


def test_plan_cut_by_the_sheet_is_closed_and_marked() -> None:
    page = sheet()
    path(page, [(100, 500), (100, 100), (500, 100), (500, 500)])
    put(page, 300, 300, "Кп6")
    found = run(page)
    assert found is not None
    assert len(found.slabs) == 1 and len(found.cuts) == 1


def test_line_running_beyond_the_cut_forbids_it() -> None:
    page = sheet()
    path(page, [(100, 500), (100, 100), (500, 100), (500, 500)])
    path(page, [(300, 400), (300, 600)], THIN)
    put(page, 300, 300, "Кп6")
    assert run(page) is None


def fill_page(*, note: bool, closed: bool = True, tone: int = 248) -> pymupdf.Page:
    page = pymupdf.open().new_page(width=1000, height=900)
    light = (tone / 255,) * 3
    page.draw_rect((100, 100, 800, 500), color=None, fill=light)
    page.draw_rect((200, 200, 210, 210), color=None, fill=(1, 1, 1))
    page.draw_rect((820, 792, 850, 800), color=None, fill=(245 / 255,) * 3)
    put(page, 860, 800, "- поверхность фундамента паркинга")
    border = [(500, 100), (800, 100), (800, 500), (500, 500), (500, 100)]
    path(page, border if closed else border[:-1])
    if note:
        put(page, 600, 300, "Конструкции пристроек")
    return page


def foundation(page: pymupdf.Page) -> list[float]:
    window = tuple(page.rect)
    paints = probe(page, window).paints
    return [g.area for g in foundation_fill(page, paints, window, box(*window), K)]


def test_foundation_takes_the_tone_named_in_the_legend() -> None:
    assert foundation(fill_page(note=False, tone=245)) == pytest.approx([280_000], rel=2e-3)


def test_other_tone_without_a_proved_border_is_refused() -> None:
    assert foundation(fill_page(note=False)) == []


def test_foundation_leaves_out_the_area_of_another_volume() -> None:
    assert foundation(fill_page(note=True)) == pytest.approx([160_000], rel=5e-3)


def test_unproved_border_with_another_volume_refuses_the_whole_fill() -> None:
    assert foundation(fill_page(note=True, closed=False)) == []
