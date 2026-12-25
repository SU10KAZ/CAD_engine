"""Виды с собственным заголовком: тип вида, вертикали по маркам, край плиты без легенды."""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf
import pytest
from shapely.geometry import Polygon, box

from cad_monolith.contour_plates import contour_plates
from cad_monolith.geometry_source import probe
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Layers, MaskProfile, extract
from cad_monolith.scale import ScaleInfo
from cad_monolith.titled_views import marked_fill, named_uprights, only_plates, view_kind
from tests.test_contour_plates import SQUARE, K, _font_file, path, put

WIN = (0.0, 0.0, 1000.0, 900.0)
SIDE = 10.0


def sheet(titles: Sequence[tuple[float, float, str]] = ()) -> pymupdf.Page:
    page = pymupdf.open().new_page(width=1000, height=900)
    for x, y, text in titles:
        page.insert_text((x, y), text, fontname="F0", fontsize=18, fontfile=_font_file())
    for i in range(12):
        put(page, 20 + 80 * i, 880, str(i))
    return page


def pylons(page: pymupdf.Page, count: int, marked: int, gray: float = 0.75) -> list[Polygon]:
    shapes = []
    for i in range(count):
        x, y = 100 + 80 * i, 200
        page.draw_rect((x, y, x + SIDE, y + SIDE), color=None, fill=(gray, gray, gray))
        shapes.append(box(x, y, x + SIDE, y + SIDE))
        if i < marked:
            put(page, x + 14, y + 8, f"К{i + 1}")
    return shapes


@pytest.mark.parametrize(
    ("lines", "kind"),
    [
        (["Схема расположения вертикальных несущих конструкций"], "vertical"),
        (["Схема расположения горизонтальных", "несущих конструкций -1-го этажа"], "horizontal"),
        (["Схема расположения фундаментной плиты"], "foundation"),
        (["Пристрой 7. Схема расположения фундамента"], "foundation"),
        (["Схема расположения конструкций", "покрытия галереи"], "horizontal"),
        # Без слова «вертикальных» или «горизонтальных» на виде и плита, и вертикали.
        (["Пристрой 7. Схема расположения несущих конструкций"], "combined"),
        (["Схема расположения несущих конструкций покрытия"], "horizontal"),
        (["Схема расположения перекрытия", "на отм. +3,000"], "horizontal"),
        (["План 1-го этажа"], None),
    ],
)
def test_kind_is_read_from_the_view_title(lines: list[str], kind: str | None) -> None:
    page = sheet([(120, 60 + 24 * i, text) for i, text in enumerate(lines)])
    assert view_kind(page, WIN) == kind


def test_two_titles_of_different_kinds_name_nothing() -> None:
    page = sheet(
        [
            (60, 60, "Схема расположения фундаментной плиты"),
            (60, 120, "Схема расположения вертикальных несущих конструкций"),
        ]
    )
    assert view_kind(page, WIN) is None


def test_title_of_the_neighbour_view_is_not_taken() -> None:
    page = sheet([(540, 60, "Схема расположения фундаментной плиты")])
    assert view_kind(page, (0.0, 0.0, 500.0, 900.0)) is None
    assert view_kind(page, (500.0, 0.0, 1000.0, 900.0)) == "foundation"


def test_marked_fill_is_upright_and_the_unmarked_rest_goes_to_review() -> None:
    page = sheet()
    pylons(page, 10, 8)
    sure, unsure = marked_fill(page, probe(page, WIN).paints, box(*WIN), K)
    assert (len(sure), len(unsure)) == (8, 2)


def test_tone_without_enough_marks_proves_nothing() -> None:
    page = sheet()
    pylons(page, 10, 6)
    assert marked_fill(page, probe(page, WIN).paints, box(*WIN), K) == ([], [])


def test_one_background_with_many_marks_is_not_an_upright() -> None:
    page = sheet()
    page.draw_rect((80, 180, 900, 700), color=None, fill=(0.9, 0.9, 0.9))
    for i in range(8):
        put(page, 120 + 80 * i, 300, f"К{i + 1}")
    assert marked_fill(page, probe(page, WIN).paints, box(*WIN), K) == ([], [])


def test_hatch_of_the_neighbour_building_without_marks_is_not_taken() -> None:
    page = sheet()
    shapes = pylons(page, 10, 2)
    assert named_uprights(page, shapes, box(*WIN)) == ([], shapes)
    page = sheet()
    shapes = pylons(page, 10, 9)
    sure, loose = named_uprights(page, shapes, box(*WIN))
    assert (len(sure), len(loose)) == (9, 1)


def test_titled_plate_needs_no_legend_but_needs_a_thickness() -> None:
    page = sheet()
    path(page, SQUARE)
    path(page, [(600, 100), (800, 100), (800, 400), (600, 400), (600, 100)])
    put(page, 300, 300, "t=300")
    put(page, 700, 250, "Кп6")
    window = box(*WIN)
    assert contour_plates(page, WIN, window, K) is None
    found = contour_plates(page, WIN, window, K, titled=True)
    assert found is not None
    assert [g.area for g in found.slabs] == pytest.approx([160_000], rel=1e-3)


def test_titled_plates_of_two_pens_are_both_taken_once() -> None:
    page = sheet()
    path(page, SQUARE, 1.6)
    path(page, [(600, 100), (800, 100), (800, 400), (600, 400), (600, 100)], 1.08)
    put(page, 300, 300, "t=300")
    put(page, 700, 250, "t=600")
    found = contour_plates(page, WIN, box(*WIN), K, titled=True)
    assert found is not None
    assert sorted(g.area for g in found.slabs) == pytest.approx([60_000, 160_000], rel=1e-3)


def test_titled_edge_closed_by_a_long_thin_border_is_only_shown() -> None:
    page = sheet()
    path(page, [(500, 100), (100, 100), (100, 500), (500, 500)], 1.08)
    path(page, [(500, 100), (500, 500)], 0.48)
    put(page, 300, 300, "t=300")
    found = contour_plates(page, WIN, box(*WIN), K, titled=True)
    assert found is not None
    assert not found.slabs
    assert len(found.unsure) == 1


def plan(page: pymupdf.Page, kind: str) -> Layers:
    scale = ScaleInfo("confirmed", K, "axis_grid", "dimension_checks_passed", None)
    grid = [(90.0, 90.0, 910.0, 510.0)]
    return extract(
        page.parent,
        page,
        WIN,
        [],
        grid,
        [scale],
        kind,
        load_params(None),
        MaskProfile(),
        titled=True,
    )


def test_gap_between_two_plates_is_not_an_opening() -> None:
    page = sheet()
    # Две плиты обнимают двор: на листе он не обведён как проём ни одной из них.
    path(page, [(100, 100), (500, 100), (500, 180), (180, 180), (180, 420), (500, 420)], 1.08)
    path(page, [(500, 420), (500, 500), (100, 500), (100, 100)], 1.08)
    path(page, [(500, 100), (900, 100), (900, 500), (500, 500)], 1.08)
    path(page, [(500, 180), (820, 180), (820, 420), (500, 420)], 1.08)
    # Проём внутри левой плиты обведён со всех сторон.
    path(page, [(110, 200), (170, 200), (170, 260), (110, 260), (110, 200)], 1.08)
    put(page, 120, 300, "t=300")
    put(page, 840, 300, "t=300")
    found = plan(page, "horizontal")
    assert sum(g.area for g in found.slab) == pytest.approx(800 * 400 - 640 * 240 - 3_600, rel=0.01)
    assert [g.area for g in found.openings] == pytest.approx([3_600], rel=0.05)
    gaps = [f for f in found.review if f.reason == "slab_unconfirmed"]
    assert [f.shape.area for f in gaps] == pytest.approx([640 * 240], rel=0.05)


@pytest.mark.parametrize("marks", [0, 1])
def test_plan_of_a_plate_alone_needs_no_uprights(marks: int) -> None:
    page = sheet()
    path(page, SQUARE, 1.08)
    put(page, 300, 300, "t=300")
    put(page, 300, 280, "Пм2")
    # Полосы парапета вдоль края залиты, как вертикали.
    page.draw_rect((110, 480, 490, 484), color=None, fill=(0.75, 0.75, 0.75))
    for i in range(marks):
        put(page, 400, 200 + 20 * i, f"К{i + 1}")
    assert only_plates(page, box(*WIN)) is (marks == 0)
    found = plan(page, "combined")
    assert [g.area for g in found.slab] == pytest.approx([160_000], rel=1e-2)
    assert not found.vertical
    assert ("missing_vertical" in found.notes) is (marks > 0)
    assert any(f.reason == "upright_unmarked" for f in found.review) is (marks == 0)


def test_unmarked_plan_does_not_prove_that_there_are_no_uprights() -> None:
    page = sheet()
    path(page, SQUARE, 1.08)
    put(page, 300, 300, "t=300")
    page.draw_rect((200, 200, 260, 210), color=None, fill=(0.75, 0.75, 0.75))
    assert not only_plates(page, box(*WIN))
    assert "missing_vertical" in plan(page, "combined").notes


def test_stair_outlined_on_three_sides_is_neither_plate_nor_opening() -> None:
    page = sheet()
    path(page, SQUARE, 1.08)
    path(page, [(260, 350), (200, 350), (200, 400), (260, 400)], 1.08)
    put(page, 300, 280, "Пм2")
    put(page, 300, 300, "t=300")
    found = plan(page, "horizontal")
    assert sum(g.area for g in found.slab) == pytest.approx(160_000 - 3_000, rel=1e-2)
    assert not found.openings
    doubt = [f.shape.area for f in found.review if f.reason == "slab_unconfirmed"]
    assert doubt == pytest.approx([3_000], rel=1e-2)
