"""Подпись толщины и надпись соседнего тома указывают на область выноской."""

from __future__ import annotations

import pymupdf
import pytest
from shapely.geometry import LineString, box

from cad_monolith.contour_plates import stroke_lines
from cad_monolith.label_anchors import Labels, labels
from tests.test_contour_plates import path, put

THIN = 0.24
AREA = box(0, 0, 1000, 900)


def framed(x: float = 300, y: float = 300) -> pymupdf.Page:
    """Рамка из двух ячеек: отметка над толщиной."""
    page = pymupdf.open().new_page(width=1000, height=900)
    put(page, x + 4, y - 4, "-2,000")
    put(page, x + 4, y + 10, "t=200")
    path(page, [(x, y - 14), (x + 40, y - 14), (x + 40, y + 14), (x, y + 14), (x, y - 14)], THIN)
    path(page, [(x, y), (x + 40, y)], THIN)
    return page


def read(page: pymupdf.Page) -> Labels:
    thin: list[LineString] = [g for g, w, _ in stroke_lines(page) if w < 0.45]
    return labels(page, thin, AREA)


def at(found: Labels) -> list[tuple[int, int]]:
    return [(round(p.x), round(p.y)) for t in found.plates for p in t.points]


def test_label_inside_its_plate_points_at_itself() -> None:
    found = read(framed())
    assert [(t.mm, t.level) for t in found.plates] == [(200, "-2.000")]
    assert box(300, 286, 340, 314).contains(found.plates[0].points[0])


def test_leader_is_followed_through_its_bend() -> None:
    page = framed()
    path(page, [(340, 300), (400, 300), (450, 200)], THIN)
    assert at(read(page)) == [(450, 200)]


def test_line_running_through_the_frame_is_not_a_leader() -> None:
    page = framed()
    path(page, [(320, 200), (320, 500)], THIN)
    assert box(300, 286, 340, 314).contains(read(page).plates[0].points[0])


def test_hatching_around_the_frame_gives_no_leader() -> None:
    page = framed()
    for i in range(4):
        path(page, [(340, 288 + 7 * i), (400, 330 + 7 * i)], THIN)
    assert box(300, 286, 340, 314).contains(read(page).plates[0].points[0])


def test_neighbour_note_points_with_the_leader_of_its_shelf() -> None:
    page = pymupdf.open().new_page(width=1000, height=900)
    put(page, 600, 200, "Конструкции корпуса 5")
    path(page, [(595, 204), (720, 204)], THIN)
    path(page, [(595, 204), (520, 300)], THIN)
    assert [(round(p.x), round(p.y)) for p in read(page).foreign] == [(520, 300)]
    plain = pymupdf.open().new_page(width=1000, height=900)
    put(plain, 600, 200, "Конструкции корпуса 5")
    path(plain, [(10, 10), (20, 10)], THIN)
    found = read(plain).foreign
    assert len(found) == 1 and box(595, 185, 740, 210).contains(found[0])


@pytest.mark.parametrize(("step", "own"), [(30, True), (120, False)])
def test_plate_mark_stands_right_above_the_frame(step: float, own: bool) -> None:
    page = framed()
    put(page, 304, 310 - step, "Пм3")
    assert [t.own for t in read(page).plates] == [own]
