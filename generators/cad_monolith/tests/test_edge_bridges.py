"""Плита вида с заголовком: разрывы обводки, полосы парапета и парный план вертикалей."""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith.contour_plates import ContourPlates, contour_plates
from cad_monolith.edge_bridges import Twin, bridged_plates, bridges, complete
from cad_monolith.geometry_source import probe
from cad_monolith.label_anchors import Labels, Tag
from tests.test_contour_plates import K, path, put, sheet

WIN = (0.0, 0.0, 1000.0, 900.0)
BOLD, WALL, NOTE = 1.08, 0.84, 0.24
type Points = list[tuple[float, float]]


def broken(gap: float) -> Points:
    """Обводка 400 на 400 pt с разрывом верхней стороны."""
    return [(300, 100), (100, 100), (100, 500), (500, 500), (500, 100), (300 + gap, 100)]


def read(
    page: pymupdf.Page, twin: Twin | None = None, win: tuple[float, float, float, float] = WIN
) -> ContourPlates | None:
    base = contour_plates(page, win, box(*win), K, titled=True)
    return complete(page, win, box(*win), K, probe(page, win).paints, base, twin)


def name(page: pymupdf.Page, x: float, y: float, text: str = "t=300") -> None:
    """Подпись толщины с маркой плиты над ней."""
    put(page, x, y - 20, "Пм1")
    put(page, x, y, text)


def titled(points: Sequence[tuple[float, float]]) -> pymupdf.Page:
    page = sheet(legend=False)
    path(page, points, BOLD)
    name(page, 300, 300)
    return page


def areas(found: ContourPlates | None) -> list[float]:
    return sorted(g.area for g in found.slabs) if found else []


def test_ends_on_one_line_close_a_short_gap() -> None:
    assert areas(read(titled(broken(20)))) == pytest.approx([160_000], rel=1e-3)


def test_long_empty_gap_is_not_closed() -> None:
    # 30 pt — это 2,1 м: на листе нет ни одной линии, которая вела бы край дальше.
    assert areas(read(titled(broken(30)))) == []


@pytest.mark.parametrize(("pen", "closed"), [(WALL, True), (NOTE, False)])
def test_long_gap_is_closed_only_by_a_wall_face_inside_it(pen: float, closed: bool) -> None:
    page = titled(broken(40))
    path(page, [(300, 100), (340, 100)], pen)
    assert bool(areas(read(page))) is closed


def test_shifted_ends_do_not_face_each_other() -> None:
    page = titled([(300, 100), (100, 100), (100, 500), (500, 500), (500, 104), (315, 104)])
    assert areas(read(page)) == []


def test_corner_hidden_by_a_column_is_restored() -> None:
    page = titled([(493, 100), (100, 100), (100, 500), (500, 500), (500, 107)])
    assert areas(read(page)) == pytest.approx([160_000], rel=1e-3)
    far = titled([(480, 100), (100, 100), (100, 500), (500, 500), (500, 120)])
    assert areas(read(far)) == []


def test_missing_side_is_not_invented() -> None:
    # Граница с соседним корпусом не проведена вовсе: плиты нет, сколько бы подписей ни стояло.
    page = titled([(500, 100), (100, 100), (100, 500), (500, 500)])
    put(page, 200, 200, "t=300")
    assert areas(read(page)) == []


def test_heavy_dashes_are_hidden_beams_and_not_the_edge() -> None:
    sides = [LineString([(400, 0), (0, 0), (0, 400), (400, 400)])]
    dashes = [LineString([(400, y), (400, y + 10)]) for y in range(0, 400, 16)]
    solid = [LineString([(400, 0), (400, 180)]), LineString([(400, 200), (400, 400)])]
    tags = Labels(plates=[Tag(300, "", (Point(200, 200),))])
    around = box(-10, -10, 600, 500)
    for edge, count in ((dashes, 0), (solid, 1)):
        pens = [(g, BOLD) for g in [*sides, *edge]]
        assert len(bridged_plates(pens, [], tags, [], around, K).slabs) == count


def test_parapet_strip_along_the_edge_belongs_to_the_plate() -> None:
    page = titled([(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)])
    path(page, [(100, 495), (500, 495)], BOLD)
    assert areas(read(page)) == pytest.approx([160_000], rel=1e-3)


def test_wide_neighbour_without_a_label_is_not_a_parapet() -> None:
    page = titled([(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)])
    path(page, [(500, 100), (520, 100), (520, 500), (500, 500)], BOLD)
    assert areas(read(page)) == pytest.approx([160_000], rel=1e-3)


def test_side_drawn_by_own_wall_faces_is_an_edge() -> None:
    page = titled([(500, 100), (100, 100), (100, 500), (500, 500)])
    path(page, [(500, 100), (500, 500)], WALL)
    assert areas(read(page)) == pytest.approx([160_000], rel=1e-3)


def test_plate_mostly_outside_the_bold_outline_is_only_shown() -> None:
    page = titled([(100, 100), (100, 500)])
    path(page, [(100, 100), (500, 100), (500, 500), (100, 500)], WALL)
    path(page, [(600, 100), (700, 100), (700, 200), (600, 200), (600, 100)], BOLD)
    name(page, 640, 150, "t=200")
    found = read(page)
    assert areas(found) == pytest.approx([10_000], rel=1e-2)
    assert found is not None and any(Polygon(g.exterior).area > 100_000 for g in found.unsure)


def test_two_different_labels_in_one_outline_are_only_shown() -> None:
    page = titled(broken(20))
    put(page, 200, 200, "t=500")
    found = read(page)
    assert areas(found) == []
    assert found is not None and found.unsure


def test_area_of_the_neighbour_volume_is_not_a_plate() -> None:
    page = titled(broken(20))
    put(page, 200, 200, "Конструкции корпуса 5")
    assert areas(read(page)) == []


def test_label_without_a_plate_mark_names_the_plate_of_another_volume() -> None:
    # Плиты пристроек на листе паркинга обведены тем же пером и подписаны, но без марки «Пм».
    page = titled([(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)])
    path(page, [(620, 100), (600, 100), (600, 300), (800, 300), (800, 100), (640, 100)], BOLD)
    put(page, 700, 200, "t=600")
    found = read(page)
    assert areas(found) == pytest.approx([160_000], rel=1e-3)
    assert found is not None
    assert [Polygon(g.exterior).area for g in found.unsure] == pytest.approx([40_000], rel=0.03)
    name(page, 700, 200, "t=600")
    assert areas(read(page)) == pytest.approx([40_000, 160_000], rel=1e-3)


@pytest.mark.parametrize(("side", "count"), [(10, 0), (80, 1)])
def test_neighbour_pointing_at_a_pylon_owns_the_area_around_it(side: float, count: int) -> None:
    ring = Polygon(box(0, 0, 400, 400).exterior, [box(50, 50, 50 + side, 50 + side).exterior])
    pens = [(LineString(r.coords), BOLD) for r in (ring.exterior, *ring.interiors)]
    tags = Labels([Tag(300, "", (Point(200, 200),))], [Point(55, 55)])
    found = bridged_plates(pens, [], tags, [], box(-10, -10, 600, 500), K)
    # Пилон меньше 5 м² — часть области; в большом дворе стоит другое здание.
    assert len(found.slabs) == count


def test_label_without_a_plate_is_shown_next_to_a_built_one() -> None:
    page = titled([(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)])
    put(page, 700, 300, "t=200")
    found = read(page)
    assert found is not None and len(found.slabs) == 1
    assert [g.contains(Point(705, 297)) for g in found.unsure] == [True]


def _pair(points: Points) -> tuple[pymupdf.Page, Twin]:
    """Слева план плиты без верхней стороны, справа план вертикалей с обводкой `points`."""
    page = pymupdf.open().new_page(width=2000, height=900)
    path(page, [(100, 100), (100, 500), (500, 500), (500, 100)], BOLD)
    name(page, 300, 300)
    path(page, [(x + 1000, y) for x, y in points], BOLD)
    return page, Twin((1000.0, 0.0, 2000.0, 900.0), -1000.0, 0.0)


def test_twin_plan_shows_the_side_hidden_on_this_view() -> None:
    page, twin = _pair([(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)])
    assert areas(read(page, win=WIN)) == []
    assert areas(read(page, twin, WIN)) == pytest.approx([160_000], rel=1e-3)


def test_twin_plan_of_another_outline_proves_nothing() -> None:
    # Общая только одна сторона из трёх: это план другого этажа или другой плиты.
    page, twin = _pair([(100, 100), (560, 100), (560, 560), (160, 560), (160, 500), (100, 500)])
    assert areas(read(page, twin, WIN)) == []


def test_twin_plan_cannot_draw_most_of_the_plate() -> None:
    page = pymupdf.open().new_page(width=2000, height=900)
    path(page, [(100, 100), (100, 500)], BOLD)
    name(page, 300, 300)
    path(page, [(1100, 100), (1500, 100), (1500, 500), (1100, 500), (1100, 100)], BOLD)
    twin = Twin((1000.0, 0.0, 2000.0, 900.0), -1000.0, 0.0)
    assert areas(read(page, twin, WIN)) == []


def test_bigger_outline_replaces_its_own_piece_and_keeps_strangers() -> None:
    pens = [
        (LineString([(0, 0), (400, 0)]), BOLD),
        (LineString([(400, 0), (400, 400)]), BOLD),
        (LineString([(400, 400), (0, 400)]), BOLD),
        (LineString([(0, 400), (0, 0)]), BOLD),
    ]
    tags = Labels(plates=[Tag(300, "", (Point(200, 200),))])
    piece, crossing = box(0, 0, 100, 400), box(300, 0, 500, 400)
    whole = bridged_plates(pens, [], tags, [piece], box(-10, -10, 600, 500), K)
    assert [g.area for g in whole.slabs] == pytest.approx([160_000], rel=1e-3)
    clash = bridged_plates(pens, [], tags, [crossing], box(-10, -10, 600, 500), K)
    assert [g.area for g in clash.slabs] == [crossing.area]
    assert len(clash.unsure) == 1


def test_bridges_need_the_line_to_leave_the_end_forward() -> None:
    # Два параллельных отрезка рядом: концы смотрят в одну сторону, а не друг на друга.
    lines = [LineString([(0, 0), (100, 0)]), LineString([(0, 5), (100, 5)])]
    assert bridges(lines, [], 10.0) == []


def test_open_edge_inside_the_plate_leaves_it_and_goes_to_review() -> None:
    page = titled([(100, 100), (500, 100), (500, 500), (100, 500), (100, 100)])
    # Лестница обведена с трёх сторон: четвёртой на листе нет.
    path(page, [(260, 350), (200, 350), (200, 400), (260, 400)], BOLD)
    found = read(page)
    assert areas(found) == pytest.approx([160_000 - 60 * 50], rel=1e-3)
    assert found is not None
    assert [g.area for g in found.unsure] == pytest.approx([60 * 50], rel=1e-3)
