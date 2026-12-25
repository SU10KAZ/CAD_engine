"""Залитые зоны плиты и сечение, наложенное поверх плана."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from shapely import union_all
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith.geometry_source import Paint
from cad_monolith.label_anchors import Tag
from cad_monolith.paint_zones import Pen, sections, zones

K = 70.55
BOLD, HIDDEN = 1.08, 0.48


def paint(shape: Polygon, gray: int = 200) -> Paint:
    return Paint(gray, shape, shape, False)


def outline(shape: Polygon, pen: float = BOLD, sides: Sequence[int] = (0, 1, 2, 3)) -> list[Pen]:
    points = list(shape.exterior.coords)
    return [(LineString([points[i], points[i + 1]]), pen) for i in sides]


def tag(x: float, y: float, mm: int = 200, level: str = "-2.000") -> Tag:
    return Tag(mm, level, (Point(x, y),))


ZONE = box(100, 100, 300, 300)


def test_labelled_zone_with_half_of_a_bold_edge_is_a_plate() -> None:
    sure, unsure = zones([paint(ZONE)], [], outline(ZONE, sides=(0, 1)), [tag(200, 200)], K)
    assert [g.area for g in sure] == [ZONE.area]
    assert not unsure


def test_zone_without_a_bold_edge_is_background() -> None:
    assert zones([paint(ZONE)], [], outline(ZONE, sides=(0,)), [tag(200, 200)], K) == ([], [])


@pytest.mark.parametrize(
    ("tags", "sure_count", "unsure_count"),
    [
        ([tag(200, 200)], 2, 0),
        ([], 0, 2),
        ([tag(200, 200), tag(210, 210, 300)], 1, 1),
    ],
)
def test_tone_names_the_zone_only_when_it_means_one_thing(
    tags: list[Tag], sure_count: int, unsure_count: int
) -> None:
    other = box(500, 100, 700, 300)
    pens = outline(ZONE) + outline(other)
    sure, unsure = zones([paint(ZONE), paint(other)], [], pens, tags, K)
    assert (len(sure), len(unsure)) == (sure_count, unsure_count)


def test_unlabelled_zone_of_a_known_tone_needs_a_drawn_edge() -> None:
    other = box(500, 100, 700, 300)
    pens = outline(ZONE) + outline(other, sides=(0, 1, 2))
    sure, unsure = zones([paint(ZONE), paint(other)], [], pens, [tag(200, 200)], K)
    assert [g.bounds[0] for g in sure] == [100]
    assert not unsure


def test_pieces_of_one_tone_join_only_without_a_bold_line_between() -> None:
    left, right = box(100, 100, 200, 300), box(200, 100, 300, 300)
    whole = outline(ZONE)
    sure, _ = zones([paint(left), paint(right)], [], whole, [tag(150, 200)], K)
    assert [round(g.area) for g in sure] == [40_000]
    split = [*whole, (LineString([(200, 100), (200, 300)]), BOLD)]
    sure, _ = zones([paint(left), paint(right)], [], split, [tag(150, 200)], K)
    assert [round(g.area) for g in sure] == [20_000, 20_000]


def test_section_is_a_strip_as_wide_as_the_plate() -> None:
    thick = 200 / K
    strip = box(100, 100, 160, 100 + thick)
    bold = union_all([g for g, _ in outline(strip)])
    assert sections([paint(strip, 128)], bold, [tag(0, 0)], K) == [strip]
    assert sections([paint(strip, 128)], bold, [tag(0, 0, 300)], K) == []


def test_step_of_the_section_joins_it_and_a_plain_zone_does_not() -> None:
    thick = 200 / K
    strip = box(100, 100, 160, 100 + thick)
    step = box(160, 100, 165, 105)
    shapes = [strip, step, ZONE]
    bold = union_all([g for shape in shapes for g, _ in outline(shape)])
    found = sections([paint(g, 128) for g in shapes], bold, [tag(0, 0)], K)
    assert found == [strip, step]


def test_section_without_a_bold_outline_is_a_wall_fill() -> None:
    strip = box(100, 100, 160, 100 + 200 / K)
    bold = union_all([g for g, _ in outline(strip, sides=(0,))])
    assert sections([paint(strip, 128)], bold, [tag(0, 0)], K) == []


def test_zone_labelled_without_a_plate_mark_is_only_shown() -> None:
    label = Tag(200, "-2.000", (Point(200, 200),), own=False)
    sure, unsure = zones([paint(ZONE)], [], outline(ZONE), [label], K)
    assert (len(sure), len(unsure)) == (0, 1)
