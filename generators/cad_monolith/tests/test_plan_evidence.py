from shapely.geometry import box

from cad_monolith.params import load_params
from cad_monolith.plan_evidence import (
    Line,
    floors,
    section_pairs,
    shape_evidence,
    slab_tags,
    table_levels,
)


def test_tags_ignore_legend_and_local_depth_and_refuse_competing_marks() -> None:
    plan = (0, 0, 500, 300)
    lines = [
        Line("тщ. плиты 180 мм", (10, 20, 90, 30)),
        Line("−1,250", (25, 8, 70, 18)),
        Line("h=600мм", (20, 60, 90, 70)),
        Line("толщина плиты 800 мм", (390, 40, 470, 50)),
        Line("тщ. плиты 300 мм", (490, 60, 560, 70)),
    ]
    excluded = [(380, 0, 500, 100)]
    tag, = slab_tags(lines, plan, excluded)
    assert tag.thickness_mm == 180 and tag.top and tag.top.z_mm == -1250
    lines.append(Line("+3.100", (38, 9, 82, 19)))
    assert slab_tags(lines, plan, excluded)[0].top is None


def test_repeated_floors_require_complete_table() -> None:
    assert floors("Тех.этаж на отм. +4.550 - Корпус 3") == []
    assert floors("План +5-го и +6-го этажей") == [5, 6]
    expected = floors("План с +2-го по +3-й этаж")
    assert expected == [2, 3]
    lines = [
        Line("Отм. верха плиты", (170, 10, 250, 20)),
        Line("Этаж 02", (40, 30, 80, 40)),
        Line("+4.500", (185, 30, 220, 40)),
        Line("Этаж 03", (40, 46, 80, 56)),
        Line("+8.200", (185, 46, 220, 56)),
    ]
    assert table_levels(lines, expected)[3].z_mm == 8200
    assert not table_levels(lines[:-1], expected)
    assert not table_levels([*lines, lines[-1]], expected)
    assert not table_levels(lines, [2, 3, 4])


def test_section_pairs_need_distinct_locations_and_control() -> None:
    pair = [Line("+7.200", (0, 0, 40, 10)), Line("+7.010", (0, 30, 40, 40))]
    assert not section_pairs(pair * 2, 190, {7200})
    pair.extend([Line("+7.200", (90, 0, 130, 10)), Line("+7.010", (90, 30, 130, 40))])
    assert not section_pairs(pair, 190, {7010})
    assert not section_pairs(pair, 200, {7200})
    assert len(section_pairs(pair, 190, {7200})) == 2


def test_perimeter_is_not_a_core_and_rectangles_use_profile() -> None:
    p = load_params(None)
    frame = box(0, 0, 200, 200).difference(box(4, 4, 196, 196))
    gaps = [box(4, 10, 30, 50), box(4, 90, 30, 140)]
    assert shape_evidence(frame, gaps, 50, p, (0, 0, 201, 202)).kind == "perimeter_review"
    assert shape_evidence(frame, gaps, 50, p, (0, 0, 600, 800)).kind == "core_candidate"
    for length, expected in [(10, "column"), (55, "pillar"), (110, "wall")]:
        assert shape_evidence(box(0, 0, 10, length), [], 50, p).kind == expected
