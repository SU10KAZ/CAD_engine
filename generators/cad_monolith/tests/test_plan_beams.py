"""Балки плана: только по подписи, с высотой из неё и объёмом ниже плиты."""

from __future__ import annotations

from itertools import pairwise

import pytest
from shapely import union_all
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith.beam_strips import Lines, strip_beside
from cad_monolith.plan_beams import Beam, beam_notes, elements, find
from cad_monolith.plate_zones import Plate, Zone
from cad_monolith.sheet_marks import Row, Seg

K = 35.28
FIELD = box(-20, -20, 620, 420)
B300 = 300 / K
type XY = tuple[float, float]


def _line(a: XY, b: XY, pen: float = 3.5) -> Seg:
    return Seg(LineString([a, b]), pen, True, 0.0)


def _dashes(a: XY, b: XY, shift: float = 0.0) -> list[Seg]:
    line, at, result = LineString([a, b]), shift, []
    while at < line.length:
        ends = [line.interpolate(at), line.interpolate(min(at + 10, line.length))]
        result.append(Seg(LineString(ends), 2.0, True, 0.0))
        at += 17
    return [s for s in result if s.line.length > 0]


def _label(size: str, x: float, y: float, tip: XY) -> tuple[list[Row], list[Seg]]:
    rows = [
        Row("Балка", box(x + 10, y - 12, x + 40, y - 2), (1.0, 0.0)),
        Row(size, box(x, y + 2, x + 50, y + 12), (1.0, 0.0)),
    ]
    return rows, [_line((x - 2, y), (x + 52, y), 1.0), _line((x - 2, y), tip, 1.0)]


def _run(
    size: str, segs: list[Seg], walls: BaseGeometry, tip: XY = (150, 100 + B300 / 2)
) -> tuple[list[Beam], list[str]]:
    rows, lead = _label(size, 200, 200, tip)
    beams, missed = find(rows, [*segs, *lead], walls, FIELD, K)
    return beams, [why for _, why in missed]


def _faces(x0: float, x1: float, width: float = B300) -> list[Seg]:
    return [_line((x0, 100), (x1, 100)), *_dashes((x0, 100 + width), (x1, 100 + width), 4)]


COLUMNS = union_all([box(x, 95, x + 12, 95 + B300 + 10) for x in (88, 300)])


@pytest.mark.parametrize(
    ("text", "widths", "height"),
    [
        ("200х600(h)", (200, 200), 600),
        ("200...400х600(h)", (200, 400), 600),
        ("250×1150 (h) Балка", (250, 250), 1150),
        ("700х500(h), 800х500(h)", (700, 800), 500),
        # Составное и переменное сечение: высота одной цифрой не описывается.
        ("300х1260(h)-600х300(h)", (300, 600), None),
        ("200-400х1260-800(h)", (200, 400), None),
        ("700х500(h), 800х600(h)", (700, 800), None),
    ],
)
def test_section_comes_only_from_the_label(
    text: str, widths: tuple[int, int], height: int | None
) -> None:
    (note,) = beam_notes(_label(text, 0, 0, (0, 0))[0])
    assert (note.widths, note.height) == (widths, height)


@pytest.mark.parametrize(
    "text", ["Термовкладыш 200hх400...600", "1250х800х1000(h)", "420х594мм (h)", "200х600", "t=200"]
)
def test_other_sizes_are_not_beams(text: str) -> None:
    assert beam_notes(_label(text, 0, 0, (0, 0))[0]) == []


def test_parapet_with_a_size_is_not_a_beam() -> None:
    rows = [
        Row("Парапет", box(0, 0, 30, 10), (1, 0)),
        Row("200х600(h)", box(0, 12, 50, 22), (1, 0)),
    ]
    assert beam_notes(rows) == []


def test_labelled_beam_between_columns_and_its_volume_below_the_slab() -> None:
    beams, missed = _run("300х600(h)", _faces(100, 300), COLUMNS)
    (beam,) = beams
    assert missed == [] and beam.ends == ("support", "support")
    assert beam.shape.area == pytest.approx(200 * B300, rel=0.02)
    ((_, details),) = elements(beams, Plate(FIELD, 200, 3.0), K)
    # Плита 200 мм уже посчитана: ниже неё остаётся 400 мм.
    assert details["volume_below_slab_m3"] == pytest.approx(200 * K / 1000 * 0.3 * 0.4, rel=0.03)
    assert details["section_source"] == "own_label"


def test_faces_dashed_out_of_phase_are_found() -> None:
    segs = [*_dashes((100, 100), (300, 100)), *_dashes((100, 100 + B300), (300, 100 + B300), 8.5)]
    beams, _ = _run("300х600(h)", segs, COLUMNS)
    assert [b.height_mm for b in beams] == [600]


def test_dashed_strip_without_a_label_is_not_a_beam() -> None:
    beams, missed = find([], _faces(100, 300), COLUMNS, FIELD, K)
    assert (beams, missed) == ([], [])


def test_label_of_another_width_finds_nothing() -> None:
    beams, missed = _run("500х600(h)", _faces(100, 300), COLUMNS)
    assert (beams, missed) == ([], ["no_faces"])


def test_label_far_from_plan_is_listed() -> None:
    # Подпись у разреза того же листа: балки нет, но в перечне отказов она остаётся.
    rows, lead = _label("300х600(h)", 900, 200, (850, 200))
    beams, missed = find(rows, [*_faces(100, 300), *lead], COLUMNS, FIELD, K)
    assert beams == [] and [why for _, why in missed] == ["outside_plan"]


def test_doorway_in_a_wall_is_not_a_beam() -> None:
    # Грани проёма — тонкие линии: перемычка над проёмом под подпись балки не подходит.
    walls = union_all([box(0, 100, 100, 100 + B300), box(150, 100, 300, 100 + B300)])
    segs = [_line((100, y), (150, y), 1.0) for y in (100, 100 + B300)]
    beams, missed = _run("300х600(h)", segs, walls, (125, 100 + B300 / 2))
    assert (beams, missed) == ([], ["no_faces"])


def test_next_span_has_no_height_of_its_own() -> None:
    walls = union_all([COLUMNS, box(500, 95, 512, 95 + B300 + 10)])
    beams, _ = _run("300х600(h)", [*_faces(100, 300), *_faces(312, 500)], walls)
    assert [(b.height_mm, b.hint_mm, b.reason) for b in beams] == [
        (600, None, None),
        (None, 600, "no_own_label"),
    ]
    first, second = (d for _, d in elements(beams, Plate(FIELD, 200, 3.0), K))
    assert second["volume_below_slab_m3"] is None and second["section_source"] is None
    assert second["volume_candidate_m3"] == pytest.approx(
        first["volume_below_slab_m3"] * 188 / 200, rel=0.03
    )


def test_open_end_and_unknown_slab_give_no_volume() -> None:
    free, _ = _run("300х600(h)", _faces(100, 260), COLUMNS)
    (open_end,) = (d for _, d in elements(free, Plate(FIELD, 200, 3.0), K))
    assert (open_end["volume_below_slab_m3"], open_end["reason"]) == (None, "open_end")
    beams, _ = _run("300х600(h)", _faces(100, 300), COLUMNS)
    for plate, why in (
        (Plate(FIELD), "slab_thickness_unknown"),
        (Plate(Polygon()), "no_slab"),
        (Plate(box(0, 200, 10, 210), 200, 3.0), "outside_slab"),
    ):
        ((_, details),) = elements(beams, plate, K)
        assert (details["volume_below_slab_m3"], details["reason"]) == (None, why)


def test_beam_under_two_slabs_counts_each_part() -> None:
    beams, _ = _run("300х600(h)", _faces(100, 300), COLUMNS)
    lower = Zone(box(200, 0, 620, 420), 300, 2.8, None, 1.0)
    ((_, details),) = elements(beams, Plate(FIELD, 200, 3.0, (lower,)), K)
    # Верх балки — по высокой плите: 400 мм под одной, 600 − 200 − 300 = 100 мм под другой.
    expected = 100 * K / 1000 * 0.3 * (0.4 + 0.1)
    assert details["volume_below_slab_m3"] == pytest.approx(expected, rel=0.03)
    # Опора точно по границе плит делит балку, но верх обеих частей остаётся общим.
    middle = box(195, 95, 205, 95 + B300 + 10)
    parts = [d for _, d in elements(beams, Plate(FIELD, 200, 3.0, (lower,)), K, middle)]
    assert len(parts) == 2
    assert sum(d["volume_below_slab_m3"] for d in parts) == pytest.approx(expected * 0.95, rel=0.03)


def test_narrow_step_does_not_raise_the_other_spans() -> None:
    beams, _ = _run("300х600(h)", _faces(100, 300), COLUMNS)
    # Полоса основной плиты поперёк балки у опоры: 4 % длины, верх на 1,5 м выше.
    low = Zone(box(-20, -20, 292, 420), 200, 1.5, None, 1.0)
    middle = box(270, 95, 292, 95 + B300 + 10)
    parts = [d for _, d in elements(beams, Plate(FIELD, 200, 3.0, (low,)), K, middle)]
    assert parts[0]["volume_below_slab_m3"] == pytest.approx(170 * K / 1000 * 0.3 * 0.4, rel=0.03)


def test_beam_above_its_slab_has_no_zero_volume() -> None:
    beams, _ = _run("300х600(h)", _faces(100, 300), COLUMNS)
    ((_, details),) = elements(beams, Plate(FIELD, 700, 3.0), K)
    assert (details["volume_below_slab_m3"], details["reason"]) == (None, "not_below_slab")


def test_crossing_beams_are_not_counted_twice() -> None:
    walls = union_all([COLUMNS, box(195, 0, 215, 12), box(195, 300, 215, 312)])
    cross = [_line((200, 12), (200, 300)), *_dashes((200 + B300, 12), (200 + B300, 300))]
    rows, lead = _label("300х600(h)", 350, 200, (130, 100 + B300 / 2))
    more, second = _label("300х500(h)", 350, 300, (200 + B300 / 2, 250))
    beams, _ = find([*rows, *more], [*_faces(100, 300), *cross, *lead, *second], walls, FIELD, K)
    assert len(beams) == 2
    shapes = [g for g, _ in elements(beams, Plate(FIELD, 200, 3.0), K)]
    assert len(shapes) == 3
    assert sum(g.area for g in shapes) == pytest.approx(union_all(shapes).area)


def test_two_heights_for_one_beam_leave_it_without_a_height() -> None:
    rows, lead = _label("300х600(h)", 200, 200, (130, 100 + B300 / 2))
    more, second = _label("300х700(h)", 350, 300, (220, 100 + B300 / 2))
    beams, _ = find([*rows, *more], [*_faces(100, 300), *lead, *second], COLUMNS, FIELD, K)
    assert [(b.height_mm, b.reason) for b in beams] == [(None, "labels_conflict")]


def test_width_changes_along_a_tapered_beam() -> None:
    low, high = 200 / K, 400 / K
    edge = [_line((100, 100), (300, 100 - (high - low)))]
    inner = _dashes((100, 100 + low), (300, 100 + low))
    beams, _ = _run("200...400х600(h)", [*edge, *inner], COLUMNS, (200, 101))
    (beam,) = beams
    assert beam.shape.area == pytest.approx(200 * (low + high) / 2, rel=0.04)
    assert beam.width_mm == pytest.approx(300, abs=20)


def test_curved_beam_follows_the_arc() -> None:
    from math import cos, pi, sin

    def arc(r: float) -> list[Seg]:
        pts = [(100 + r * cos(a), 100 + r * sin(a)) for a in (i * pi / 60 for i in range(31))]
        return [_line(*q) for q in pairwise(pts)]

    walls = union_all([box(170, 85, 200, 99.9), box(85, 170, 99.9, 200)])
    middle = 85 - B300 / 2
    tip = (100 + middle * cos(pi / 4), 100 + middle * sin(pi / 4))
    beams, _ = _run("300х600(h)", [*arc(85), *arc(85 - B300)], walls, tip)
    (beam,) = beams
    assert beam.shape.area == pytest.approx(middle * pi / 2 * B300, rel=0.05)


def test_drawn_end_is_proved_by_strokes_across_the_beam() -> None:
    faces = _faces(100, 260)
    # Торец из двух отрезков: 40 % и 45 % ширины на одной прямой.
    ends = [_line((260, 100), (260, 100 + 0.4 * B300)), _line((260, 100 + 0.55 * B300), (260, 109))]
    beams, _ = _run("300х600(h)", [*faces, *ends], COLUMNS)
    (beam,) = beams
    assert beam.ends in (("support", "drawn"), ("drawn", "support"))
    assert beam.shape.area == pytest.approx(160 * B300, rel=0.03)
    half, _ = _run("300х600(h)", [*faces, ends[0]], COLUMNS)
    assert "open" in half[0].ends


def test_dimension_line_is_not_a_face() -> None:
    # Тонкая линия на расстоянии ширины от грани чужой полосы; своя грань — пунктир.
    thin = _line((100, 100 + 2 * B300), (300, 100 + 2 * B300), 1.0)
    beams, _ = _run("300х600(h)", [*_faces(100, 300), thin], COLUMNS, (150, 100 + B300 + 0.6))
    (beam,) = beams
    assert beam.shape.bounds[1] == pytest.approx(100, abs=0.5)
    assert beam.shape.bounds[3] == pytest.approx(100 + B300, abs=0.5)


def test_strip_beside_the_mark_has_the_width_of_the_schedule() -> None:
    lines = Lines.joined(_faces(100, 300))
    mark = box(190, 88, 202, 96)
    strip = strip_beside(lines, mark, (1.0, 0.0), B300, Polygon())
    assert strip and strip.shape.area == pytest.approx(200 * B300, rel=0.05)
    assert strip_beside(lines, mark, (1.0, 0.0), 2 * B300, Polygon()) is None
    assert strip_beside(lines, box(190, 40, 202, 48), (1.0, 0.0), B300, Polygon()) is None


def test_thin_line_beside_the_mark_is_not_a_face() -> None:
    # Выше грани на ширину балки — выноска: по ней полоса сместилась бы на соседнее место.
    lines = Lines.joined([*_faces(100, 300), _line((100, 100 - B300), (300, 100 - B300), 1.0)])
    strip = strip_beside(lines, box(190, 88, 202, 96), (1.0, 0.0), B300, Polygon())
    assert strip and strip.shape.bounds[1] == pytest.approx(100, abs=0.5)
    # Колонна в пролёте режет полосу: марка держит только свой пролёт.
    column = box(240, 95, 252, 95 + B300 + 10)
    cut = strip_beside(lines, box(190, 88, 202, 96), (1.0, 0.0), B300, column)
    assert cut and cut.shape.bounds[2] == pytest.approx(240, abs=0.5)
