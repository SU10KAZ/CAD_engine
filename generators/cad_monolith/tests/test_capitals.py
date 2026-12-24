"""Капители плиты: синтетические рамки, подписи и размеры; данных реального объекта нет."""

from itertools import pairwise

import numpy as np
import pymupdf
import pytest
from shapely.errors import GEOSException
from shapely.geometry import box

from cad_monolith import capitals, page_cache, plan_masks
from cad_monolith.capitals import (
    Capital,
    Frame,
    Label,
    Span,
    Track,
    assemble,
    bridge,
    confirm_side,
    dimension_spans,
    double_frame,
    extra_volume_m3,
    frame_around,
    heights,
    leader_points,
    raster_tracks,
    slab_thickness,
    vector_tracks,
)
from cad_monolith.params import load_params
from cad_monolith.plan_masks import MaskProfile, extract
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo

from .synth import text

K = 100.  # мм на pt: рамка 20 × 24 pt — капитель 2000 × 2400 мм
SLAB = box(0, 0, 400, 400)


def word(value: str, x: float, y: float, line: int = 0, index: int = 0) -> page_cache.Word:
    return (x, y, x + 4 * len(value), y + 8, value, 0, line, index)


def dashes(
    lo: float, hi: float, dash: float = 5.67, gap: float = 2.83,
) -> list[tuple[float, float]]:
    """Штрихи отрезка с постоянной паузой; последний обрезан концом линии."""
    parts, at = [], lo
    while at < hi:
        parts.append((at, min(at + dash, hi)))
        at += dash + gap
    return parts


def frame_tracks(x0: float, y0: float, x1: float, y1: float) -> tuple[list[Track], list[Track]]:
    return ([Track(y0, x0, x1), Track(y1, x0, x1)], [Track(x0, y0, y1), Track(x1, y0, y1)])


def frame_spans(x0: float, y0: float, x1: float, y1: float) -> list[Span]:
    """Размеры обеих сторон: горизонтальная цепочка из двух пролётов и один вертикальный."""
    mid = (x0 + x1) / 2
    return [
        Span(False, y1 + 20, x0, mid, round((mid - x0) * K)),
        Span(False, y1 + 20, mid, x1, round((x1 - mid) * K)),
        Span(True, x0 - 20, y0, y1, round((y1 - y0) * K)),
    ]


def one(found: list[Capital]) -> Capital:
    (item,) = found
    return item


def test_height_label_needs_whole_line_and_keeps_missing_units() -> None:
    words = [
        word("h=450мм", 0, 0, 0), word("h=450mm", 0, 20, 1), word("h=500", 0, 40, 2),
        word("h=500", 0, 60, 3, 0), word("мм", 30, 60, 3, 1),
        word("балка", 0, 80, 4, 0), word("h=400мм", 30, 80, 4, 1),
        word("t=450мм", 0, 100, 5), word("h=0мм", 0, 120, 6),
    ]
    found = heights(words)
    assert [(item.mm, item.units) for item in found] == [
        (450, True), (450, True), (500, False), (500, True),
    ]
    assert found[3].bounds == (0, 60, 38, 68)


def test_raster_frame_closes_only_with_four_sides() -> None:
    rate = 4.
    dark = np.zeros((400, 400), dtype=bool)
    for a, b in dashes(100, 300, 5.67 * rate, 2.83 * rate):
        lo, hi = round(a), round(b)
        dark[100, lo:hi] = dark[300, lo:hi] = True
        dark[lo:hi, 100] = dark[lo:hi, 300] = True
    horizontal, vertical = raster_tracks(dark, rate, 10., 20.)
    assert [t.solid for t in horizontal + vertical] == [False] * 4
    found = frame_around(horizontal, vertical, 60., 70., K)
    assert found is not None and found.cut == ()
    assert found.bounds == pytest.approx((35.125, 45.125, 85.125, 95.125), abs=.01)
    assert frame_around(horizontal, vertical, 20., 70., K) is None
    assert frame_around(horizontal, vertical[:1], 60., 70., K) is None
    with pytest.raises(ValueError, match="invalid_raster"):
        raster_tracks(dark.astype(np.uint8), rate, 0., 0.)


def test_hatch_dots_and_thick_strokes_are_not_frame_lines() -> None:
    rate = 4.
    dark = np.zeros((200, 400), dtype=bool)
    # Штриховка: точки шириной 2 px через 12 px; толстая «штриховая» полоса 6 px.
    for start in range(20, 380, 14):
        dark[50, start:start + 2] = True
    for a, b in dashes(20, 380, 5.67 * rate, 2.83 * rate):
        dark[100:106, round(a):round(b)] = True
    dark[150, 20:380] = True
    horizontal, _ = raster_tracks(dark, rate, 0., 0.)
    assert [(t.solid, round(t.cross, 2)) for t in horizontal] == [(True, 37.62)]


def test_long_dashes_and_stretched_ends_are_one_line() -> None:
    # Второй тип линии: штрих 14,2 pt через 1,4 pt; у обычной линии край длиннее середины.
    starts = np.array([0., 9., 24.6, 40.2])
    ends = np.array([7.6, 23.2, 38.8, 47.])
    for a, b in ((starts, ends), (np.array([0., 9.8, 18.3]), np.array([7., 15.5, 25.]))):
        segments = [(float(x0), 5., float(x1), 5., .24) for x0, x1 in zip(a, b, strict=True)]
        horizontal, vertical = vector_tracks(segments)
        assert vertical == [] and len(horizontal) == 1
        assert (horizontal[0].start, horizontal[0].end) == (float(a[0]), float(b[-1]))
    # Два обрывка короче паузы и неравные паузы линией не становятся.
    assert vector_tracks([(0., 5., 2., 5., .24), (5., 5., 7., 5., .24)]) == ([], [])
    uneven = [(0., 5., 5.6, 5., .24), (8.4, 5., 14., 5., .24), (18., 5., 23.6, 5., .24)]
    assert [(t.start, t.end) for t in vector_tracks(uneven)[0]] == [(0., 14.)]
    # Тонкая длинная линия — ось или размер; толстая — грань стены.
    lines = [(0., 9., 60., 9., .24), (0., 12., 60., 12., .6)]
    assert vector_tracks(lines)[0] == [Track(12., 0., 60., True)]


def test_accepted_capital_and_its_volume() -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    label = Label(450, True, (104, 104, 116, 108))
    column = box(108, 110, 112, 114)
    item = one(assemble([label], {}, horizontal, vertical, frame_spans(100, 100, 120, 124),
                        K, SLAB, column, 300))
    assert item.accepted and item.framed and item.cut == ()
    assert item.shape.equals(box(100, 100, 120, 124))
    assert item.sides_mm == (2000., 2400.) and item.dims_mm == (2000, 2400)
    assert item.area_m2 == pytest.approx(4.8) and item.vertical_m2 == pytest.approx(.16)
    assert item.extra_m3 == pytest.approx(.15 * (4.8 - .16))
    assert item.out()["status"] == "accepted" and item.out()["extra_m3"] == .696


def test_volume_is_undefined_without_slab_thickness_or_verticals() -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    label = Label(450, True, (104, 104, 116, 108))
    spans = frame_spans(100, 100, 120, 124)
    far = box(0, 0, 1, 1)
    unknown = one(assemble([label], {}, horizontal, vertical, spans, K, SLAB, far, None))
    # Толщина плиты не прочитана: капитель от подписи «h=…» не отличить.
    assert unknown.reasons == ("slab_thickness_unknown",) and unknown.framed
    assert unknown.extra_m3 is None and unknown.out()["extra_m3"] is None
    blind = one(assemble([label], {}, horizontal, vertical, spans, K, SLAB, None, 300))
    assert blind.accepted and blind.vertical_m2 is None and blind.extra_m3 is None
    # Капитель верхней плиты: вертикали этого этажа внутри нет, вычитать нечего.
    top = one(assemble([label], {}, horizontal, vertical, spans, K, SLAB, far, 300))
    assert top.accepted and top.extra_m3 == pytest.approx(.15 * 4.8)
    assert extra_volume_m3(450, None, 4.8, 0.) is None
    assert extra_volume_m3(450, 300, 4.8, None) is None
    assert extra_volume_m3(300, 300, 4.8, 0.) is None
    assert slab_thickness(["тщ. плиты 300 мм", "h=450мм", "тщ. плиты 300 мм"]) == 300
    assert slab_thickness(["тщ. плиты 300 мм", "тщ. плиты 250 мм"]) is None
    assert slab_thickness(["h=450мм"]) is None


@pytest.mark.parametrize(("label", "slab_mm", "reason"), [
    (Label(500, False, (104, 104, 116, 108)), 300, "no_units"),
    (Label(450, True, (104, 104, 116, 108)), 450, "not_thicker"),
])
def test_label_without_units_or_not_thicker_stays_in_review(
    label: Label, slab_mm: int, reason: str,
) -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    item = one(assemble([label], {}, horizontal, vertical, frame_spans(100, 100, 120, 124),
                        K, SLAB, None, slab_mm))
    assert item.reasons == (reason,) and item.framed and item.extra_m3 is None


def test_sides_must_match_dimension_chains() -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    label = Label(450, True, (104, 104, 116, 108))
    bare = one(assemble([label], {}, horizontal, vertical, [], K, SLAB, None, 300))
    assert bare.reasons == ("no_dimension",) and bare.dims_mm == (None, None)
    # Размер соседней рамки: засечка только на одном крае стороны.
    foreign = [Span(False, 144, 100, 126, 2600), Span(True, 80, 100, 124, 2400)]
    other = one(assemble([label], {}, horizontal, vertical, foreign, K, SLAB, None, 300))
    assert other.reasons == ("dimension_mismatch",) and other.dims_mm == (None, 2400)
    # Размерная линия слишком далеко от рамки к ней не относится.
    far = [Span(False, 300, 100, 120, 2000), Span(True, 80, 100, 124, 2400)]
    assert one(assemble([label], {}, horizontal, vertical, far, K, SLAB, None, 300)).reasons == (
        "no_dimension",)
    spans = frame_spans(100, 100, 120, 124)
    assert confirm_side(spans, False, 100, 120, (100, 124)) == 2000
    assert confirm_side(spans, False, 100.4, 119.6, (100, 124)) == 2000
    assert confirm_side(spans, False, 100.8, 120, (100, 124)) is False
    assert confirm_side(spans, False, 60, 80, (100, 124)) is None
    # Разрыв в цепочке: сумма не складывается через пролёт без числа.
    broken = [Span(False, 144, 100, 108, 800), Span(False, 144, 112, 120, 800)]
    assert confirm_side(broken, False, 100, 120, (100, 124)) is False


def test_dimension_number_must_equal_span_length() -> None:
    ticks = [(100., 144.), (110., 144.), (120., 144.), (80., 100.), (80., 124.)]
    runs = [(False, 144., 95., 125.), (True, 80., 95., 130.)]
    numbers = [
        (100., 136., 110., 142., 1000), (110., 136., 120., 142., 1000),
        (72., 106., 78., 118., 2400),  # вертикальный размер: рамка числа выше, чем шире
        (103., 146., 113., 152., 3000),
    ]
    spans = dimension_spans(ticks, runs, numbers, K)
    assert sorted((s.vertical, s.start, s.end, s.value) for s in spans) == [
        (False, 100., 110., 1000), (False, 110., 120., 1000), (True, 100., 124., 2400),
    ]
    # Число не по масштабу и линия без засечек размером не считаются.
    assert dimension_spans(ticks[:2], runs, [(100., 136., 110., 142., 1030)], K) == []
    assert dimension_spans(ticks[:2], [], numbers, K) == []


def test_dimension_box_of_solid_lines_is_not_a_frame() -> None:
    # Размерная рамка: четыре сплошные линии вокруг подписи.
    horizontal = [Track(100, 90, 130, True), Track(124, 90, 130, True)]
    vertical = [Track(100, 90, 134, True), Track(120, 90, 134, True)]
    label = Label(450, True, (104, 104, 116, 108))
    item = one(assemble([label], {}, horizontal, vertical, frame_spans(100, 100, 120, 124),
                        K, SLAB, None, 300))
    assert item.reasons == ("frame_not_found",) and not item.framed
    assert item.shape.equals(box(*label.bounds)) and item.area_m2 is None


def test_opening_frame_is_outside_slab() -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    label = Label(450, True, (104, 104, 116, 108))
    slab = SLAB.difference(box(101, 101, 119, 123))
    item = one(assemble([label], {}, horizontal, vertical, frame_spans(100, 100, 120, 124),
                        K, slab, None, 300))
    assert item.reasons == ("outside_slab",)


def test_stair_zone_without_dimensions_stays_in_review() -> None:
    # Зона лестницы: штриховой контур, внутри сплошные линии ступеней, размеров сторон нет.
    horizontal, vertical = frame_tracks(100, 100, 130, 160)
    steps = [Track(float(y), 100, 130, True) for y in range(106, 160, 6)]
    label = Label(450, True, (104, 113, 116, 117))
    item = one(assemble([label], {}, horizontal + steps, vertical, [], K, SLAB, None, 300))
    assert not item.accepted and "no_dimension" in item.reasons
    # Между двумя ступенями рамки нет: сплошные стороны напротив друг друга — коридор.
    assert frame_around(steps, vertical, 110, 115, K) is None


def test_double_frame_of_foundation_pit_is_rejected() -> None:
    # Лист фундаментной плиты: внутренняя рамка дна и внешняя рамка откоса в 350 мм.
    inner = frame_tracks(100, 100, 130, 130)
    outer = frame_tracks(96.5, 96.5, 133.5, 133.5)
    horizontal, vertical = inner[0] + outer[0], inner[1] + outer[1]
    label = Label(750, True, (108, 108, 122, 112))
    item = one(assemble([label], {}, horizontal, vertical, frame_spans(100, 100, 130, 130),
                        K, SLAB, None, 300))
    assert item.reasons == ("double_frame",)
    found = frame_around(*inner, 115, 115, K)
    assert found is not None and not double_frame(found, *inner, K)
    # Малая рамка колонны внутри капители второй рамкой не считается.
    small = frame_tracks(110, 110, 120, 120)
    assert not double_frame(found, inner[0] + small[0], inner[1] + small[1], K)


def test_one_label_with_two_leaders_marks_two_parts_at_seam() -> None:
    horizontal, vertical = frame_tracks(100, 100, 130, 124)
    seam = Track(112, 0, 400, True)
    label = Label(450, True, (140, 80, 160, 88))
    circles = [(106., 102.), (120., 102.)]
    segments = [(106., 102., 140.5, 88., ), (120., 102., 140.5, 88.), (50., 50., 60., 60.)]
    anchors = leader_points([label], circles, segments)
    assert anchors == {0: [(106., 102.), (120., 102.)]}
    spans = [
        Span(False, 144, 100, 112, 1200), Span(False, 144, 112, 130, 1800),
        Span(True, 80, 100, 124, 2400),
    ]
    left, right = assemble([label], anchors, horizontal, [*vertical, seam], spans, K, SLAB,
                           None, 300)
    assert left.accepted and left.cut == ("right",) and left.shape.equals(box(100, 100, 112, 124))
    assert right.accepted and right.cut == ("left",) and right.dims_mm == (1800, 2400)
    # Без шва обе выноски указывают одну рамку: запись одна.
    whole = one(assemble([label], anchors, horizontal, vertical, spans, K, SLAB, None, 300))
    assert whole.accepted and whole.dims_mm == (3000, 2400)


def test_leader_on_frame_line_and_label_touching_frame() -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    spans = frame_spans(100, 100, 120, 124)
    # Кружок выноски стоит на верхней линии рамки.
    label = Label(450, True, (140, 80, 160, 88))
    on_line = one(assemble([label], {0: [(110., 99.8)]}, horizontal, vertical, spans, K, SLAB,
                           None, 300))
    assert on_line.accepted
    # Подпись без выноски лежит на нижней линии рамки.
    touching = Label(450, True, (104, 123, 116, 131))
    assert one(assemble([touching], {}, horizontal, vertical, spans, K, SLAB, None, 300)).accepted
    # Подпись в стороне от рамки её не получает.
    away = Label(450, True, (104, 140, 116, 148))
    assert one(assemble([away], {}, horizontal, vertical, spans, K, SLAB, None, 300)).reasons == (
        "frame_not_found",)


def test_neighbour_label_cannot_take_an_occupied_frame() -> None:
    horizontal, vertical = frame_tracks(100, 100, 120, 124)
    spans = frame_spans(100, 100, 120, 124)
    own = Label(450, True, (104, 104, 116, 108))
    stray = Label(450, True, (104, 125, 116, 133))
    first, second = assemble([stray, own], {}, horizontal, vertical, spans, K, SLAB, None, 300)
    assert first.reasons == ("frame_not_found",) and second.accepted
    # Две разные подписи внутри одной рамки — спор, а не выбор одной из них.
    other = Label(550, True, (104, 112, 116, 116))
    item = one(assemble([own, other], {}, horizontal, vertical, spans, K, SLAB, None, 300))
    assert item.reasons == ("label_conflict",) and item.extra_m3 is None


def test_nested_frames_are_not_counted_twice() -> None:
    # Подпись во внутренней рамке и подпись между рамками: площадь внутренней вошла бы дважды.
    inner, outer = frame_tracks(100, 100, 120, 124), frame_tracks(80, 90, 150, 150)
    horizontal, vertical = inner[0] + outer[0], inner[1] + outer[1]
    spans = frame_spans(100, 100, 120, 124) + frame_spans(80, 90, 150, 150)
    labels = [Label(450, True, (104, 104, 116, 108)), Label(450, True, (130, 130, 142, 134))]
    small, big = assemble(labels, {}, horizontal, vertical, spans, K, SLAB, None, 300)
    assert small.shape.equals(box(100, 100, 120, 124)) and big.shape.equals(box(80, 90, 150, 150))
    assert small.reasons == big.reasons == ("frame_overlap",)
    # Соседние рамки с общей стороной не пересекаются и остаются принятыми.
    left, right = frame_tracks(100, 100, 120, 124), frame_tracks(120, 100, 140, 124)
    spans = frame_spans(100, 100, 120, 124) + frame_spans(120, 100, 140, 124)
    labels = [Label(450, True, (104, 104, 116, 108)), Label(450, True, (124, 104, 136, 108))]
    found = assemble(labels, {}, left[0] + right[0], left[1] + right[1], spans, K, SLAB, None, 300)
    assert [item.accepted for item in found] == [True, True]


def test_wall_over_frame_hides_dashes_only_between_its_faces() -> None:
    left, right = Track(100, 100, 108), Track(100, 112, 130)
    faces = [Track(108.5, 60, 140, True), Track(111.5, 60, 140, True)]
    (joined,) = bridge([left, right], faces, K)
    assert (joined.start, joined.end, joined.solid) == (100, 130, False)
    # Пустой разрыв и разрыв шире стены рамку не замыкают.
    assert len(bridge([left, right], [], K)) == 2
    assert len(bridge([left, Track(100, 120, 130)], faces, K)) == 2


def test_corner_of_walls_may_close_two_adjacent_sides() -> None:
    horizontal = [Track(100, 0, 300, True), Track(124, 100, 120)]
    vertical = [Track(100, 0, 300, True), Track(120, 100, 124)]
    found = frame_around(horizontal, vertical, 110, 110, K)
    assert found is not None and set(found.cut) == {"left", "top"}
    three = [Track(100, 0, 300, True), Track(124, 0, 300, True)]
    assert frame_around(three, vertical, 110, 110, K) is None


def draw_dimension(page: pymupdf.Page, vertical: bool, track: float, marks: list[float]) -> None:
    def at(position: float) -> pymupdf.Point:
        return pymupdf.Point(track, position) if vertical else pymupdf.Point(position, track)

    page.draw_line(at(marks[0] - 4), at(marks[-1] + 4), width=.24)
    for mark in marks:
        point = at(mark)
        page.draw_line(point, (point.x + 2, point.y + 2), width=.24)
        page.draw_line(point, (point.x - 2, point.y - 2), width=.24)
    for a, b in pairwise(marks):
        value, middle = str(round((b - a) * K)), (a + b) / 2
        if vertical:
            page.insert_text((track - 2, middle + 5), value, fontsize=5, rotate=90)
        else:
            page.insert_text((middle - 5, track - 2), value, fontsize=5)


def capital_page(pdf: pymupdf.Document, *, units: str = "мм") -> pymupdf.Page:
    """Векторный лист: заливка плиты, рамка 2000 × 2400 мм, подпись, размеры двух сторон."""
    page = pdf.new_page(width=500, height=500)
    # Две заливки: одиночную движок векторным листом не считает.
    page.draw_rect(pymupdf.Rect(50, 50, 250, 450), color=None, fill=(.88, .88, .88))
    page.draw_rect(pymupdf.Rect(250, 50, 450, 450), color=None, fill=(.88, .88, .88))
    for a, b in dashes(200, 220):
        page.draw_line((a, 200), (b, 200), width=.24)
        page.draw_line((a, 224), (b, 224), width=.24)
    for a, b in dashes(200, 224):
        page.draw_line((200, a), (200, b), width=.24)
        page.draw_line((220, a), (220, b), width=.24)
    text(page, 202, 216, f"h=450{units}", 3.)
    text(page, 300, 300, "тщ. плиты 300 мм", 5.)
    draw_dimension(page, False, 240, [200, 220])
    draw_dimension(page, True, 185, [200, 224])
    return page


SCALE = ScaleInfo(STATUS_CONFIRMED, K, "axis_grid", "dimension_checks_passed", None)
WIN = (0., 0., 500., 500.)
GRID = (60., 60., 440., 440.)


def test_vector_sheet_gives_capital_without_touching_slab_layers() -> None:
    with pymupdf.open() as pdf:
        page = capital_page(pdf)
        layers = extract(pdf, page, WIN, [], [GRID], [SCALE], "horizontal", load_params(None),
                         MaskProfile())
        assert layers.source == "vector" and layers.capital_note is None
        assert [round(part.area) for part in layers.slab] == [160000]
        assert layers.openings == [] and layers.review == []
        item = one(layers.capitals)
        assert item.accepted and item.h_mm == 450 and item.dims_mm == (2000, 2400)
        assert item.shape.bounds == pytest.approx((200, 200, 220, 224), abs=.01)
        # На листе плиты вертикали не выделяются: площадь есть, объём не определён.
        assert item.slab_mm == 300 and item.vertical_m2 is None and item.extra_m3 is None
        assert item.area_m2 == pytest.approx(4.8, abs=.01)


def test_foundation_sheet_and_latin_units() -> None:
    with pymupdf.open() as pdf:
        page = capital_page(pdf, units="mm")
        params = load_params(None)
        assert one(extract(pdf, page, WIN, [], [GRID], [SCALE], "horizontal", params,
                           MaskProfile()).capitals).accepted
        # На фундаментной плите такая же рамка — приямок: капители не ищутся вовсе.
        pit = extract(pdf, page, WIN, [], [GRID], [SCALE], "foundation", params, MaskProfile())
        assert pit.capitals == [] and len(pit.slab) == 1
    with pymupdf.open() as pdf:
        page = capital_page(pdf, units="")
        found = one(extract(pdf, page, WIN, [], [GRID], [SCALE], "horizontal", load_params(None),
                            MaskProfile()).capitals)
        assert found.reasons == ("no_units",) and found.h_mm == 450


def test_bad_geometry_of_one_capital_keeps_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    left, right = frame_tracks(100, 100, 120, 124), frame_tracks(200, 100, 220, 124)
    labels = [Label(450, True, (104, 104, 116, 108)), Label(600, True, (204, 104, 216, 108))]
    genuine = capitals.double_frame

    def broken(frame: Frame, *args: object) -> bool:
        if frame.bounds[0] < 150:
            raise GEOSException("TopologyException")
        return genuine(frame, [], [], K)

    monkeypatch.setattr(capitals, "double_frame", broken)
    notes: list[str] = []
    bad, good = assemble(
        labels, {}, left[0] + right[0], left[1] + right[1],
        frame_spans(100, 100, 120, 124) + frame_spans(200, 100, 220, 124),
        K, SLAB, None, 300, notes=notes)
    assert bad.reasons == ("geometry_error",) and bad.shape.equals(box(104, 104, 116, 108))
    assert good.accepted and good.h_mm == 600 and notes == ["h=450"]


def test_degenerate_frame_is_not_a_capital(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capitals, "frame_around", lambda *_: Frame((104., 100., 104., 124.), ()))
    notes: list[str] = []
    item = one(assemble([Label(450, True, (104, 104, 116, 108))], {}, *frame_tracks(1, 1, 9, 9),
                        [], K, SLAB, None, 300, notes=notes))
    assert item.reasons == ("geometry_error",) and notes == ["h=450"]


@pytest.mark.parametrize("name", ["double_frame", "find_capitals"])
def test_failed_capitals_do_not_cost_the_view(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    def broken(*_: object, **__: object) -> bool:
        raise GEOSException("TopologyException")

    monkeypatch.setattr(capitals if name == "double_frame" else plan_masks, name, broken)
    with pymupdf.open() as pdf:
        layers = extract(pdf, capital_page(pdf), WIN, [], [GRID], [SCALE], "horizontal",
                         load_params(None), MaskProfile())
    assert len(layers.slab) == 1 and not layers.notes and layers.capital_note
