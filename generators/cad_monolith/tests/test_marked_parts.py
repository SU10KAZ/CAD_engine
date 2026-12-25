"""Капители и балки по маркам: рамка плана обязана повторить сечение ведомости."""

from __future__ import annotations

from itertools import pairwise

import pymupdf
import pytest
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith import marked_parts, view_parts
from cad_monolith.marked_frames import Frames
from cad_monolith.params import load_params
from cad_monolith.plate_zones import Plate
from cad_monolith.sheet_marks import Seg

K = 70.55
PEN = 0.28
FIELD = box(0, 0, 700, 500)
SLAB = box(40, 40, 660, 460)
CAP = 2400 / K
B500 = 500 / K
type XY = tuple[float, float]


def _seg(a: XY, b: XY, pen: float = 2.0) -> Seg:
    return Seg(LineString([a, b]), pen, True, 0.0)


def _frame(x0: float, y0: float, w: float, h: float, pen: float = 2.0) -> list[Seg]:
    ring = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)]
    return [_seg(a, b, pen) for a, b in pairwise(ring)]


def _write(page: pymupdf.Page, *rows: tuple[float, float, str]) -> None:
    writer = pymupdf.TextWriter(page.rect)
    for x, y, text in rows:
        writer.append((x, y), text, font=pymupdf.Font("cjk"), fontsize=6)
    writer.write_text(page)


def _line(page: pymupdf.Page, a: XY, b: XY, pen: float, dashes: str | None = None) -> None:
    page.draw_line(a, b, width=PEN * pen, color=(0, 0, 0), dashes=dashes)


def _box(page: pymupdf.Page, x: float, y: float, w: float, h: float, dashes: str | None) -> None:
    ring = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
    for a, b in pairwise(ring):
        _line(page, a, b, 2.0, dashes)


def _volume(doc: pymupdf.Document, *, capital: str = "2400x2400x450(h)") -> None:
    """Лист: плита 300, капитель с колонной, балка Б1; следующая страница — ведомость."""
    page = doc.new_page(width=700, height=500)
    # Тонкие размерные линии: самое ходовое перо листа.
    for y in range(465, 495, 2):
        _line(page, (40, y), (660, y), 1.0)
    _box(page, 100, 100, CAP, CAP, "[6 3] 0")
    _box(page, 100 + CAP / 2 - 200 / K, 100 + 6, 400 / K, 1500 / K, None)
    for face in (300.0, 300 + B500):
        _line(page, (200, face), (400, face), 3.0, "[6 3] 0")
    for x in (200.0, 400.0):
        _line(page, (x, 300), (x, 300 + B500), 3.0)
    _write(
        page,
        (100 + 3, 100 + CAP - 3, "Кп1"),
        (295, 296, "Б1"),
        (500, 430, "t=300"),
        (500, 420, "+0,000"),
        (600, 20, "Кп1 - капитель"),
        (600, 30, "Б1 - балка"),
    )
    table = doc.new_page(width=700, height=500)
    _write(
        table,
        (100, 60, "Ведомость элементов"),
        (100, 100, "Б1"),
        (180, 100, "Балка 500x1000(h)"),
        (100, 130, "Кп1"),
        (180, 130, f"Капитель {capital}"),
        (100, 160, "К1"),
        (180, 160, "Колонна 400х1500"),
    )


def _extract(doc: pymupdf.Document, slab: Polygon = SLAB) -> view_parts.Parts:
    return view_parts.extract(doc, doc[0], FIELD, [slab], [], load_params(None), K)


def test_capital_and_beam_take_the_section_from_the_schedule() -> None:
    with pymupdf.open() as doc:
        _volume(doc)
        found = _extract(doc)
    [capital] = found.capitals
    out = capital.out()
    assert (out["mark"], out["schedule_page"], capital.h_mm) == ("Кп1", 2, 450)
    # Ниже плиты 300: 150 мм высоты за вычетом колонны.
    assert capital.extra_m3 == pytest.approx((2.4 * 2.4 - 0.4 * 1.5) * 0.15, rel=0.02)
    [beam] = [el for el in found.items if el.cls == "beam"]
    assert (beam.details["b_mm"], beam.details["h_mm"]) == (500, 1000)
    assert (beam.details["section_source"], beam.details["schedule_page"]) == ("schedule", 2)
    assert beam.details["volume_below_slab_m3"] == pytest.approx(
        200 * K / 1000 * 0.5 * 0.7, rel=0.02
    )


def test_frame_of_another_size_is_refused() -> None:
    with pymupdf.open() as doc:
        _volume(doc, capital="2400x3000x450(h)")
        found = _extract(doc)
    assert found.capitals == []
    assert [m["reason"] for m in found.log["marked_capitals"]["marks_without_frame"]] == [
        "frame_not_found"
    ]


def test_mark_with_two_sections_that_both_fit_stays_open() -> None:
    with pymupdf.open() as doc:
        _volume(doc)
        other = doc.new_page(width=700, height=500)
        _write(
            other,
            (100, 60, "Ведомость элементов"),
            (100, 130, "Кп1"),
            (180, 130, "Капитель 2400x2400x600(h)"),
        )
        found = _extract(doc)
    assert found.capitals == []
    assert [m["reason"] for m in found.log["marked_capitals"]["marks_without_frame"]] == [
        "ambiguous_size"
    ]


def test_mark_without_legend_or_schedule_gives_nothing() -> None:
    with pymupdf.open() as doc:
        _volume(doc)
        doc.delete_page(1)
        found = _extract(doc)
        assert found.capitals == [] and not [el for el in found.items if el.cls == "beam"]
        assert found.log["beams"]["marks_without_beam"][0]["reason"] == "not_in_schedule"
    with pymupdf.open() as doc:
        page = doc.new_page(width=700, height=500)
        _box(page, 100, 100, CAP, CAP, None)
        _write(page, (110, 130, "Кп1"))
        assert _extract(doc) == view_parts.Parts()


def test_capital_outside_the_slab_is_refused() -> None:
    with pymupdf.open() as doc:
        _volume(doc)
        found = _extract(doc, box(110, 40, 660, 460))
    assert [m["reason"] for m in found.log["marked_capitals"]["marks_without_frame"]] == [
        "outside_slab"
    ]


def test_turned_frame_and_mark_beside_the_frame() -> None:
    label = box(105, 110, 115, 118)
    turned = [
        Seg(LineString(rotate(s.line, 27, (117, 117)).coords), s.pen, s.solid, s.gray)
        for s in _frame(100, 100, CAP, CAP)
    ]
    found = Frames(turned).find(label, [(CAP, CAP)])
    assert found and found[0].area == pytest.approx(CAP * CAP, rel=0.02)
    beside = Frames(_frame(100, 100, CAP, CAP)).find(box(88, 110, 98, 118), [(CAP, CAP)])
    assert beside and beside[0].bounds == pytest.approx((100, 100, 100 + CAP, 100 + CAP), abs=0.1)
    assert Frames(_frame(100, 100, CAP, CAP)[:3]).find(label, [(CAP, CAP)]) is None


def test_faces_of_the_beam_do_not_make_a_column() -> None:
    strip = box(100, 100, 300, 100 + B500)
    faces = [_seg((100, y), (300, y), 3.0) for y in (100.0, 100 + B500)]
    ticks = [_seg((x, 100), (x, 100 + B500), 3.0) for x in (150.0, 150 + 1800 / K)]
    size = [(1800 / K, B500), (B500, 1800 / K)]
    assert Frames([*faces, *ticks]).crossing(strip, size) == []
    own = _frame(150, 100, 1800 / K, B500, pen=1.0)
    [column] = Frames([*faces, *own]).crossing(strip, size)
    assert column.area == pytest.approx(1800 * 500 / K / K, rel=0.02)


def test_section_laid_over_the_plate_does_not_cut_it() -> None:
    cut = Polygon(SLAB).difference(box(300, 0, 308, 500))
    plate = marked_parts.sealed(Plate(cut, 300, 0.0), K)
    assert plate.shape.area == pytest.approx(SLAB.area)
    opening = Plate(SLAB.difference(Point(300, 250).buffer(40)), 300, 0.0)
    assert marked_parts.sealed(opening, K).shape.area == pytest.approx(opening.shape.area, rel=1e-3)


@pytest.mark.parametrize("section", [None, "Балка 500x700(h)"])
def test_second_mark_on_the_same_strip_leaves_the_beam_without_a_height(
    section: str | None,
) -> None:
    with pymupdf.open() as doc:
        _volume(doc)
        _write(doc[0], (230, 296, "Б9"))
        if section:
            _write(doc[1], (100, 190, "Б9"), (180, 190, section))
        found = _extract(doc)
    [beam] = [el for el in found.items if el.cls == "beam"]
    assert (beam.details["h_mm"], beam.details["reason"]) == (None, "labels_conflict")
    assert beam.details["volume_below_slab_m3"] is None


def test_schedule_alone_names_the_mark_unless_its_letters_mean_two_things() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=700, height=500)
        _write(page, (100, 100, "Бм1"), (100, 130, "К4"))
        table = doc.new_page(width=700, height=500)
        _write(
            table,
            *((100, 60, "Ведомость элементов"), (100, 100, "Бм1"), (180, 100, "Балка 300x600(h)")),
            *((100, 130, "К4"), (180, 130, "Балка 300x700(h)")),
            *((100, 160, "К5"), (180, 160, "Колонна 400х400")),
        )
        found = marked_parts.marks(doc, doc[0], FIELD, "beam")
    assert [(m.text, m.sections[0].sizes) for m in found] == [("Бм1", (300, 600))]
