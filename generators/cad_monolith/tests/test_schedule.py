"""Ведомость элементов: сечение марки берётся только из её строки."""

from __future__ import annotations

import pymupdf
import pytest

from cad_monolith import schedule
from cad_monolith.schedule import BEAM, CAPITAL, COLUMN, Section

TITLE = "Ведомость элементов"


def _page(doc: pymupdf.Document, rows: list[tuple[float, float, str]], angle: int = 0) -> None:
    page = doc.new_page(width=700, height=500)
    writer = pymupdf.TextWriter(page.rect)
    for x, y, text in rows:
        writer.append((x, y), text, font=pymupdf.Font("cjk"), fontsize=8)
    pivot = pymupdf.Point(350, 250)
    morph = (pivot, pymupdf.Matrix(angle)) if angle else None
    writer.write_text(page, morph=morph)


TABLE = [
    (100.0, 60.0, TITLE),
    (100.0, 100.0, "Б1"),
    (180.0, 100.0, "Балка 500x1000(h) мм"),
    (100.0, 130.0, "Кп1"),
    (180.0, 130.0, "Капитель 2400x2400x450(h)"),
    (100.0, 160.0, "К1"),
    (180.0, 160.0, "Колонна 400х1500"),
]


@pytest.mark.parametrize("angle", [0, 90])
def test_rows_give_sections_with_the_page(angle: int) -> None:
    with pymupdf.open() as doc:
        doc.new_page()
        _page(doc, TABLE, angle)
        assert schedule.read(doc) == {
            "Б1": (Section(BEAM, (500, 1000), 2),),
            "Кп1": (Section(CAPITAL, (2400, 2400, 450), 2),),
            "К1": (Section(COLUMN, (400, 1500), 2),),
        }


@pytest.mark.parametrize(
    "text", ["Балка 500x1000", "Балка 500x1000x200(h)", "Капитель 2400x450(h)", "Плита 500x1000(h)"]
)
def test_height_must_be_named_and_size_must_fit_the_kind(text: str) -> None:
    with pymupdf.open() as doc:
        _page(doc, [(100, 60, TITLE), (100, 100, "Б1"), (180, 100, text)])
        assert schedule.read(doc) == {}


def test_section_needs_a_mark_in_its_own_row_and_a_titled_page() -> None:
    with pymupdf.open() as doc:
        _page(doc, [(100, 60, TITLE), (100, 90, "Б1"), (180, 110, "Балка 500x1000(h)")])
        _page(doc, [(100, 100, "Б2"), (180, 100, "Балка 500x1000(h)")])
        assert schedule.read(doc) == {}


def test_mark_with_two_sections_keeps_both() -> None:
    with pymupdf.open() as doc:
        for size in ("300x600", "400x700"):
            _page(doc, [(100, 60, TITLE), (100, 100, "Бм1"), (180, 100, f"Балка {size}(h)")])
        assert schedule.read(doc)["Бм1"] == (
            Section(BEAM, (300, 600), 1),
            Section(BEAM, (400, 700), 2),
        )


def test_legend_explains_the_letters_of_a_mark() -> None:
    with pymupdf.open() as doc:
        _page(
            doc,
            [
                (100, 60, "Кп1 - капитель монолитная"),
                (100, 90, "Б1 - балка монолитная"),
                (100, 120, "К1 - колонна"),
                (300, 120, "Б2"),
            ],
        )
        assert schedule.legend(doc[0]) == {"Кп": CAPITAL, "Б": BEAM}
