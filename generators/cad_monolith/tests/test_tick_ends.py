"""Спорный конец размера при двух засечках вплотную. Только синтетика."""

import pymupdf

from cad_monolith.dimension_ticks import controls
from cad_monolith.tick_ends import contested

CLIP = (0, 0, 600, 400)


def test_second_tick_next_to_the_end_contests_a_short_dimension() -> None:
    # Размер 127 pt, вторая засечка в 0,72 pt: варианты расходятся на 0,57 %.
    ticks = [100.0, 227.08, 227.8]
    assert contested(ticks, 100.0, 227.08, 163.7)
    # Подпись стоит явно по первому варианту: середина второго дальше допуска.
    assert not contested([100.0, 227.08, 229.3], 100.0, 227.08, 163.0)
    # На длинном размере те же 0,72 pt меньше допуска масштаба.
    assert not contested([100.0, 500.0, 500.72], 100.0, 500.0, 300.2)
    # Дальняя засечка — другой размер цепочки, а не вариант конца.
    assert not contested([100.0, 227.08, 260.0], 100.0, 227.08, 163.5)
    assert not contested([100.0, 227.08], 100.0, 227.08, 163.5)


def _chain(page: pymupdf.Page, ticks: list[float], label: str, middle: float) -> None:
    page.draw_line((ticks[0], 100), (ticks[-1], 100), width=.25)
    for x in ticks:
        for d in (-2.4, 2.4):
            page.draw_line((x, 100), (x+d, 100-d), width=.84)
    page.insert_text((middle-pymupdf.get_text_length(label, fontsize=8)/2, 97), label, fontsize=8)


def test_controls_drop_the_contested_dimension_only_on_request() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        _chain(page, [100.0, 227.08, 227.8], "9020", 163.9)
        (kept,) = controls(page, CLIP, bold_ticks=True)
        assert (kept.start, round(kept.end, 2), kept.value) == (100, 227.08, 9020)
        assert controls(page, CLIP, bold_ticks=True, sure_ends=True) == []
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=400)
        _chain(page, [100.0, 227.8], "9020", 163.9)
        (single,) = controls(page, CLIP, bold_ticks=True, sure_ends=True)
        assert (single.start, round(single.end, 2), single.value) == (100, 227.8, 9020)
