"""Прямоугольник обводки одинаков, записан ли он в PDF четырьмя линиями или одним элементом."""

from __future__ import annotations

import pymupdf
import pytest

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.geom import line_edges
from cad_monolith.hatch_family import leading_style
from cad_monolith.params import load_params
from cad_monolith.vertical import run_hatch

WIN = (0.0, 0.0, 400.0, 400.0)
BOX = [(100, 100), (112, 100), (112, 112), (100, 112)]
TURNED = [(200, 100), (210, 104), (206, 114), (196, 110)]


def _context(page: pymupdf.Page) -> Ctx:
    return Ctx(page, load_params(None), page_cache.drawings(page), WIN, None, None)


def _column(page: pymupdf.Page, corners: list[tuple[int, int]], *, whole: bool) -> None:
    shape = page.new_shape()
    if whole:
        shape.draw_quad(pymupdf.Quad(corners[0], corners[1], corners[3], corners[2]))
        shape.finish(width=1.32, color=(0, 0, 0))
    else:
        for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
            shape.draw_line(a, b)
            shape.finish(width=1.32, color=(0, 0, 0))
    (x0, y0), (x1, y1), _, (x3, y3) = corners
    # Штрихи между смежными сторонами: концы стоят на контуре.
    for t in (0.25, 0.5, 0.75, 1.0):
        shape.draw_line(
            (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t), (x0 + (x3 - x0) * t, y0 + (y3 - y0) * t)
        )
        shape.finish(width=0.24, color=(0, 0, 0))
    shape.commit()


@pytest.mark.parametrize("corners", [BOX, TURNED])
def test_column_outline_does_not_depend_on_pdf_primitive(corners: list[tuple[int, int]]) -> None:
    found = []
    for whole in (False, True):
        with pymupdf.open() as doc:
            page = doc.new_page(width=400, height=400)
            _column(page, corners, whole=whole)
            kinds = {i[0] for d in page_cache.drawings(page) if d["width"] > 1 for i in d["items"]}
            assert (kinds <= {"qu", "re"}) is whole
            found.append(run_hatch(_context(page)))
    assert [len(c) for c in found] == [1, 1]
    assert found[0][0].poly.symmetric_difference(found[1][0].poly).area < 0.05


def test_curve_has_no_straight_edges_and_repeated_corner_is_dropped() -> None:
    a, b, c = pymupdf.Point(0, 0), pymupdf.Point(5, 0), pymupdf.Point(5, 5)
    assert line_edges(("c", a, b, b, c)) == []
    assert line_edges(("qu", pymupdf.Quad(a, b, a, c))) == [(a, b), (b, c), (c, a)]


def test_each_side_is_returned_once() -> None:
    """Штрих туда и обратно дважды одним путём PyMuPDF отдаёт как 'qu' с двумя вершинами."""
    a, b = pymupdf.Point(0, 0), pymupdf.Point(5, 5)
    assert line_edges(("qu", pymupdf.Quad(a, b, b, a))) == [(a, b)]
    assert len(line_edges(("re", pymupdf.Rect(0, 0, 5, 4)))) == 4


def _strokes(page: pymupdf.Page, *, ticks: int, hatch: int) -> None:
    shape = page.new_shape()
    for i in range(ticks):  # засечка — две половины встык
        x, y = 20 + 12 * (i % 30), 20 + 20 * (i // 30)
        for end in ((x - 2.4, y + 2.4), (x + 2.4, y - 2.4)):
            shape.draw_line((x, y), end)
            shape.finish(width=0.84, color=(0, 0, 0))
    for i in range(hatch):
        shape.draw_line((20 + 3 * i, 300), (26 + 3 * i, 306))
        shape.finish(width=0.24, color=(0, 0, 0))
    shape.commit()


def test_dimension_ticks_do_not_vote_for_hatch() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        _strokes(page, ticks=40, hatch=30)
        style = leading_style(_context(page))
        assert style is not None
        assert (style.pen, style.angle) == (0.24, 45)


def test_ticks_do_not_choose_hatch_without_hint() -> None:
    """Подбор штриховки листа отсеивает засечки так же, как голос за стиль семейства."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        _strokes(page, ticks=40, hatch=30)
        ctx = _context(page)
        run_hatch(ctx)
        assert ctx.log["hatch_selected"] == {"pen": 0.24, "angle": 45, "color": [0, 0, 0]}


def test_only_ticks_give_no_style() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        _strokes(page, ticks=40, hatch=0)
        assert leading_style(_context(page)) is None


def test_hatch_drawn_there_and_back_is_not_a_tick() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        _strokes(page, ticks=0, hatch=30)
        ctx = _context(page)
        # PyMuPDF замыкает путь: каждый штрих прочерчен дважды.
        assert sum(len(d["items"]) for d in ctx.drawings) == 60
        assert leading_style(ctx) is not None
