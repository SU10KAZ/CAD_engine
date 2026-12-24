"""Полоса без штриховки — не бетон вертикали: проём, отверстие, балка или стена на проверку."""

from __future__ import annotations

from itertools import pairwise

import pymupdf
import pytest

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.params import load_params
from cad_monolith.vertical import extract_vertical, run_hatch

type Rect = tuple[float, float, float, float]
SIZE = 600.0
K = 100 * 25.4 / 72


def _rect(page: pymupdf.Page, r: Rect, *, hatched: bool) -> None:
    x0, y0, x1, y1 = r
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
        page.draw_line(a, b, width=1.08)
    c = x0 + y0 + 3
    while hatched and c < x1 + y1:
        a = (min(x1, c - y0), max(y0, c - x1))
        b = (max(x0, c - y1), min(y1, c - x0))
        page.draw_line(a, b, width=0.24)
        c += 3


def _context(page: pymupdf.Page) -> Ctx:
    win = (0.0, 0.0, SIZE, SIZE)
    return Ctx(page, load_params(None), page_cache.drawings(page), win, K, None)


def _result(
    solid: list[Rect], blank: Rect, mark: tuple[tuple[float, float], ...] = ()
) -> tuple[list[str], float]:
    """Причины спорных полос и площадь принятого, pt²."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=SIZE, height=SIZE)
        for r in solid:
            _rect(page, r, hatched=True)
        _rect(page, blank, hatched=False)
        for a, b in pairwise(mark):
            page.draw_line(a, b, width=0.24)
        ctx = _context(page)
        comps = run_hatch(ctx)
        assert ctx.log["unhatched_walls_recovered"] == 1 - len(ctx.doubtful)
        return [reason for reason, _ in ctx.doubtful], sum(c.poly.area for c in comps)


def _area(*rects: Rect) -> float:
    return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)


# К8 стр. 20: простенок, просвет 200×1800 и продолжение стены.
UPPER: Rect = (100, 100, 105.6, 127)
LOWER: Rect = (100, 178, 105.6, 300)
GAP: Rect = (100, 127, 105.6, 178)


def test_gap_between_hatched_ends_is_doubtful() -> None:
    reasons, area = _result([UPPER, LOWER], GAP)
    assert reasons == ["unhatched_gap"]
    assert area == pytest.approx(_area(UPPER, LOWER), rel=0.01)


def test_gap_at_the_corner_is_doubtful() -> None:
    """Второй торец упирается в поперечную стену — на листах К1 12 и К8 11."""
    cross: Rect = (60, 178, 160, 183.6)
    reasons, _ = _result([UPPER, cross], GAP)
    assert reasons == ["unhatched_gap"]


def test_unhatched_strip_with_free_end_is_on_review() -> None:
    """К2 18: балка по краю плиты тем же контуром, что и стена."""
    reasons, area = _result([UPPER], GAP)
    assert reasons == ["unhatched_strip"]
    assert area == pytest.approx(_area(UPPER), rel=0.01)


def test_wall_with_dense_hatch_of_its_own_step_stays() -> None:
    """Штрихи внутри есть, но короткие: покрытие ниже порога листа, а бетон настоящий."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=SIZE, height=SIZE)
        _rect(page, UPPER, hatched=True)
        _rect(page, LOWER, hatched=True)
        _rect(page, (200, 100, 205.6, 180), hatched=False)
        for y in range(104, 180, 4):
            page.draw_line((201, y + 1), (202, y), width=0.24)
        ctx = _context(page)
        comps = run_hatch(ctx)
    assert not ctx.doubtful and ctx.log["unhatched_walls_recovered"] == 1
    assert sum(c.poly.area for c in comps) == pytest.approx(
        _area(UPPER, LOWER, (200, 100, 205.6, 180)), rel=0.01)


def test_strip_between_round_columns_is_not_a_wall_gap() -> None:
    """Торец принятой фигуры уже полосы: это не продолжение той же стены."""
    reasons, _ = _result([(102, 100, 105.6, 127), LOWER], GAP)
    assert reasons == ["unhatched_strip"]


def test_strip_with_opening_mark_is_doubtful() -> None:
    """К5: ниша вдоль стены с изломанной диагональю — отверстие плиты, а не вторая стена."""
    niche: Rect = (105.6, 190, 117, 235)
    mark = ((105.6, 235), (108.4, 194), (117, 190))
    reasons, area = _result([LOWER], niche, mark)
    assert reasons == ["opening_mark"]
    assert area == pytest.approx(_area(LOWER), rel=0.01)
    # Один наклонный отрезок (выноска, линия сечения) знаком не считается.
    assert _result([LOWER], niche, mark[:2])[0] == ["unhatched_strip"]


def test_doubtful_strip_is_reported_as_review() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=SIZE, height=SIZE)
        _rect(page, UPPER, hatched=True)
        _rect(page, LOWER, hatched=True)
        _rect(page, GAP, hatched=False)
        review = [e for e in extract_vertical(_context(page), "hatch") if e.cls == "review"]
    assert [e.details for e in review] == [{"reason": "unhatched_gap"}]
    assert review[0].geom.area == pytest.approx(_area(GAP), rel=0.01)
