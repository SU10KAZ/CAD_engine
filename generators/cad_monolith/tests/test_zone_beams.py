"""Добавка к листу: участки и балки дописываются, принятые контуры не меняются."""

from __future__ import annotations

from itertools import pairwise

import pymupdf
import pytest
from shapely.geometry import box

from cad_monolith import page_cache, plate_zones, zone_beams
from cad_monolith.context import Ctx
from cad_monolith.elements import SLAB, El
from cad_monolith.params import load_params

K = 35.28
PEN = 0.24
WIN = (0.0, 0.0, 700.0, 500.0)
B300 = 300 / K
type XY = tuple[float, float]


def _line(page: pymupdf.Page, *points: XY, pen: float, dashes: str | None = None) -> None:
    for a, b in pairwise(points):
        page.draw_line(a, b, width=PEN * pen, color=(0, 0, 0), dashes=dashes)


def _text(page: pymupdf.Page, x: float, y: float, *rows: str) -> None:
    writer = pymupdf.TextWriter(page.rect)
    for i, row in enumerate(rows):
        writer.append((x, y + 12 * i), row, font=pymupdf.Font("cjk"), fontsize=8)
    writer.write_text(page)


def _ring(x0: float, y0: float, x1: float, y1: float) -> list[XY]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _sheet(page: pymupdf.Page) -> tuple[Ctx, list[El]]:
    """Плита 200 с участком 500 и балкой 300×600 между двумя колоннами."""
    _line(page, *_ring(50, 50, 650, 450), pen=3.5)
    _line(page, *_ring(100, 250, 300, 400), pen=3.5)
    _text(page, 180, 320, "+3,000", "t=500")
    _text(page, 560, 400, "+3,000", "t=200")
    columns = [box(x, 95, x + 12, 95 + B300 + 10) for x in (188, 400)]
    _line(page, (200, 100), (400, 100), pen=3.5)
    _line(page, (200, 100 + B300), (400, 100 + B300), pen=2, dashes="[10 7] 0")
    _text(page, 450, 170, "Балка", "300х600(h)")
    _line(page, (448, 173), (500, 173), pen=1)
    _line(page, (448, 173), (300, 100 + B300 / 2), pen=1)
    items = [El("s1", SLAB, box(50, 50, 650, 450), {})]
    items += [El(f"v{i}", "vertical", c, {}) for i, c in enumerate(columns, 1)]
    return Ctx(page, load_params(None), page_cache.drawings(page), WIN, K, None), items


def test_zone_and_beam_are_added_and_nothing_else_changes() -> None:
    with pymupdf.open() as doc:
        ctx, items = _sheet(doc.new_page(width=700, height=500))
        before = [(el.cls, el.geom.wkt, dict(el.details)) for el in items]
        added = zone_beams.extract(ctx, items, PEN, K)
        assert [(el.cls, el.geom.wkt, dict(el.details)) for el in items] == before
        assert [(el.id, el.cls) for el in added] == [("z1", "zone"), ("bm1", "beam")]
        zone, beam = added
        assert (zone.details["mm"], zone.details["plate_mm"]) == (500, 200)
        assert zone.details["volume_delta_m3"] == pytest.approx(
            200 * 150 * K * K * 300 / 1e9, rel=0.02
        )
        assert (beam.details["b_mm"], beam.details["h_mm"]) == (300, 600)
        assert beam.details["volume_below_slab_m3"] == pytest.approx(
            200 * K / 1000 * 0.3 * 0.4, rel=0.03
        )
        assert ctx.log["thickness"]["plate_mm"] == 200
        assert ctx.log["beams"]["with_volume"] == 1


def test_sheet_without_labels_gets_nothing() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=700, height=500)
        _line(page, (200, 100), (400, 100), pen=3.5)
        _line(page, (200, 100 + B300), (400, 100 + B300), pen=2, dashes="[10 7] 0")
        ctx = Ctx(page, load_params(None), page_cache.drawings(page), WIN, K, None)
        items = [El("s1", SLAB, box(50, 50, 650, 450), {})]
        assert zone_beams.extract(ctx, items, PEN, K) == []
        assert ctx.log["beams"]["volume_below_slab_m3"] is None


def test_failure_of_the_addition_keeps_the_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise ValueError

    monkeypatch.setattr(plate_zones, "find", broken)
    with pymupdf.open() as doc:
        ctx, items = _sheet(doc.new_page(width=700, height=500))
        assert zone_beams.extract(ctx, items, PEN, K) == []
        assert ctx.log == {"zone_beams_failed": "ValueError"}


def test_marked_beam_takes_the_section_from_the_schedule_of_the_volume() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=700, height=500)
        columns = [box(x, 95, x + 12, 95 + B300 + 10) for x in (188, 400)]
        _line(page, (200, 100), (400, 100), pen=3.5)
        _line(page, (200, 100 + B300), (400, 100 + B300), pen=2, dashes="[10 7] 0")
        _text(page, 290, 97, "Бм3")
        _text(page, 560, 400, "+3,000", "t=200")
        table = doc.new_page(width=700, height=500)
        _text(table, 100, 60, "Ведомость элементов")
        _text(table, 100, 100, "Бм3")
        _text(table, 180, 100, "Балка 300x800(h)")
        page = doc[0]
        items = [El("s1", SLAB, box(50, 50, 650, 450), {})]
        items += [El(f"v{i}", "vertical", c, {}) for i, c in enumerate(columns, 1)]
        ctx = Ctx(page, load_params(None), page_cache.drawings(page), WIN, K, None)
        [beam] = zone_beams.extract(ctx, items, PEN, K)
    assert (beam.details["b_mm"], beam.details["h_mm"]) == (300, 800)
    assert (beam.details["section_source"], beam.details["schedule_page"]) == ("schedule", 2)
    assert beam.details["volume_below_slab_m3"] == pytest.approx(
        200 * K / 1000 * 0.3 * 0.6, rel=0.03
    )


def test_pylon_under_the_beam_is_not_counted_twice() -> None:
    long = 900 / K
    with pymupdf.open() as doc:
        ctx, items = _sheet(doc.new_page(width=700, height=500))
        pylons = [box(x, 420, x + long, 420 + B300) for x in (400, 480)]
        items += [El(f"p{i}", "vertical", g, {}) for i, g in enumerate(pylons)]
        for x in (250, 250 + long):
            _line(ctx.page, (x, 100), (x, 100 + B300), pen=2)
        fresh = Ctx(ctx.page, ctx.p, page_cache.drawings(ctx.page), WIN, K, None)
        beams = [el for el in zone_beams.extract(fresh, items, PEN, K) if el.cls == "beam"]
    assert len(beams) == 2
    assert sum(el.details["volume_below_slab_m3"] for el in beams) == pytest.approx(
        (200 * K - 900) / 1000 * 0.3 * 0.4, rel=0.03
    )
