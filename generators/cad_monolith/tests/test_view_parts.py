"""Вид плиты с подписями: добавка идёт рядом с масками и не меняет их."""

from __future__ import annotations

from itertools import pairwise

import pymupdf
import pytest

from cad_monolith import view_parts
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Layers, MaskProfile, extract
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo

SCALE = ScaleInfo(STATUS_CONFIRMED, 100, "axis_grid", "dimension_checks_passed", None)
WIN = (0.0, 0.0, 500.0, 500.0)
GRID = (60, 60, 440, 440)
PEN = 0.24


def _view(pdf: pymupdf.Document, *, labels: bool) -> Layers:
    """Серая плита 400×400 pt, внутри — обведённый участок со своей подписью."""
    page = pdf.new_page(width=500, height=500)
    stream = pdf.get_new_xref()
    pdf.update_object(stream, "<<>>")
    # Две заливки встык — одна плита.
    fills = b"50 50 200 400 re f 250 50 200 400 re f"
    pdf.update_stream(stream, b".88 g " + fills)
    page.set_contents(stream)
    ring = [(100, 100), (250, 100), (250, 250), (100, 250), (100, 100)]
    for a, b in pairwise(ring):
        page.draw_line(a, b, width=3 * PEN, color=(0, 0, 0))
    for y in range(470, 498, 4):
        page.draw_line((20, y), (480, y), width=PEN, color=(0, 0, 0))
    if labels:
        writer = pymupdf.TextWriter(page.rect)
        for x, y, text in (
            (150, 170, "+0,000"),
            (150, 180, "t=600"),
            (350, 350, "+0,000"),
            (350, 360, "t=300"),
        ):
            writer.append((x, y), text, font=pymupdf.Font("cjk"), fontsize=8)
        writer.write_text(page)
    return extract(
        pdf, page, WIN, [], [GRID], [SCALE], "horizontal", load_params(None), MaskProfile()
    )


def _masks(layers: Layers) -> list[list[str]]:
    return [[g.wkt for g in shapes] for shapes in (layers.slab, layers.vertical, layers.openings)]


def test_zone_is_added_beside_the_same_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    with pymupdf.open() as pdf:
        layers = _view(pdf, labels=True)
    [zone] = layers.parts
    assert (zone.cls, zone.details["mm"], zone.details["plate_mm"]) == ("zone", 600, 300)
    assert zone.geom.area == pytest.approx(150 * 150, rel=0.02)
    monkeypatch.setattr(view_parts, "extract", lambda *_: view_parts.Parts())
    with pymupdf.open() as pdf:
        plain = _view(pdf, labels=True)
    assert plain.parts == [] and _masks(plain) == _masks(layers)


def test_view_without_labels_is_left_alone() -> None:
    with pymupdf.open() as pdf:
        layers = _view(pdf, labels=False)
    assert layers.slab and layers.parts == [] and layers.parts_log == {}


def test_failure_of_the_addition_keeps_the_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise ValueError

    monkeypatch.setattr(view_parts, "extract", broken)
    with pymupdf.open() as pdf:
        layers = _view(pdf, labels=True)
    assert layers.slab and layers.parts == [] and layers.parts_log == {"failed": "ValueError"}
