"""Компоновочная схема с мелкими осями: её штриховка — не вертикали плана."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from cad_monolith import page_cache, vertical
from cad_monolith.axes import Window
from cad_monolith.key_plan import overview_box
from cad_monolith.pipeline import extract_pages
from tests import synth


def _mark(page: pymupdf.Page, x: float, y: float, name: str, radius: float) -> None:
    page.draw_circle((x, y), radius, width=0.3)
    size = radius * 0.8
    width = synth.FONT.text_length(name, fontsize=size)
    synth.text(page, x - width / 2, y + size * 0.35, name, size)


def _grid(page: pymupdf.Page, x: float, y: float, step: float, radius: float) -> None:
    """Цифры рядом снизу, буквы колонкой слева; `x, y` — левый верхний угол марок."""
    for i in range(4):
        _mark(page, x + step * (i + 1), y + 4 * step, str(i + 1), radius)
        _mark(page, x, y + step * i, "АБВГ"[i], radius)


def _box(page: pymupdf.Page) -> Window | None:
    return overview_box(page, page_cache.drawings(page))


def test_small_full_grid_beside_the_plan_is_an_overview() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=1000, height=800)
        _grid(page, 100, 100, 150, 14)
        _grid(page, 800, 60, 35, 6.8)
        assert _box(page) == pytest.approx((800, 60, 940, 200), abs=0.1)


@pytest.mark.parametrize(
    "case",
    ["same_rings", "only_small", "digits_only", "plan_digits_only", "mark_inside", "large_area",
     "two"],
)
def test_uncertain_overview_is_kept(case: str) -> None:
    """Равные кружки, неполная сетка, марка плана внутри, крупная или вторая схема — отказ."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=1000, height=800)
        if case == "plan_digits_only":
            for i in range(4):
                _mark(page, 100 + 150 * i, 100, str(i + 1), 14)
                _mark(page, 100 + 150 * i, 700, str(i + 1), 14)
        elif case != "only_small":
            _grid(page, 100, 100, 150, 14)
        if case == "digits_only":
            for i in range(4):
                _mark(page, 800 + 35 * i, 60, str(i + 1), 6.8)
        else:
            _grid(page, 800, 60, 35, 12 if case == "same_rings" else 6.8)
        if case == "mark_inside":
            _mark(page, 870, 130, "5", 14)
        if case == "large_area":
            _mark(page, 480, 460, "9", 6.8)
        if case == "two":
            _grid(page, 800, 500, 35, 5)
        assert _box(page) is None


def _hatched_overview(source: Path, target: Path, plan_radius: float) -> Path:
    with pymupdf.open(source) as doc:
        page = doc[0]
        for n in range(1, 9):
            page.draw_circle((synth.digit_x(n), synth.DIGIT_Y), plan_radius, width=0.3)
        for i in range(len(synth.LETTERS)):
            page.draw_circle((synth.LETTER_X, synth.letter_y(i)), plan_radius, width=0.3)
        _grid(page, 752, 60, 20, 5)
        synth._wall_hatch(page, 775, 78, synth.mm_to_pt(300), synth.mm_to_pt(1500))
        doc.save(target)
    return target


@pytest.mark.parametrize(("radius", "extra"), [(14.0, 0), (6.0, 1)])
def test_hatched_building_on_overview_is_not_a_column(
    tmp_path: Path, radius: float, extra: int
) -> None:
    plain = synth.vertical_hatch_pdf(tmp_path / "v.pdf")
    pdf = _hatched_overview(plain, tmp_path / "o.pdf", radius)
    scale = {1: synth.scale_file(tmp_path / "scale.json")}
    before = extract_pages(plain, [1], scale, None)["pages"][0]
    after = extract_pages(pdf, [1], scale, None)["pages"][0]
    found = [e for e in after["elements"] if e["class"] != "review"]
    review = [e for e in after["elements"] if e["class"] == "review"]
    assert len(found) == len(before["elements"]) + extra
    assert after["diagnostics"].get("overview_dropped", 0) == 1 - extra
    if not extra:
        assert [e["area_m2"] for e in found] == [e["area_m2"] for e in before["elements"]]
        # Снятый контур виден человеку, а не пропадает.
        (item,) = review
        assert item["details"] == {"reason": "key_plan"}
        assert item["area_m2"] == pytest.approx(0.45, rel=0.02)


def test_sheet_with_overview_contours_only_is_not_a_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = synth.vertical_hatch_pdf(tmp_path / "v.pdf")
    monkeypatch.setattr(vertical, "overview_box", lambda *_: (0.0, 0.0, 5000.0, 5000.0))
    page = extract_pages(pdf, [1], {1: synth.scale_file(tmp_path / "s.json")}, None)["pages"][0]
    assert page["status"] == "no_elements" and page["elements"]
    assert {e["details"]["reason"] for e in page["elements"]} == {"key_plan"}
