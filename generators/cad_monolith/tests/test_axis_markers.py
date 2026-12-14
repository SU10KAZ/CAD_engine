"""Контроль геометрии марок без реальных чертежей."""

import pymupdf
import pytest

from cad_monolith.axes import PlanNotFoundError, locate_plan
from cad_monolith.axis_markers import Bubble, circles, recover, region_marks
from cad_monolith.params import load_params
from cad_monolith.pipeline import _region_page
from tests.synth import text


def _label(page: pymupdf.Page, x: int, y: int, name: str) -> None:
    page.draw_circle((x, y), 12, width=0.3)
    text(page, x-4, y+2, name)


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("split", [True, False])
def test_staggered_edge_with_section_duplicate(transpose: bool, split: bool) -> None:
    p = load_params(None)
    with pymupdf.open() as doc:
        page = doc.new_page(width=700, height=700)

        def place(x: int, y: int, label: str) -> None:
            _label(page, y if transpose else x, x if transpose else y, label + "/3")

        for i in range(1, 6):
            place(120 + i*70, 510, str(i))
        for i, letter in enumerate("АБВГ"):
            place(45 if letter == "В" or (split and letter == "Б") else 105, 90+i*90, letter)
        place(610, 190, "В")
        for i in range(4):
            val = 90+i*90
            start, end = ((val, 120), (val, 560)) if transpose else ((120, val), (560, val))
            page.draw_line(start, end, width=0.3)
        if transpose:
            page.set_rotation(90)
        if split:
            with pytest.raises(PlanNotFoundError):
                locate_plan(page, p)
        else:
            assert "В" not in locate_plan(page, p)[0].y_by_let
        result = _region_page(page, 1, p, [(0, 0, 1, 1)])
        assert result["elements"] == [] and result["status"] == "scale_unconfirmed"
        diag = result["diagnostics"]
        assert isinstance(diag, dict)
        candidate, = diag["region_candidates"]
        assert candidate["axes"]["y_pt"]["В/3"] == 270
        assert candidate["axes"]["rotation_deg"] == (90 if transpose else 0)
        assert len(candidate["circle_marks"]) == 9
        assert "В/3" in candidate["recovered_letters"]
        assert candidate["marker_warnings"]


def test_staggered_marks_without_lines_do_not_create_grid() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=700, height=700)
        for i, letter in enumerate("АБВГ", 1):
            _label(page, 100+i*70, 510, f"{i}/3")
            _label(page, 40 if i % 2 else 70, i*90, f"{letter}/3")
        result = _region_page(page, 1, load_params(None), [(0, 0, 1, 1)])
        assert result["status"] == "no_plan" and result["axes"] is None


def test_circles_win_over_nearby_long_line() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=700)
        for i, ch in enumerate("АБВ", 1):
            _label(page, 100+i*100, 550, f"{i}/4")
            _label(page, 60, i*100, f"{ch}/4")
        page.draw_line((20, 102), (750, 102), width=0.3)
        result = _region_page(page, 1, load_params(None), [(0, 0, 1, 1)])
        diag = result["diagnostics"]
        assert isinstance(diag, dict)
        candidate, = diag["region_candidates"]
        assert candidate["axes"]["y_pt"]["А/4"] == 100
        assert any("А/4" in w for w in candidate["marker_warnings"])


@pytest.mark.parametrize("pattern", ["regular", "short", "irregular", "outside", "duplicate"])
def test_periodic_line_requires_grid_coverage_at_circle(pattern: str) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=700)
        for i, ch in enumerate("АБВ", 1):
            _label(page, 100+i*150, 550, f"{i}/4")
            _label(page, 60, i*100, f"{ch}/4")
        page.draw_line((20, 102), (750, 102), width=0.3)
        for i in range(10):
            x = 250 + 30*i
            if pattern == "irregular":
                x += 4*(i % 2)
            if pattern == "outside":
                x -= 220
            if pattern == "duplicate":
                x = 250
            if pattern == "short" and i >= 6:
                break
            page.draw_line((x, 100), (x+16, 100), width=0.3)
        diag = _region_page(page, 1, load_params(None), [(0, 0, 1, 1)])["diagnostics"]
        assert isinstance(diag, dict)
        candidate, = diag["region_candidates"]
        assert candidate["axes"]["y_pt"]["А/4"] == 100
        assert ("А/4" in candidate["periodic_marks"]) == (pattern == "regular")
        assert ("А/4" in candidate["line_confirmed_marks"]) == (pattern == "regular")


def test_no_cross_boundary_or_ellipse_match() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_circle((30, 30), 12)
        page.draw_oval((50, 20, 90, 40))
        rings = circles(page.get_drawings())
        assert len(rings) == 1
        assert not region_marks([(25, 25, 35, 35, "А/4")], rings, (22, 0, 100, 100))


def test_competing_edges_or_nonmonotone_rejected() -> None:
    p = load_params(None)
    digits = {f"{i}/3": [Bubble(100*i, 600, 12)] for i in range(1, 6)}
    letters = {f"{ch}/3": [Bubble(40 if i % 2 else 70, 100*i, 12)]
               for i, ch in enumerate("АБВГ", 1)}
    assert recover(digits | letters, p) is not None
    for group in letters.values():
        group.append(Bubble(group[0].x+530, group[0].y+20, 12))
    assert recover(digits | letters, p) is None
    for group in letters.values():
        group.pop()
    letters["В/3"] = [Bubble(40, 130, 12)]
    assert recover(digits | letters, p) is None
