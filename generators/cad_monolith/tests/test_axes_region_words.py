"""Поиск осей по визуальной области на синтетических листах."""

import pymupdf
import pytest

from cad_monolith.axes import Axes, PlanNotFoundError, locate_plan, snap_axes
from cad_monolith.params import load_params
from cad_monolith.pipeline import _region_page
from tests.synth import text


def _grid(page: pymupdf.Page, x: int, y: int, suffix: str = "", *, transpose: bool = False) -> None:
    def label(dx: int, dy: int, mark: str) -> None:
        if transpose:
            dx, dy = dy, dx
        text(page, x + dx, y + dy, mark + suffix)

    for i, letter in enumerate("АБВ", 1):
        label(30 * i, 120, str(i))
        label(0, 30 * i, letter)


def test_rotated_region_preserves_original_axis_positions() -> None:
    p = load_params(None)
    with pymupdf.open() as doc:
        page = doc.new_page(width=1000, height=400)
        _grid(page, 660, 30, transpose=True)
        page.set_rotation(90)
        expected = locate_plan(page, p)
        assert expected[0].rotation_deg == 90
        page.set_rotation(0)
        _grid(page, 100, 230, transpose=True)
        page.set_rotation(90)
        assert locate_plan(page, p) != expected
        # После поворота визуальный лист 400×1000: нужная сетка внизу справа.
        assert locate_plan(page, p, region_norm=(0.6, 0.6, 0.98, 0.8)) == expected
        with pytest.raises(PlanNotFoundError):
            locate_plan(page, p, region_norm=(0.4, 0.4, 0.5, 0.5))


def test_region_limits_buildings_and_suffix_search() -> None:
    p = load_params(None)
    with pymupdf.open() as doc:
        page = doc.new_page(width=1000, height=400)
        _grid(page, 40, 30, "/1")
        _grid(page, 250, 30, "/2")
        expected = locate_plan(page, p)
        assert set(expected[2]["buildings"]) == {"1", "2"}
        _grid(page, 600, 130, "/1")
        _grid(page, 800, 130, "/3")
        assert locate_plan(page, p, region_norm=(0, 0, 0.5, 1)) == expected


def test_region_limits_digit_rows_and_bottom_plan_retry() -> None:
    p = load_params(None)
    with pymupdf.open() as doc:
        page = doc.new_page(width=1000, height=1400)
        _grid(page, 50, 20)
        _grid(page, 50, 800)
        expected = locate_plan(page, p)
        assert expected[2]["chosen"] == "bottom"
        _grid(page, 640, 1050)
        assert locate_plan(page, p, region_norm=(0, 0, 0.5, 1)) == expected


def test_snap_clips_each_segment_of_mixed_path() -> None:
    p = load_params(None)
    ax = Axes({1: 101, 2: 111}, {"А": 201}, [], [])
    with pymupdf.open() as doc:
        page = doc.new_page(width=2000, height=2000)
        path = page.new_shape()
        path.draw_line((101, 800), (101, 1400))  # за пределами ROI
        path.draw_line((100, 800), (100, 150))  # вертикаль на левой границе, внутри 500 pt
        path.draw_line((110, 1250), (110, 680))  # внутри только 20 pt
        path.draw_line((40, 200), (800, 200))  # горизонталь на верхней границе
        path.finish(width=0.3, closePath=False)
        path.commit()
        drawings = page.get_drawings()
        assert len(drawings) == 1
        assert snap_axes(ax, drawings, p) == ({1: 101, 2: 110}, {"А": 200})
        assert snap_axes(ax, drawings, p, clip_pt=(100, 200, 700, 700)) == (
            {1: 100, 2: 111}, {"А": 200},
        )


def test_snap_uses_clipped_delta_for_nearly_vertical_line() -> None:
    p = load_params(None)
    ax = Axes({1: 101}, {}, [], [])
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=1200)
        page.draw_line((100, 100), (100.08, 1100), width=0.3)
        drawings = page.get_drawings()
        assert snap_axes(ax, drawings, p) == ({1: 101}, {})
        # Внутри ROI остаются 500 pt по Y и 0.04 pt по X вместо исходных 0.08 pt.
        assert snap_axes(ax, drawings, p, clip_pt=(90, 300, 110, 800)) == ({1: 100}, {})


def test_region_page_derotates_snap_clip() -> None:
    p = load_params(None)
    with pymupdf.open() as doc:
        page = doc.new_page(width=2000, height=1000)
        _grid(page, 1250, 350, transpose=True)
        page.set_rotation(90)
        bounds = (0.1, 0.5, 0.8, 0.9)  # в исходных координатах (1000, 200, 1800, 900)
        ax, _, _ = locate_plan(page, p, region_norm=bounds)
        near = round(ax.x_by_num[1])
        page.set_rotation(0)
        page.draw_line((50, near), (850, near), width=0.3)
        page.draw_line((950, near + 1), (1850, near + 1), width=0.3)
        page.set_rotation(90)
        result = _region_page(page, 1, p, [bounds])["axes"]
        assert isinstance(result, dict)
        assert result["rotation_deg"] == 90 and result["x_pt"]["1"] == near + 1
