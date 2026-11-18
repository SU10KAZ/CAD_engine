"""cad_walls v1.23: кружки марок из отдельных путей-отрезков; мелкая схема корпусов в углу листа."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pymupdf

from cad_walls.axes import read_axes
from cad_walls.params import load_params

P = load_params(None)
D = 22.7


def _ring(page: pymupdf.Page, cx: float, cy: float, d: float, split: bool = True) -> None:
    n = 24
    pts = [
        (cx + d / 2 * math.cos(2 * math.pi * k / n), cy + d / 2 * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]
    if split:
        # объект 346: каждый отрезок кружка - отдельный путь, под кружком белый квадрат
        square = pymupdf.Rect(cx - d / 2, cy - d / 2, cx + d / 2, cy + d / 2)
        page.draw_rect(square, color=None, fill=(1, 1, 1))
        for k in range(n):
            page.draw_line(pts[k], pts[(k + 1) % n])
    else:
        page.draw_polyline([*pts, pts[0]])


def _dashed(page: pymupdf.Page, a: tuple[float, float], b: tuple[float, float]) -> None:
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    s = 0.0
    while s < length:
        e = min(s + 20.0, length)
        page.draw_line((a[0] + ux * s, a[1] + uy * s), (a[0] + ux * e, a[1] + uy * e))
        s = e + 4.0


def _sheet(path: Path, split: bool = True, scheme: bool = False) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=600)
    for k in range(5):
        x = 120.0 + 110 * k
        _ring(page, x, 520.0, D, split=split)
        page.insert_text((x - 6, 523.0), f"2/{k + 1}", fontsize=8, fontname="helv")
        _dashed(page, (x, 500.0), (x, 80.0))
    for k, y in enumerate((120.0, 260.0, 400.0)):
        _ring(page, 50.0, y, D, split=split)
        page.insert_text((44.0, y + 3), f"2/{'ABC'[k]}", fontsize=8, fontname="helv")
        _dashed(page, (70.0, y), (700.0, y))
    if scheme:
        # схема корпусов в углу: кружки 13,4 пт с марками другого корпуса, ряд и колонка с линиями
        for k in range(3):
            x = 600.0 + 40 * k
            page.draw_circle((x, 560.0), 6.7)
            page.insert_text((x - 4, 562.0), f"8/{k + 1}", fontsize=5, fontname="helv")
            _dashed(page, (x, 553.0), (x, 450.0))
        for k in range(2):
            y = 470.0 + 30 * k
            page.draw_circle((760.0, y), 6.7)
            page.insert_text((756.0, y + 2), f"8/{'AB'[k]}", fontsize=5, fontname="helv")
            _dashed(page, (580.0, y), (753.0, y))
    doc.save(str(path))
    doc.close()
    return path


def _labels(block: dict[str, object]) -> dict[tuple[str, str], float]:
    items = cast(list[dict[str, object]], block["items"])
    return {(str(i["label"]), str(i["orient"])): cast(float, i["pos_pt"]) for i in items}


def test_bubbles_split_into_one_segment_paths_are_found(tmp_path: Path) -> None:
    block = read_axes(_sheet(tmp_path / "a.pdf"), 0, P)
    got = _labels(block)
    assert block["status"] == "found"
    assert abs(got[("2/1", "vertical")] - 120.0) < 0.01
    assert abs(got[("2/5", "vertical")] - 560.0) < 0.01
    assert abs(got[("2/C", "horizontal")] - 400.0) < 0.01
    assert len(got) == 8
    assert abs(cast(float, block["diameter_pt"]) - D) < 0.2


def test_whole_path_bubbles_give_the_same_axes(tmp_path: Path) -> None:
    whole = _labels(read_axes(_sheet(tmp_path / "w.pdf", split=False), 0, P))
    split = _labels(read_axes(_sheet(tmp_path / "s.pdf"), 0, P))
    assert whole.keys() == split.keys()
    assert all(abs(whole[k] - split[k]) < 0.01 for k in whole)


def test_small_site_scheme_grid_is_not_added_to_plan_axes(tmp_path: Path) -> None:
    got = _labels(read_axes(_sheet(tmp_path / "k.pdf", scheme=True), 0, P))
    assert len(got) == 8
    assert not any(label.startswith("8/") for label, _ in got)
