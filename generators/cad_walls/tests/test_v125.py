"""cad_walls v1.25: кружок с выносом оси; схема расположения корпусов в углу листа (объект 346)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pymupdf

from cad_walls.axes import read_axes
from cad_walls.params import load_params

P = load_params(None)
D = 22.7


def _split_ring(page: pymupdf.Page, cx: float, cy: float, d: float, stub: float = 0.0) -> None:
    """Кружок из 24 отдельных отрезков; `stub` - вынос оси от нижней вершины (одиночный отрезок)."""
    n = 24
    pts = [
        (cx + d / 2 * math.cos(2 * math.pi * k / n), cy + d / 2 * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]
    for k in range(n):
        page.draw_line(pts[k], pts[(k + 1) % n])
    if stub:
        bottom = pts[6]  # угол 90° - нижняя вершина в системе страницы (ось Y вниз)
        page.draw_line(bottom, (bottom[0], bottom[1] + stub))


def _dashed(page: pymupdf.Page, a: tuple[float, float], b: tuple[float, float]) -> None:
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    s = 0.0
    while s < length:
        e = min(s + 20.0, length)
        page.draw_line((a[0] + ux * s, a[1] + uy * s), (a[0] + ux * e, a[1] + uy * e))
        s = e + 4.0


def _labels(block: dict[str, object]) -> dict[tuple[str, str], float]:
    items = cast(list[dict[str, object]], block.get("items") or [])
    return {(str(i["label"]), str(i["orient"])): cast(float, i.get("pos_pt", 0.0)) for i in items}


def test_split_bubbles_with_axis_stub_are_found(tmp_path: Path) -> None:
    """Объект 346, корпуса 1 и 5: к вершине кружка из отрезков примыкает вынос оси 12-17 пт."""
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=600)
    for k in range(5):
        x = 120.0 + 110 * k
        _split_ring(page, x, 100.0, D, stub=14.0)
        page.insert_text((x - 6, 103.0), f"5/{k + 1}", fontsize=8, fontname="helv")
        _dashed(page, (x, 130.0), (x, 560.0))
    for k, y in enumerate((200.0, 330.0, 460.0)):
        _split_ring(page, 50.0, y, D, stub=14.0)
        page.insert_text((44.0, y + 3), f"5/{'ABC'[k]}", fontsize=8, fontname="helv")
        _dashed(page, (70.0, y), (700.0, y))
    path = tmp_path / "stub.pdf"
    doc.save(str(path))
    doc.close()
    got = _labels(read_axes(path, 0, P))
    assert len([k for k in got if k[1] == "vertical"]) == 5
    assert len([k for k in got if k[1] == "horizontal"]) == 3
    assert abs(got[("5/1", "vertical")] - 120.0) < 0.01


def test_corps_layout_scheme_in_the_corner_is_not_taken_as_plan_axes(tmp_path: Path) -> None:
    """Схема расположения корпусов: мелкие кружки марок пяти и больше корпусов в малом квадрате."""
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=600)
    for k in range(6):
        x = 600.0 + 25 * k
        page.draw_circle((x, 560.0), 6.7)
        page.insert_text((x - 4, 562.0), f"{k + 1}/1", fontsize=5, fontname="helv")
        _dashed(page, (x, 553.0), (x, 440.0))
    for k in range(3):
        y = 460.0 + 30 * k
        page.draw_circle((770.0, y), 6.7)
        page.insert_text((766.0, y + 2), f"{k + 1}/{'АБВ'[k]}", fontsize=5, fontname="helv")
        _dashed(page, (590.0, y), (763.0, y))
    path = tmp_path / "scheme.pdf"
    doc.save(str(path))
    doc.close()
    got = _labels(read_axes(path, 0, P))
    assert not got, got
