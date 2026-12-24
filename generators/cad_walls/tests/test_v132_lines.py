"""cad_walls v1.32: участки кровли по линиям, когда заливок на листе нет (блок `roof`)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import cast

import pymupdf
import pytest

from cad_walls import roof_lines
from cad_walls.levels import Frame
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from cad_walls.roof import SlopeLabel
from tests import synth

# Кадр синтетики: 1 пт = 100 мм; парапет 200 мм — две линии в 2 пт друг от друга.
K = 100.0
FRAME = (0.0, 500.0, K)
TITLE = "Корпус 9. Секция 3. План кровли на отм. +99,300"

Obj = dict[str, object]
Rect = tuple[float, float, float, float]
Text = tuple[float, float, str]
Draw = Callable[[pymupdf.Shape], None]


def _write(page: pymupdf.Page, x: float, y: float, text: str) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append((x, y), text, font=synth.FONT, fontsize=8)
    tw.write_text(page)


def _stroke(shape: pymupdf.Shape, dashes: str | None = None) -> None:
    shape.finish(color=(0, 0, 0), fill=None, width=0.2, dashes=dashes, closePath=False)


def _double(shape: pymupdf.Shape, rect: Rect, gap: float = 2.0) -> None:
    """Двойной контур: `rect` — внутренняя грань, вторая линия снаружи на `gap`."""
    x0, y0, x1, y1 = rect
    shape.draw_rect(pymupdf.Rect(x0, y0, x1, y1))
    _stroke(shape)
    shape.draw_rect(pymupdf.Rect(x0 - gap, y0 - gap, x1 + gap, y1 + gap))
    _stroke(shape)


def _doc(
    tmp_path: Path,
    draw: Draw,
    texts: Sequence[Text],
    fills: Sequence[Rect] = (),
    rotation: int = 0,
    frame: tuple[float, float, float] = FRAME,
) -> Obj:
    """Страница 900×500: белые заливки, затем линии `draw`, надписи и заголовок кровли."""
    pdf = tmp_path / "roof.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    for rect in fills:
        shape.draw_rect(pymupdf.Rect(*rect))
        shape.finish(fill=(1, 1, 1), color=None)
    draw(shape)
    shape.commit()
    _write(page, 100, 480, TITLE)
    for x, y, text in texts:
        _write(page, x, y, text)
    page.set_rotation(rotation)
    doc.save(str(pdf))
    doc.close()
    dxf, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 200)
    dxf.saveas(str(tmp_path / "plan.dxf"))
    args = Args(
        dxf=tmp_path / "plan.dxf",
        params=None,
        out=tmp_path / "walls.json",
        pdf=pdf,
        page=0,
        frame=frame,
    )
    return cast(Obj, build(args).document["roof"])


def _areas(out: Obj) -> list[Obj]:
    return cast(list[Obj], out["areas"])


def _size(area: Obj) -> int:
    return cast(int, area["area_mm2"])


ROOF: Rect = (100, 100, 300, 250)
ROOF_MM2 = 20000 * 15000


def _plain_roof(shape: pymupdf.Shape) -> None:
    """Парапет из двух линий и одиночные диагонали уклона."""
    _double(shape, ROOF)
    for corner in ((100, 100), (300, 100), (100, 250), (300, 250)):
        shape.draw_line(corner, (200, 175))
        _stroke(shape)


def test_parapet_gives_area_by_inner_face(tmp_path: Path) -> None:
    texts = [(130.0, 150.0, "1,5%"), (130.0, 200.0, "+99,050"), (230.0, 200.0, "+99,300")]
    out = _doc(tmp_path, _plain_roof, texts)
    assert (out["status"], out["source"]) == ("ok", "lines")
    assert "по линиям" in str(out["message"]) and "проверки человеком" in str(out["message"])
    (area,) = _areas(out)
    assert _size(area) == out["area_mm2"] == pytest.approx(ROOF_MM2, rel=0.01)
    assert (area["id"], area["source"], area["evidence"]) == ("r1", "lines", "slope_label")
    assert (area["facets"], area["holes"], area["slopes_permille"]) == (0, [], [15])
    assert area["perimeter_mm"] == pytest.approx(70000, rel=0.01)
    assert (area["low_mm"], area["high_mm"]) == (99050, 99300)
    assert (out["slopes_total"], out["slopes_unplaced"], out["rejected"]) == (1, 0, [])


@pytest.mark.parametrize(("label", "is_roof"), [("4,9%", True), ("5%", False), ("18,0%", False)])
def test_open_ramp_is_not_a_roof(tmp_path: Path, label: str, is_roof: bool) -> None:
    out = _doc(tmp_path, _plain_roof, [(130.0, 150.0, label)])
    assert len(_areas(out)) == (1 if is_roof else 0)
    reasons = [r["reason"] for r in cast(list[Obj], out["rejected"])]
    assert reasons == ([] if is_roof else ["ramp"])
    assert (out["status"], out["slopes_unplaced"]) == ("ok" if is_roof else "missing", 0)


def test_hatch_with_double_contour_is_subtracted(tmp_path: Path) -> None:
    def draw(shape: pymupdf.Shape) -> None:
        _double(shape, ROOF)
        # люк: внешняя грань 30×30 пт = 3×3 м
        _double(shape, (152, 182, 178, 208))

    (area,) = _areas(_doc(tmp_path, draw, [(120, 130, "1,5%")]))
    assert _size(area) == pytest.approx(ROOF_MM2 - 3000**2, rel=0.01)
    assert len(cast(list[object], area["holes"])) == 1
    assert area["holes_perimeter_mm"] == pytest.approx(12000, rel=0.01)


def _corner_arc(radius: float, step: float) -> list[tuple[float, float]]:
    """Четверть окружности скруглённого угла с центром (500, 400): сверху -> вправо."""
    count = round(math.pi / 2 / step)
    return [
        (500 + radius * math.sin(math.pi / 2 * i / count),
         400 - radius * math.cos(math.pi / 2 * i / count))
        for i in range(count + 1)
    ]  # fmt: skip


def test_rounded_corner_of_short_segments_does_not_leak(tmp_path: Path) -> None:
    # 10 мм/пт: страница 9×5 м, скругление R = 3 м отрезками по 170 мм (17 пт)
    k, inner, outer = 10.0, 300.0, 320.0
    step = 17.0 / inner

    def draw(shape: pymupdf.Shape) -> None:
        for radius, gap in ((inner, 0.0), (outer, outer - inner)):
            arc = _corner_arc(radius, step)
            left, top, bottom = 100 - gap, 100 - gap, 400 + gap
            path = [*arc, (500 + radius, bottom), (left, bottom), (left, top), arc[0]]
            for a, b in pairwise(path):
                shape.draw_line(a, b)
            _stroke(shape)

    out = _doc(tmp_path, draw, [(200, 250, "1,5%")], frame=(0.0, 500.0, k))
    assert out["status"] == "ok"
    (area,) = _areas(out)
    exact = (400 * 300 + math.pi * inner**2 / 4) * k**2
    assert _size(area) == pytest.approx(exact, rel=0.01)


def test_wide_gap_in_parapet_leaves_label_unplaced(tmp_path: Path) -> None:
    def draw(shape: pymupdf.Shape) -> None:
        # разрыв 20 пт = 2 м в верхней стороне обеих линий
        for d in (0.0, 2.0):
            path = [
                (190, 100 - d),
                (100 - d, 100 - d),
                (100 - d, 250 + d),
                (300 + d, 250 + d),
                (300 + d, 100 - d),
                (210, 100 - d),
            ]
            for a, b in pairwise(path):
                shape.draw_line(a, b)
            _stroke(shape)

    out = _doc(tmp_path, draw, [(130, 150, "1,5%")])
    assert (out["status"], out["source"], out["areas"]) == ("missing", None, [])
    assert (out["slopes_total"], out["slopes_unplaced"]) == (1, 1)


def test_dashed_lines_are_not_barriers(tmp_path: Path) -> None:
    def draw(shape: pymupdf.Shape) -> None:
        for d in (0.0, 2.0):
            shape.draw_rect(pymupdf.Rect(100 - d, 100 - d, 300 + d, 250 + d))
            _stroke(shape, dashes="[3 2] 0")

    out = _doc(tmp_path, draw, [(130, 150, "1,5%")])
    assert (out["status"], out["areas"], out["slopes_unplaced"]) == ("missing", [], 1)


def test_single_contour_is_not_a_barrier(tmp_path: Path) -> None:
    def draw(shape: pymupdf.Shape) -> None:
        shape.draw_rect(pymupdf.Rect(*ROOF))
        _stroke(shape)

    out = _doc(tmp_path, draw, [(130, 150, "1,5%")])
    assert (out["areas"], out["slopes_unplaced"]) == ([], 1)


def test_fills_give_the_same_areas_with_and_without_lines(tmp_path: Path) -> None:
    fills = [(100.0, 100.0, 200.0, 250.0), (200.0, 100.0, 300.0, 250.0)]
    texts = [(130.0, 150.0, "1,5%"), (230.0, 150.0, "2%")]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = _doc(tmp_path / "a", lambda shape: None, texts, fills)
    lined = _doc(tmp_path / "b", _plain_roof, texts, fills)
    assert plain["source"] == "facets"
    assert json.dumps(lined) == json.dumps(plain)


def test_mixed_sheet(tmp_path: Path) -> None:
    fills = [(500.0, 100.0, 600.0, 250.0)]
    texts = [(130.0, 150.0, "1,5%"), (530.0, 150.0, "2%")]
    (tmp_path / "a").mkdir()
    out = _doc(tmp_path, _plain_roof, texts, fills)
    assert (out["status"], out["source"], out["slopes_unplaced"]) == ("ok", "mixed", 0)
    first, second = _areas(out)
    # участок по заливкам не меняется оттого, что рядом построен участок по линиям
    (alone,) = _areas(_doc(tmp_path / "a", lambda shape: None, texts, fills))
    assert json.dumps(first) == json.dumps(alone)
    # участок по заливкам идёт первым, хотя он меньше
    assert (first["id"], first["source"], _size(first)) == ("r1", "facets", 10000 * 15000)
    assert (second["id"], second["source"], second["facets"]) == ("r2", "lines", 0)
    assert _size(second) == pytest.approx(ROOF_MM2, rel=0.01)
    assert out["area_mm2"] == _size(first) + _size(second)


def test_lines_are_not_used_when_fills_cover_most_labels(tmp_path: Path) -> None:
    """Большинство подписей на заливках: остаток по линиям не достраивается, но виден в отчёте."""
    fills = [(500.0, 100.0, 600.0, 250.0)]
    texts = [(130.0, 150.0, "1,5%"), (530.0, 130.0, "2%"), (530.0, 200.0, "2%")]
    out = _doc(tmp_path, _plain_roof, texts, fills)
    assert (out["status"], out["source"], out["slopes_unplaced"]) == ("partial", "facets", 1)
    (area,) = _areas(out)
    assert (area["source"], _size(area)) == ("facets", 10000 * 15000)


def test_fill_is_subtracted_from_line_area(tmp_path: Path) -> None:
    # заливка заходит под участок по линиям меньше чем половиной своей площади
    out = _doc(
        tmp_path,
        lambda shape: _double(shape, ROOF),
        [(130, 150, "1,5%"), (350, 150, "2%")],
        fills=[(260, 100, 400, 250)],
    )
    assert (out["status"], out["source"]) == ("ok", "mixed")
    first, second = _areas(out)
    assert (first["source"], _size(first)) == ("facets", 14000 * 15000)
    assert second["source"] == "lines"
    assert _size(second) == pytest.approx(16000 * 15000, rel=0.01)


def test_line_area_covering_a_filled_area_is_a_leak(tmp_path: Path) -> None:
    out = _doc(
        tmp_path,
        lambda shape: _double(shape, ROOF),
        [(130, 130, "1,5%"), (260, 200, "2%")],
        fills=[(110, 110, 180, 180)],
    )
    assert (out["status"], out["source"]) == ("partial", "facets")
    (area,) = _areas(out)
    assert (area["source"], _size(area)) == ("facets", 7000 * 7000)
    assert out["slopes_unplaced"] == 1


def test_rotated_page_gives_same_line_area(tmp_path: Path) -> None:
    texts = [(130.0, 150.0, "1,5%")]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = _doc(tmp_path / "a", _plain_roof, texts)
    # отображаемая страница 500×900: начало кадра — её левый нижний угол
    turned = _doc(tmp_path / "b", _plain_roof, texts, rotation=90, frame=(0.0, 900.0, K))
    assert turned["status"] == plain["status"] == "ok"
    assert [_size(a) for a in _areas(turned)] == [_size(a) for a in _areas(plain)]


def test_stroke_order_does_not_change_areas() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    _plain_roof(shape)
    _double(shape, (500, 100, 600, 200))
    shape.commit()
    params = load_params(None)
    strokes = roof_lines.read_strokes(page, None, params)
    doc.close()
    slopes = [SlopeLabel("1%", 10, 130.0, 150.0), SlopeLabel("2%", 20, 550.0, 150.0)]
    frame, bounds = Frame(*FRAME), (0.0, 0.0, 900.0, 500.0)
    forward = roof_lines.line_areas(strokes, slopes, frame, bounds, params)
    backward = roof_lines.line_areas(strokes[::-1], slopes[::-1], frame, bounds, params)
    assert len(forward) == 2
    assert [a.wkb for a in forward] == [a.wkb for a in backward]


def test_closing_side_of_polyline_and_duplicates_are_read() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    for _ in range(2):
        shape.draw_polyline([(100, 100), (300, 100), (300, 250)])
        shape.finish(color=(0, 0, 0), closePath=True)
    shape.commit()
    strokes = roof_lines.read_strokes(page, None, load_params(None))
    doc.close()
    assert strokes.tolist() == [
        [100.0, 100.0, 300.0, 100.0],
        [100.0, 100.0, 300.0, 250.0],
        [300.0, 100.0, 300.0, 250.0],
    ]
