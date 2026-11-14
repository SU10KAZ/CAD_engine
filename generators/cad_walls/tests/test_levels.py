"""Уровни плиты листа v1.15: знаки отметок, заголовки кровель, участки между стенами и скаты."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pymupdf
import pytest
from shapely.geometry import Polygon, box

from cad_walls import levels
from cad_walls.constructions import Construction
from cad_walls.heights import resolve_heights
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from cad_walls.slab import SlabData
from tests import synth

P = load_params(None)
# Кадр синтетики: страница 900×500 пт, 1 пт = 100 мм, начало DXF в левом нижнем углу.
FRAME = levels.Frame(0.0, 500.0, 100.0)
Obj = dict[str, object]


def _pt(x_mm: float, y_mm: float) -> tuple[float, float]:
    return x_mm / FRAME.k + FRAME.ox, FRAME.oy - y_mm / FRAME.k


def _mark(text: str, x_mm: float, y_mm: float) -> levels.PlanMark:
    parsed = levels.parse_mark(text, 180450, P)
    assert parsed is not None
    x, y = _pt(x_mm, y_mm)
    return levels.PlanMark(text, parsed[0], parsed[1], x, y)


def _wall(cid: str, poly: Polygon) -> Construction:
    return Construction(
        id=cid,
        kind="masonry",
        family="masonry",
        polygon=poly,
        axis=[[(0.0, 0.0), (1.0, 0.0)]],
        thickness_measured=200.0,
        thickness_nominal=200.0,
        length_axis=1.0,
    )


def _slab(shell: Polygon | None) -> SlabData:
    return SlabData(shell, [], 0.0, [])


def _zones(out: Obj) -> list[Obj]:
    return cast(list[Obj], out["zones"])


def _area(zones: list[Obj]) -> float:
    return sum(float(cast(int, z["area_mm2"])) for z in zones)


def _write(page: pymupdf.Page, x: float, y: float, text: str) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append((x, y), text, font=synth.FONT, fontsize=8)
    tw.write_text(page)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("+2,350", (2350, False)),
        ("-5.250", (-5250, False)),
        ("+0,000", (0, False)),
        ("+100,750", (100750, False)),
        ("182,100", (1650, True)),
        ("+179,203", (-1247, True)),
        ("+1.050.", (1050, False)),
    ],
)
def test_parse_mark(text: str, expected: tuple[int, bool]) -> None:
    assert levels.parse_mark(text, 180450, P) == expected


@pytest.mark.parametrize("text", ["114,27", "0,000=180,450", "+2,35", "отм. +2,350", "1-1-1"])
def test_not_a_mark(text: str) -> None:
    assert levels.parse_mark(text, 180450, P) is None


def test_abs_zero_from_stamp() -> None:
    assert levels.abs_zero_mm("штамп 0,000=180,450 лист", P) == 180450
    assert levels.abs_zero_mm("0,000=180.45", P) == 180450
    assert levels.abs_zero_mm("без нуля", P) is None


def test_read_marks_relative_absolute_pair_is_one_mark(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    _write(page, 100, 100, "+2,350")
    _write(page, 300, 100, "+1,650")
    _write(page, 300, 108, "182,100")
    _write(page, 700, 480, "0,000=180,450")
    marks, zero = levels.read_marks(page, P, None)
    doc.close()
    assert zero == 180450
    assert sorted((m.value_mm, m.absolute) for m in marks) == [(1650, False), (2350, False)]


def test_marks_outside_view_zone_are_ignored(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    _write(page, 100, 100, "+2,350")
    _write(page, 800, 100, "+9,999")
    marks, _ = levels.read_marks(page, P, (0.0, 0.0, 400.0, 500.0))
    doc.close()
    assert [m.value_mm for m in marks] == [2350]


def test_rooms_on_different_levels_split_by_wall() -> None:
    """Первый этаж: помещения по разные стороны стены на +1,250 и +2,550, парапет — верх стены."""
    wall = _wall("w1", box(9900, 0, 10100, 10000))
    marks = [
        _mark("+1,250", 5000, 5000),
        _mark("+2,550", 15000, 5000),
        _mark("+3,500", 10400, 2000),
    ]
    out = levels.build_levels(
        _slab(box(0, 0, 20000, 10000)), [wall], [], marks, [], None, FRAME, 1250, 100, P
    )
    zones = _zones(out)
    assert out["status"] == "found"
    assert sorted((z["mark_mm"], z["source"]) for z in zones) == [
        (1250, "marks"),
        (2550, "marks"),
    ]
    assert _area(zones) == pytest.approx(200e6, rel=1e-3)
    high = next(z for z in zones if z["mark_mm"] == 2550)
    assert high["slab_top_mm"] == 2450
    assert out["construction_tops"] == [{"id": "w1", "top_mm": 3500, "marks": 1}]
    uses = sorted(cast(str, m["use"]) for m in cast(list[Obj], out["marks"]))
    assert uses == ["construction", "surface", "surface"]


def test_one_face_with_two_levels_splits_by_mark_reach() -> None:
    marks = [
        _mark("+1,250", 3000, 5000),
        _mark("+1,250", 7000, 5000),
        _mark("+2,550", 26000, 5000),
    ]
    out = levels.build_levels(
        _slab(box(0, 0, 30000, 10000)), [], [], marks, [], None, FRAME, None, 0, P
    )
    zones = _zones(out)
    by_level = {cast(int, z["mark_mm"]): float(cast(int, z["area_mm2"])) for z in zones}
    assert set(by_level) == {1250, 2550}
    assert by_level[2550] < by_level[1250]
    assert _area(zones) == pytest.approx(300e6, rel=1e-3)
    assert (out["base_mm"], out["base_source"]) == (1250, "marks")


def test_face_without_marks_takes_title_level() -> None:
    wall = _wall("w1", box(9900, 0, 10100, 10000))
    out = levels.build_levels(
        _slab(box(0, 0, 20000, 10000)),
        [wall],
        [],
        [_mark("+2,550", 15000, 5000)],
        [],
        None,
        FRAME,
        1250,
        0,
        P,
    )
    zones = _zones(out)
    assert sorted((z["mark_mm"], z["source"]) for z in zones) == [(1250, "base"), (2550, "marks")]


def test_without_frame_levels_are_title_only() -> None:
    out = levels.build_levels(_slab(box(0, 0, 10, 10)), [], [], [], [], None, None, 99300, 0, P)
    assert (out["status"], out["base_mm"], out["base_source"]) == ("title_only", 99300, "title")
    assert out["zones"] == []


def _roof_page(path: Path) -> Path:
    """Кровля: скат белой заливкой, полоса парапета, подложка надписи и знаки отметок."""
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(100, 100, 300, 250))
    shape.finish(fill=(1, 1, 1), color=None)
    shape.draw_rect(pymupdf.Rect(100, 260, 300, 263))
    shape.finish(fill=(1, 1, 1), color=None)
    shape.draw_rect(pymupdf.Rect(500, 100, 530, 110))
    shape.finish(fill=(1, 1, 1), color=None)
    shape.commit()
    _write(page, 150, 150, "+99,050")
    _write(page, 250, 220, "+99,300")
    _write(page, 200, 120, "+100,750")
    _write(page, 502, 108, "Тип 1")
    doc.save(str(path))
    doc.close()
    return path


def test_roof_facet_is_one_sloped_surface(tmp_path: Path) -> None:
    pdf = pymupdf.open(str(_roof_page(tmp_path / "roof.pdf")))
    page = pdf[0]
    facets = levels.read_facets(page, None, P)
    marks, _ = levels.read_marks(page, P, None)
    pdf.close()
    assert len(facets) == 1
    assert facets[0].area == pytest.approx(200 * 150, rel=1e-3)
    out = levels.build_levels(_slab(None), [], [], marks, facets, None, FRAME, 99300, 0, P)
    zones = _zones(out)
    assert [(z["mark_mm"], z["max_mm"], z["source"]) for z in zones] == [(99050, 99300, "marks")]
    assert _area(zones) == pytest.approx(200 * 150 * FRAME.k**2, rel=1e-3)
    uses = {cast(str, m["text"]): m["use"] for m in cast(list[Obj], out["marks"])}
    assert uses == {"+99,050": "surface", "+99,300": "surface", "+100,750": "above"}
    assert out["facets"] == 1


def test_later_white_fill_hides_earlier_one(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(100, 100, 300, 300))
    shape.finish(fill=(1, 1, 1), color=None)
    shape.draw_rect(pymupdf.Rect(200, 100, 300, 300))
    shape.finish(fill=(1, 1, 1), color=None)
    shape.commit()
    facets = levels.read_facets(page, None, P)
    doc.close()
    assert sorted(round(f.area) for f in facets) == [20000, 20000]


def test_roof_title_gives_elevation_corps_and_basis(tmp_path: Path) -> None:
    pdf = synth.make_pdf(tmp_path / "r.pdf", ["Корпус 9. Секция 3. План кровли на отм. +99,300"])
    h = resolve_heights(pdf, 0, P)
    title = cast(Obj, h["title"])
    assert (title["kind"], title["corps"], title["section"]) == ("roof", "9", "3")
    assert (h["floor_elevation_mm"], h["elevation_status"]) == (99300, "observed")
    assert h["floor_elevation_basis"] == "roof_top"
    assert h["slab_top_elevation_mm"] == 99300 - P.count("roof_build_up_mm")
    assert h["floor_height_mm"] is None


def test_first_floor_with_two_marks_takes_lower(tmp_path: Path) -> None:
    pdf = synth.make_pdf(tmp_path / "f.pdf", ["Секции 1-6. План 1 этажа на отм. +1.250 - +2,550"])
    h = resolve_heights(pdf, 0, P)
    title = cast(Obj, h["title"])
    assert (title["kind"], title["marks_mm"], title["section"]) == ("floor", [1250, 2550], "1-6")
    assert h["floor_elevation_mm"] == 1250
    assert h["floor_elevation_basis"] == "clean_floor"
    assert "нижняя из отметок заголовка" in str(h["evidence"])


def test_roof_exit_title(tmp_path: Path) -> None:
    pdf = synth.make_pdf(tmp_path / "e.pdf", ["Секция 17. План входа на кровлю на отм. +98,550"])
    h = resolve_heights(pdf, 0, P)
    assert cast(Obj, h["title"])["kind"] == "roof_exit"
    assert h["floor_elevation_mm"] == 98550


def test_levels_in_walls_document(tmp_path: Path) -> None:
    """Сквозной прогон: стены DXF, знаки PDF и кадр вида дают два уровня в walls.json."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 200)
    synth.add_rect(msp, synth.MASONRY, 0, 9800, 20000, 10000)
    synth.add_rect(msp, synth.MASONRY, 0, 0, 200, 10000)
    synth.add_rect(msp, synth.MASONRY, 19800, 0, 20000, 10000)
    synth.add_rect(msp, synth.MASONRY, 9900, 0, 10100, 10000)
    dxf = tmp_path / "plan.dxf"
    doc.saveas(str(dxf))
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=900, height=500)
    _write(page, 100, 50, "Секции 1-6. План 1 этажа на отм. +1.250 - +2,550")
    for text, (x_mm, y_mm) in (("+1,250", (5000, 5000)), ("+2,550", (15000, 5000))):
        x, y = _pt(x_mm, y_mm)
        _write(page, x - 10, y + 3, text)
    pdf = tmp_path / "plan.pdf"
    pdf_doc.save(str(pdf))
    pdf_doc.close()
    out = build(
        Args(
            dxf=dxf,
            params=None,
            out=tmp_path / "walls.json",
            pdf=pdf,
            page=0,
            frame=(FRAME.ox, FRAME.oy, FRAME.k),
        )
    ).document
    lv = cast(Obj, out["levels"])
    assert lv["status"] == "found"
    marks = sorted({cast(int, z["mark_mm"]) for z in _zones(lv) if z["source"] == "marks"})
    assert marks == [1250, 2550]
    assert cast(Obj, out["heights"])["floor_elevation_mm"] == 1250
