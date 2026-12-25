"""cad_walls v1.33: кровля по всей странице при единственном виде (`--sole-view`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pymupdf
import pytest
from shapely.errors import GEOSException

from cad_walls import roof
from cad_walls.cli import main
from cad_walls.pipeline import Args, build
from tests import synth

# Кадр синтетики: страница 900×500 пт, 1 пт = 100 мм; вид — левая часть страницы.
FRAME = (0.0, 500.0, 100.0)
ZONE = (50.0, 50.0, 450.0, 480.0)
TITLE_ROOF = "Корпус 9. Секция 3. План кровли на отм. +99,300"
TITLE_FLOOR = "Секции 1-6. План 1 этажа на отм. +1.250"
OUTSIDE = "подписей уклона вне рамки вида: 1"

Obj = dict[str, object]
Rect = tuple[float, float, float, float]


def _write(page: pymupdf.Page, x: float, y: float, text: str) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append((x, y), text, font=synth.FONT, fontsize=8)
    tw.write_text(page)


def _pdf(tmp_path: Path, title: str = TITLE_ROOF, lines: bool = False) -> Path:
    """Участок 20×15 м в виде и участок 10×8 м правее вида, у каждого подпись и знак отметки.

    `lines` — участки не залиты, а обведены парапетом: двойной линией через 2 пт.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=900, height=500)
    shape = page.new_shape()
    for x0, y0, x1, y1 in ((100, 100, 300, 250), (600, 100, 700, 180)):
        if lines:
            for d in (0, 2):
                shape.draw_rect(pymupdf.Rect(x0 - d, y0 - d, x1 + d, y1 + d))
                shape.finish(color=(0, 0, 0), fill=None, width=0.2)
        else:
            shape.draw_rect(pymupdf.Rect(x0, y0, x1, y1))
            shape.finish(fill=(1, 1, 1), color=None)
    shape.commit()
    _write(page, 100, 450, title)
    for x, y, text in (
        (130, 150, "1,5%"),
        (130, 200, "+99,300"),
        (630, 130, "2,0%"),
        (630, 160, "+95,100"),
    ):
        _write(page, x, y, text)
    path = tmp_path / "plan.pdf"
    doc.save(str(path))
    doc.close()
    return path


def _dxf(tmp_path: Path) -> Path:
    """Стены по контуру обоих участков: у блока `levels` есть плита под знаками.

    Файл пишется один раз на тест: повторная запись меняет его sha256 в walls.json.
    """
    path = tmp_path / "plan.dxf"
    if path.exists():
        return path
    doc, msp = synth.new_doc()
    for x0, y0, x1, y1 in ((10000, 25000, 30000, 40000), (60000, 32000, 70000, 40000)):
        synth.add_rect(msp, synth.MASONRY, x0, y0, x1, y0 + 200)
        synth.add_rect(msp, synth.MASONRY, x0, y1 - 200, x1, y1)
        synth.add_rect(msp, synth.MASONRY, x0, y0 + 200, x0 + 200, y1 - 200)
        synth.add_rect(msp, synth.MASONRY, x1 - 200, y0 + 200, x1, y1 - 200)
    doc.saveas(str(path))
    return path


def _build(
    tmp_path: Path,
    pdf: Path,
    *,
    sole_view: bool,
    zone: Rect | None = ZONE,
    frame: tuple[float, float, float] | None = FRAME,
) -> Obj:
    args = Args(
        dxf=_dxf(tmp_path),
        params=None,
        out=tmp_path / "walls.json",
        pdf=pdf,
        page=0,
        view_zone=zone,
        frame=frame,
        sole_view=sole_view,
    )
    return build(args).document


def _roof(document: Obj) -> Obj:
    return cast(Obj, document["roof"])


def _areas_m2(out: Obj) -> list[int]:
    return [round(cast(int, a["area_mm2"]) / 1e6) for a in cast(list[Obj], out["areas"])]


@pytest.mark.parametrize("lines", [False, True])
def test_area_outside_view_is_found_only_with_sole_view(tmp_path: Path, lines: bool) -> None:
    pdf = _pdf(tmp_path, lines=lines)
    part = _roof(_build(tmp_path, pdf, sole_view=False))
    assert (_areas_m2(part), part["slopes_total"]) == ([300], 1)
    full = _roof(_build(tmp_path, pdf, sole_view=True))
    assert (_areas_m2(full), full["slopes_total"]) == ([300, 80], 2)
    assert full["source"] == ("lines" if lines else "facets")
    # знак отметки участка за рамкой вида тоже прочитан
    assert [a["low_mm"] for a in cast(list[Obj], full["areas"])] == [99300, 95100]


def test_labels_outside_view_are_counted_without_sole_view(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path)
    part = _roof(_build(tmp_path, pdf, sole_view=False))
    assert (part["status"], part["slopes_outside_view"]) == ("ok", 1)
    assert OUTSIDE in str(part["message"])
    full = _roof(_build(tmp_path, pdf, sole_view=True))
    whole = _roof(_build(tmp_path, pdf, sole_view=False, zone=None))
    for out in (full, whole):
        assert (out["status"], out["slopes_outside_view"]) == ("ok", 0)
        assert "вне рамки вида" not in str(out["message"])
    assert full == whole


def test_not_roof_sheet_has_zero_outside_labels(tmp_path: Path) -> None:
    out = _roof(_build(tmp_path, _pdf(tmp_path, title=TITLE_FLOOR), sole_view=False))
    assert (out["status"], out["slopes_outside_view"]) == ("not_roof", 0)


def test_outside_labels_are_reported_when_roof_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> Obj:
        raise GEOSException("сбой")

    pdf = _pdf(tmp_path)
    no_frame = _roof(_build(tmp_path, pdf, sole_view=False, frame=None))
    monkeypatch.setattr(roof, "build_roof", broken)
    failed = _roof(_build(tmp_path, pdf, sole_view=False))
    for out in (no_frame, failed):
        assert (out["status"], out["slopes_outside_view"]) == ("missing", 1)
        assert OUTSIDE in str(out["message"])


def test_only_roof_depends_on_sole_view(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path)
    part = _build(tmp_path, pdf, sole_view=False)
    full = _build(tmp_path, pdf, sole_view=True)
    # проверка не пустая: на всей странице блок уровней другой
    assert _build(tmp_path, pdf, sole_view=False, zone=None)["levels"] != part["levels"]
    assert part.pop("roof") != full.pop("roof")
    assert json.dumps(full, ensure_ascii=False) == json.dumps(part, ensure_ascii=False)


def test_cli_passes_sole_view(tmp_path: Path) -> None:
    out = tmp_path / "walls.json"
    argv = ["--dxf", str(_dxf(tmp_path)), "--pdf", str(_pdf(tmp_path)), "--page", "0"]
    argv += ["--out", str(out), "--view-zone=50,50,450,480", "--frame=0,500,100"]
    found: list[list[int]] = []
    for extra in ([], ["--sole-view"]):
        assert main([*argv, *extra]) == 0
        found.append(_areas_m2(_roof(json.loads(out.read_text(encoding="utf-8")))))
    assert found == [[300], [300, 80]]
