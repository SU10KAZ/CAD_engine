"""Лист с /Rotate: вершины и подписи PDF приводятся к отображаемому виду, как DXF и калибровка."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from shapely.geometry import Polygon

from cad_mep import frame as frame_mod
from cad_mep import pdfsrc
from cad_mep.errors import MepError
from cad_mep.params import load_params
from cad_mep.zones import ZoneArgs, extract_zones
from tests import synth


def _rotated_pdf(src: Path, dst: Path, rotation: int) -> None:
    """Тот же лист, но содержимое лежит повёрнутым, а на экране вид прежний (/Rotate = rotation)."""
    doc = pymupdf.open(str(src))
    first = doc[0]
    w, h = float(first.rect.width), float(first.rect.height)
    out = pymupdf.open()
    size = (h, w) if rotation in (90, 270) else (w, h)
    page = out.new_page(width=size[0], height=size[1])
    page.show_pdf_page(page.rect, doc, 0, rotate=rotation)
    page.set_rotation(rotation)
    out.save(str(dst))
    out.close()
    doc.close()


def _unique(verts: np.ndarray) -> set[tuple[float, float]]:
    return {(round(float(x), 1), round(float(y), 1)) for x, y in verts}


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    floor, _ = synth.build_zones_floor()
    return synth.write_inputs(floor, tmp_path_factory.mktemp("rot_base"))


def _zones(files: dict[str, Path], pdf: Path, out: Path) -> dict[str, list[list[float]]]:
    args = ZoneArgs(pdf, 0, files["dxf"], files["scale"], files["preview"], None, out)
    raw = extract_zones(args)["zones"]
    assert isinstance(raw, list)
    return {str(z["room_mark"]): z["points"] for z in raw}


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_page_data_is_in_displayed_frame(
    base: dict[str, Path], tmp_path: Path, rotation: int
) -> None:
    pdf = tmp_path / "r.pdf"
    _rotated_pdf(base["pdf"], pdf, rotation)
    params = load_params(None)
    plain = pdfsrc.read_page(base["pdf"], 0, params)
    turned = pdfsrc.read_page(pdf, 0, params)
    assert (turned.width, turned.height) == (plain.width, plain.height)
    assert _unique(plain.vertices) == _unique(turned.vertices)
    assert {(w.text, round(w.x0), round(w.y0)) for w in plain.words} == {
        (w.text, round(w.x0), round(w.y0)) for w in turned.words
    }
    assert len(turned.wall_fills) == len(plain.wall_fills)


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_zones_on_rotated_page_equal_unrotated(
    base: dict[str, Path], tmp_path: Path, rotation: int
) -> None:
    pdf = tmp_path / "r.pdf"
    _rotated_pdf(base["pdf"], pdf, rotation)
    expected = _zones(base, base["pdf"], tmp_path / "a.json")
    got = _zones(base, pdf, tmp_path / "b.json")
    assert sorted(got) == sorted(expected) and expected
    for mark, ring in expected.items():
        a, b = Polygon(ring), Polygon(got[mark])
        assert a.symmetric_difference(b).area <= 0.005 * a.area  # растр: вершины чуть смещаются


def test_rotated_vertices_without_display_matrix_do_not_match(
    base: dict[str, Path], tmp_path: Path
) -> None:
    """Регрессия: вершины до поворота дают frame_mismatch, в отображаемом виде — привязку."""
    from cad_mep import dxfin

    pdf = tmp_path / "r.pdf"
    _rotated_pdf(base["pdf"], pdf, 90)
    params = load_params(None)
    doc = pymupdf.open(str(pdf))
    page = doc[0]
    raw = np.array(
        [
            (p.x, p.y)
            for dr in page.get_drawings()
            for it in dr["items"]
            if it[0] == "re"
            for p in (it[1].tl, it[1].br)
        ],
        dtype=np.float64,
    )
    doc.close()
    tie, _ = dxfin.wall_points(dxfin.read_dxf(base["dxf"]), params)
    scale = float(json.loads(base["scale"].read_text(encoding="utf-8"))["scale_used_for_geometry"])
    with pytest.raises(MepError):
        frame_mod.find_frame(raw, tie, scale, params)
    shown = pdfsrc.read_page(pdf, 0, params).vertices
    _, stats = frame_mod.find_frame(shown, tie, scale, params)
    assert stats.share_under_limit >= params.num("tie_min_share")


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_gray_rects_on_rotated_page_in_displayed_frame(tmp_path: Path, rotation: int) -> None:
    """Серые рамки приборов (А4) на листе с /Rotate — в отображаемом виде, как остальное."""
    src = tmp_path / "plain.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    page.draw_rect(pymupdf.Rect(100, 50, 130, 90), color=(0.5, 0.5, 0.5), width=1)
    page.draw_rect(pymupdf.Rect(300, 200, 340, 220), color=(0.5, 0.5, 0.5), width=1)
    doc.save(str(src))
    doc.close()
    pdf = tmp_path / "r.pdf"
    _rotated_pdf(src, pdf, rotation)
    zone = (0.0, 0.0, 600.0, 400.0)
    plain = pdfsrc.read_gray_rects(src, 0, zone, (0.5,), 0.05)
    turned = pdfsrc.read_gray_rects(pdf, 0, zone, (0.5,), 0.05)
    assert len(plain) == 2

    def key(a: np.ndarray) -> list[tuple[float, ...]]:
        return sorted(tuple(round(float(v)) for v in row) for row in a)

    assert key(plain) == key(turned)
