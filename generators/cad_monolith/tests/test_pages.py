"""Полистовой разбор на синтетических листах: классы, площади, масштаб, листы без масштаба."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest

from cad_monolith.params import load_params
from cad_monolith.pipeline import extract_pages
from tests import synth


def _run(pdf: Path, tmp_path: Path, with_scale: bool = True, page: int = 1) -> dict[str, Any]:
    files = {page: synth.scale_file(tmp_path / "scale.json")} if with_scale else {}
    data = extract_pages(pdf, [page], files, None)
    pages = data["pages"]
    assert isinstance(pages, list) and len(pages) == 1
    rec: dict[str, Any] = pages[0]
    return rec


def _by_class(rec: dict[str, Any], cls: str) -> list[dict[str, Any]]:
    return [e for e in rec["elements"] if e["class"] == cls]


def test_hatch_wall_and_column(tmp_path: Path) -> None:
    rec = _run(synth.vertical_hatch_pdf(tmp_path / "v.pdf"), tmp_path)
    assert rec["status"] == "ok" and rec["sheet"] == {
        "kind": "vertical",
        "mode": "hatch",
        "title": synth.TITLE_VERTICAL,
        "title_elevations": [{"text": "+3.000", "value_m": 3.0}],
    }
    assert rec["scale"]["status"] == "confirmed"
    walls, columns = _by_class(rec, "wall"), _by_class(rec, "column")
    assert len(walls) == 2 and len(columns) == 1
    wall_area = 0.3 * 3.5
    assert sum(w["area_m2"] for w in walls) == pytest.approx(2 * wall_area, rel=0.01)
    assert columns[0]["area_m2"] == pytest.approx(0.4 * 0.4, rel=0.02)
    assert walls[0]["details"]["thickness_nominal_mm"] == 300
    assert "polygons_mm" in walls[0]
    # оси: цифры и буквы, начало — первая цифровая и первая буквенная ось
    assert set(rec["axes"]["x_pt"]) == {str(n) for n in range(1, 9)}
    assert rec["axes"]["origin"] == {"x_axis": "1", "y_axis": "А"}
    assert rec["axes"]["x_mm"]["1"] == 0.0 and rec["axes"]["y_mm"]["А"] == 0.0
    assert rec["axes"]["x_mm"]["2"] == pytest.approx(synth.DIGIT_DX * synth.K, rel=0.001)


def test_legend_mode_splits_thick_piece_into_column(tmp_path: Path) -> None:
    rec = _run(synth.vertical_legend_pdf(tmp_path / "l.pdf"), tmp_path)
    assert rec["sheet"]["mode"] == "legend"
    assert len(_by_class(rec, "wall")) == 1 and len(_by_class(rec, "column")) == 1
    assert _by_class(rec, "wall")[0]["area_m2"] == pytest.approx(0.2 * 3.5, rel=0.01)
    assert _by_class(rec, "column")[0]["area_m2"] == pytest.approx(0.5 * 0.5, rel=0.02)


def test_slab_with_opening(tmp_path: Path) -> None:
    rec = _run(synth.slab_pdf(tmp_path / "s.pdf"), tmp_path)
    assert rec["sheet"]["kind"] == "horizontal"
    (slab,) = _by_class(rec, "slab")
    net_pt2 = 400 * 300 - 20 * 20
    assert slab["area_m2"] == pytest.approx(net_pt2 * synth.K**2 / 1e6, rel=0.001)
    assert slab["details"]["t_mm"] == 200 and slab["details"]["elevation"] == "+3.000"
    assert slab["tag"]["concrete"] == "B30"
    (hole,) = _by_class(rec, "slab_hole")
    assert hole["area_m2"] == pytest.approx(400 * synth.K**2 / 1e6, rel=0.001)
    assert hole["details"]["sheet_class"] == "opening_sign"
    assert all(a["code"] != "slab_zone_unlabeled_faces_flood" for a in rec["assumptions"])


def test_foundation_zone(tmp_path: Path) -> None:
    rec = _run(synth.foundation_pdf(tmp_path / "f.pdf"), tmp_path)
    assert rec["sheet"]["kind"] == "foundation"
    assert rec["sheet"]["title_elevations"] == [{"text": "-3.000", "value_m": -3.0}]
    (zone,) = _by_class(rec, "foundation")
    assert zone["area_m2"] == pytest.approx(300 * 200 * synth.K**2 / 1e6, rel=0.001)
    assert zone["details"]["t_mm"] == 800 and zone["details"]["elevation"] == "-3.000"


@pytest.mark.parametrize(
    "make",
    [synth.vertical_hatch_pdf, synth.vertical_legend_pdf, synth.slab_pdf, synth.foundation_pdf],
)
def test_without_scale_geometry_in_pt_only(make: Any, tmp_path: Path) -> None:
    rec = _run(make(tmp_path / "x.pdf"), tmp_path, with_scale=False)
    assert rec["status"] == "scale_unconfirmed"
    assert rec["scale"]["status"] == "unconfirmed" and rec["scale"]["mm_per_pt"] is None
    assert rec["elements"], "геометрия в пунктах должна быть"
    for e in rec["elements"]:
        assert "area_m2" not in e and "polygons_mm" not in e and e["area_pt2"] > 0
        assert e["class"] not in ("wall", "column", "pillar", "core")
    for t in rec["totals"].values():
        assert "area_m2" not in t
    assert "x_mm" not in rec["axes"] and "x_pt" in rec["axes"]


@pytest.mark.parametrize(
    ("source", "status", "value"),
    [
        ("unknown", "dimension_checks_passed", synth.K),
        ("dimension_chains", "needs_review", synth.K),
        ("axis_grid", "dimension_checks_passed", None),
        ("axis_grid", "dimension_checks_passed", -1.0),
    ],
)
def test_unaccepted_engine_scale_is_unconfirmed(
    source: str, status: str, value: float | None, tmp_path: Path
) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    scale = synth.scale_file(tmp_path / "scale.json", value, source, status)
    data = extract_pages(pdf, [1], {1: scale}, None)
    assert data["pages"][0]["status"] == "scale_unconfirmed"
    assert data["pages"][0]["scale"]["reason"]


def test_axis_grid_source_is_accepted(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    scale = synth.scale_file(tmp_path / "scale.json", synth.K, "axis_grid")
    assert extract_pages(pdf, [1], {1: scale}, None)["pages"][0]["status"] == "ok"


def test_printed_scale_is_only_a_check(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=synth.WIDTH, height=synth.HEIGHT)
    synth.text(page, 100, 100, "Схема расположения вертикальных конструкций М 1:200")
    pdf = tmp_path / "p.pdf"
    doc.save(str(pdf))
    doc.close()
    rec = _run(pdf, tmp_path)
    check = rec["scale"]["printed_scale_check"]
    assert rec["scale"]["mm_per_pt"] == pytest.approx(synth.K)  # подпись масштаб не меняет
    assert check["printed_denominators"] == [200] and check["matches_any"] is False


def test_sheet_without_plan_and_unknown_sheet(tmp_path: Path) -> None:
    assert _run(synth.no_plan_pdf(tmp_path / "n.pdf"), tmp_path)["status"] == "no_plan"
    other = _run(synth.other_sheet_pdf(tmp_path / "o.pdf"), tmp_path)
    assert other["status"] == "sheet_kind_unknown" and other["elements"] == []


def test_page_error_is_page_status_not_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any) -> None:
        raise ValueError("сбой разбора")

    monkeypatch.setattr("cad_monolith.pipeline.run_slab", boom)
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    rec = extract_pages(pdf, [1], {}, None)["pages"][0]
    assert rec["status"] == "error" and "сбой разбора" in rec["diagnostics"]["error"]


def test_params_are_complete_and_assumptions_listed() -> None:
    p = load_params()
    assert p.sha256 and p.version == "v1"
    names = [a["param"] for a in p.assumptions()]
    assert "core_area_min_m2" in names and "column_ratio_max" not in names
