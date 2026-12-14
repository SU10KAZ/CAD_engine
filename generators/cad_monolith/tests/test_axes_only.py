"""Контракт --axes-only и граница между поиском осей и извлечением элементов."""

import json
from pathlib import Path
from typing import Never

import pytest

from cad_monolith import pipeline
from cad_monolith.cli import main
from cad_monolith.version import GENERATOR_VERSION, SCHEMA
from tests import synth


def _forbidden(*args: object, **kwargs: object) -> Never:
    raise AssertionError("в режиме осей запущен разбор конструкций")


def test_axes_only_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = synth.vertical_hatch_pdf(tmp_path / "plan.pdf")
    scale = synth.scale_file(tmp_path / "scale.json")
    expected = pipeline.extract_pages(pdf, [1], {1: scale}, None)["pages"][0]
    assert expected["elements"]
    for name in (
        "Ctx", "find_legend", "has_revit_raster_tiles", "extract_raster_tiles", "extract_vertical",
        "run_foundation", "run_slab", "_totals", "_assumptions", "render_sheet_overlay",
    ):
        monkeypatch.setattr(pipeline, name, _forbidden)
    out = tmp_path / pipeline.OUT_NAME
    assert main(["--axes-only", "--pdf", str(pdf), "--scale", f"1={scale}", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert (data["schema"], data["generator_version"]) == (SCHEMA, GENERATOR_VERSION)
    (page,) = data["pages"]
    assert page["page"] == 1 and page["status"] == "ok"
    assert page["sheet"]["mode"] == "axes_only"
    assert page["axes"] == expected["axes"] and page["scale"] == expected["scale"]
    for key in ("window_pt", "plan", "rotation", "page_size_pt"):
        assert page["diagnostics"][key] == expected["diagnostics"][key]
    assert (page["elements"], page["totals"], page["assumptions"]) == ([], {}, [])


def test_axes_only_without_scale_or_axes(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "slab.pdf")
    (page,) = pipeline.extract_pages(pdf, [1], {}, None, axes_only=True)["pages"]
    assert page["status"] == "scale_unconfirmed" and page["diagnostics"]["scale_note"]
    assert page["axes"]["x_pt"] and page["axes"]["y_pt"]
    assert "x_mm" not in page["axes"] and "y_mm" not in page["axes"]

    pdf = synth.other_sheet_pdf(tmp_path / "other.pdf")
    (missing,) = pipeline.extract_pages(pdf, [1], {}, None, axes_only=True)["pages"]
    assert missing["status"] == "no_plan" and missing["axes"] is None
    assert missing["diagnostics"]["reason"] and missing["scale"]["reason"]
    assert "window_pt" not in missing["diagnostics"]
