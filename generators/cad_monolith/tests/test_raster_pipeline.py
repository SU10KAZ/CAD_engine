import json
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from shapely.geometry import Polygon

from cad_monolith import plan_masks
from cad_monolith.pipeline import extract_pages
from cad_monolith.profile import PROFILE_SCHEMA
from tests import synth


def _run(
    root: Path, *, fragment: bool = False, split: bool = False, overlay: bool = False,
    profile: bool = True, small: bool = False, blank: bool = False, slots: int = 0,
    specks: int = 0,
) -> dict[str, Any]:
    path = root / "plan.pdf"
    title = "Фрагмент плиты покрытия" if fragment else synth.TITLE_SLAB
    with pymupdf.open() as doc:
        page = synth._sheet(doc, title)
        pixels = np.full((500, 600, 3), 255, dtype=np.uint8)
        if not blank:
            pixels[100:400, 100:500] = 180 if profile else 220
        pixels[150:200, 150:200] = 255
        for n in range(slots):
            pixels[250:350, 250 + 40 * n:251 + 40 * n] = 255
        for i, tile in enumerate(np.hsplit(pixels, 2 if split else 1)):
            width = tile.shape[1]
            x = 100 + i * width
            pix = pymupdf.Pixmap(pymupdf.csRGB, width, 500, tile.tobytes(), False)
            rect = (x, 150, x + width, 650) if not small else (200, 200, 320, 300)
            page.insert_image(rect, pixmap=pix)
        if overlay:
            page.draw_rect((450, 350, 500, 400), color=None, fill=(1, 1, 1))
        # Векторная мелочь поверх тайлов: уже ядра очистки.
        for n in range(specks):
            x = 320 + 12 * n
            page.draw_rect((x, 480, x + 1, 481), color=None, fill=(1, 1, 1))
        doc.save(str(path))
    volume = root / "profile.json"
    volume.write_text(json.dumps({
        "schema": PROFILE_SCHEMA, "name": "dark",
        "hints": {"slab_gray_min": 170, "slab_gray_max": 185, "slab_chroma": 0},
    }))
    scale = synth.scale_file(root / "scale.json", synth.K)
    return extract_pages(path, [1], {1: scale}, None, volume if profile else None)["pages"][0]


@pytest.mark.parametrize("fragment", [True, False])
def test_single_raster_uses_volume_profile(tmp_path: Path, fragment: bool) -> None:
    rec = _run(tmp_path, fragment=fragment)
    assert rec["status"] == "ok", rec["diagnostics"]
    assert rec["sheet"]["mode"] == "single_raster"
    assert rec["diagnostics"]["profile"]["gray_min"] == 170
    assert rec["diagnostics"]["raster"]["raw_px"] > 0
    assert rec["totals"]["slab_hole"]["n"] == 1
    rings = rec["elements"][0]["polygons_pt"][0]
    assert Polygon(rings[0], rings[1:]).bounds == pytest.approx((200, 250, 600, 550), abs=1)


@pytest.mark.parametrize("split", [False, True])
def test_mixed_overlay_precedes_legacy_tiles(tmp_path: Path, split: bool) -> None:
    rec = _run(tmp_path, split=split, overlay=True)
    assert rec["status"] == "ok", rec["diagnostics"]
    assert rec["sheet"]["mode"] == "mixed"
    assert rec["totals"]["slab_hole"]["n"] == 2
    assert any(e["details"].get("reason") == "mixed_overlay" for e in rec["elements"])


def test_plain_tiles_keep_legacy_mode(tmp_path: Path) -> None:
    rec = _run(tmp_path, split=True, profile=False)
    assert rec["sheet"]["mode"] == "revit_raster_tiles", rec["diagnostics"]
    assert rec["totals"]["slab"]["area_m2"] > 0


@pytest.mark.parametrize("fragment", [True, False])
def test_no_contrast_refuses_geometry(tmp_path: Path, fragment: bool) -> None:
    rec = _run(tmp_path, fragment=fragment, blank=True)
    assert rec["status"] == "no_elements"
    assert rec["sheet"]["mode"] == "single_raster"
    notes = rec["diagnostics"]["fragment_notes" if fragment else "mask_notes"]
    assert "no_plan_contrast" in notes
    assert not rec["elements"] and not rec["totals"]


def test_insufficient_raster_coverage_is_not_a_vector_plan(tmp_path: Path) -> None:
    rec = _run(tmp_path, small=True)
    assert rec["status"] == "no_elements"
    assert rec["diagnostics"]["mask_notes"] == ["unsupported_graphics"]
    assert not rec["elements"] and not rec["totals"]


def test_truncated_review_keeps_the_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plan_masks, "_MAX_REVIEW", 1)
    rec = _run(tmp_path, fragment=True, split=True, slots=3)
    assert rec["status"] == "ok", rec["diagnostics"]
    assert rec["diagnostics"]["review_truncated"] is True
    assert rec["diagnostics"]["fragment_notes"] == []
    assert rec["totals"]["slab"]["n"] == 1
    reviews = [e for e in rec["elements"] if e["class"] == "review"]
    assert [(e["details"]["reason"], e["details"]["applied"]) for e in reviews] == [
        ("narrow_gap", True)
    ]


@pytest.mark.parametrize("split,overlay", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("budget", ["_MAX_REVIEW", "_MAX_COMPONENTS"])
def test_review_budgets_keep_the_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: bool, overlay: bool, budget: str,
) -> None:
    """Переполнение списка спорных или бюджета растра не отнимает маску плиты."""
    if budget == "_MAX_REVIEW":
        monkeypatch.setattr(plan_masks, budget, 0)
    else:
        # Спорный участок из множества частей: его полигонизация не укладывается в бюджет.
        polygons = plan_masks._mask_to_polygons

        def limited(mask: np.ndarray, *args: Any, **kwargs: Any) -> list[Polygon]:
            if kwargs.get("simplify_pt") == 0:
                raise ValueError("raster_component_budget")
            return polygons(mask, *args, **kwargs)

        monkeypatch.setattr(plan_masks, "_mask_to_polygons", limited)
    rec = _run(tmp_path, fragment=True, split=split, overlay=overlay, slots=3)
    assert rec["status"] == "ok", rec["diagnostics"]
    assert (rec["sheet"]["mode"] == "mixed") is overlay
    assert rec["diagnostics"]["review_truncated"] is True
    assert rec["totals"]["slab"]["n"] == 1
    reasons = {e["details"]["reason"] for e in rec["elements"] if e["class"] == "review"}
    assert not reasons & {"narrow_gap", "narrow_bridge", "tile_seam", "mixed_overlay"}


def test_minor_mixed_overlay_goes_to_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Мелочь тоньше ядра не занимает список спорных; маска от отсева не зависит."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    rec = _run(tmp_path / "a", fragment=True, split=True, specks=5)
    assert rec["sheet"]["mode"] == "mixed"
    assert rec["diagnostics"]["raster"]["overlay_minor_count"] == 5

    monkeypatch.setattr(
        plan_masks, "_split_blobs", lambda mask, side_px: (plan_masks._blobs(mask), 0, 0),
    )
    kept = _run(tmp_path / "b", fragment=True, split=True, specks=5)

    def listed(page: dict[str, Any]) -> int:
        return sum(e["details"].get("reason") == "mixed_overlay" for e in page["elements"])

    # Остаются только длинные полоски по кромке проёма: крапины ушли в статистику.
    assert listed(kept) == listed(rec) + 5

    def geometry(page: dict[str, Any]) -> list[Any]:
        return [(e["class"], e["polygons_pt"]) for e in page["elements"]
                if e["class"] in {"slab", "slab_hole"}]

    assert geometry(rec) == geometry(kept)
