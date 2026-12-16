from unittest.mock import patch

import numpy as np
import pytest

from cad_monolith import raster_tiles as tiles


def test_noisy_mask_rejected_before_materializing_indices() -> None:
    mask = np.broadcast_to(np.arange(10_000) % 2 == 0, (10_000, 10_000))
    with patch.object(np, "nonzero", side_effect=AssertionError), pytest.raises(
        ValueError, match="raster_run_budget"
    ):
        tiles._mask_to_polygons(mask, 0, 0, 1)


def test_component_budget_precedes_area_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tiles, "_MAX_COMPONENTS", 2)
    with pytest.raises(ValueError, match="raster_component_budget"):
        tiles._mask_to_polygons(np.eye(3, dtype=bool), 0, 0, 1)


def test_rect_budget_is_global_after_merging(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = np.array([[1, 0, 1, 1], [1, 0, 1, 1], [1, 0, 0, 1]], dtype=bool)
    monkeypatch.setattr(tiles, "_MAX_RUNS", 6)
    monkeypatch.setattr(tiles, "_MAX_COMPONENTS", 2)
    monkeypatch.setattr(tiles, "_MAX_RECTS", 3)
    polys = tiles._mask_to_polygons(mask, 10, 20, 2, min_px=1, simplify_pt=0)
    assert [p.area for p in polys] == [0.75, 1.25]
    assert polys[0].bounds == (10, 20, 10.5, 21.5)
    monkeypatch.setattr(tiles, "_MAX_RECTS", 2)
    with pytest.raises(ValueError, match="raster_rect_budget"):
        tiles._mask_to_polygons(mask, 10, 20, 2, min_px=1)


def test_wide_mask_preserves_hole_across_strip_boundary() -> None:
    mask = np.zeros((5, 1_048_580), dtype=bool)
    mask[:, -8:] = True
    mask[1:-1, -7:-1] = False
    poly, = tiles._mask_to_polygons(mask, 0, 0, 1, min_px=1, simplify_pt=0)
    assert poly.area == 22
    assert len(poly.interiors) == 1
