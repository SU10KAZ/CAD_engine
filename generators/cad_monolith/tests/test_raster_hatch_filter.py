"""Регрессионные тесты фильтра ±45° штриховки в `cad_monolith.raster_tiles` (v0.6)."""

from __future__ import annotations

import numpy as np

from cad_monolith.hints import SheetHints
from cad_monolith.raster_tiles import _extract_vertical_mask_closed_hatch, _morph_close, _morph_open


def test_unit_kernel_preserves_gaps_and_returns_independent_mask() -> None:
    mask = np.zeros((35, 40), dtype=bool)
    mask[8:25, 10:30] = True
    mask[8:25, 20] = False
    for operation in (_morph_open, _morph_close):
        result = operation(mask, 1)
        assert np.array_equal(result, mask)
        assert not np.shares_memory(result, mask)
    assert _morph_close(mask, 3)[12, 20]


def _draw_box_outline(gray: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> None:
    gray[y0 : y0 + 2, x0 : x1 + 1] = 20
    gray[y1 - 1 : y1 + 1, x0 : x1 + 1] = 20
    gray[y0 : y1 + 1, x0 : x0 + 2] = 20
    gray[y0 : y1 + 1, x1 - 1 : x1 + 1] = 20


def _draw_45_hatch(gray: np.ndarray, y0: int, x0: int, y1: int, x1: int, step: int = 8) -> None:
    for y in range(y0 + 2, y1 - 1):
        for x in range(x0 + 2, x1 - 1):
            if (x + y) % step == 0:
                gray[y, x] = 160


def test_rejects_empty_shaft_with_diagonal_corner_tick() -> None:
    """Пустая шахта (<= 2.2 м²) с одиночной диагональной засечкой не должна стать стеной."""
    gray = np.full((260, 260), 230, dtype=np.uint8)
    _draw_box_outline(gray, 30, 30, 150, 150)
    gray[32:149, 32:149] = 255
    # Одиночная короткая диагональ в углу (знак проёма/шахты в Revit: >= 4 px, плотность << 0.12)
    for d in range(10):
        gray[35 + d, 35 + d] = 150

    mask = _extract_vertical_mask_closed_hatch(gray, k=35.3, scale_px=2.0, wx0=0.0, wy0=0.0)
    assert int(mask[35:145, 35:145].sum()) == 0


def test_accepts_large_hatched_core_wall_above_2_2_m2() -> None:
    """Непрерывная стена ядра > 2.2 м² со штриховкой 45° должна сохраняться целиком."""
    # При k=35.3 и scale_px=2.0: 1 м² ≈ 3210 px -> 3.0 м² ≈ 9630 px (например 40x250 = 10000 px)
    gray = np.full((120, 320), 230, dtype=np.uint8)
    _draw_box_outline(gray, 20, 20, 64, 276)
    gray[22:63, 22:275] = 235
    _draw_45_hatch(gray, 20, 20, 64, 276, step=8)

    mask = _extract_vertical_mask_closed_hatch(gray, k=35.3, scale_px=2.0, wx0=0.0, wy0=0.0)
    coverage = float(mask[22:63, 22:275].mean())
    assert coverage > 0.90


def test_large_cell_needs_dense_hatch_and_respects_explicit_cap() -> None:
    gray = np.full((120, 320), 230, dtype=np.uint8)
    _draw_box_outline(gray, 20, 20, 64, 276)
    _draw_45_hatch(gray, 20, 20, 64, 276, step=24)
    sparse = _extract_vertical_mask_closed_hatch(gray, 35.3, 2, wx0=0, wy0=0)
    assert not sparse.any()
    _draw_45_hatch(gray, 20, 20, 64, 276, step=8)
    capped = _extract_vertical_mask_closed_hatch(
        gray, 35.3, 2, wx0=0, wy0=0, hints=SheetHints(max_cell_m2=2.2)
    )
    assert not capped.any()
