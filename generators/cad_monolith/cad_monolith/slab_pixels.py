"""Заливка плиты и проверяемые стыки тайлов в неповёрнутых координатах PDF."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pymupdf

from cad_monolith import page_cache
from cad_monolith.params import Params

type Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class Palette:
    low: int
    high: int
    chroma: int

    @classmethod
    def from_params(cls, params: Params) -> Palette:
        def channel(key: str, default: int) -> int:
            value = params.hint(key)
            return default if value is None else int(value)

        return cls(
            channel("slab_gray_min", 205), channel("slab_gray_max", 243), channel("slab_chroma", 10)
        )

    def select(self, rgb: np.ndarray) -> np.ndarray:
        # Не выделять float-копию всего RGB-растра.
        mask = np.empty(rgb.shape[:2], dtype=bool)
        for y in range(0, len(rgb), 256):
            part = rgb[y : y + 256]
            red, green, blue = part.transpose(2, 0, 1)
            total = np.add(red, green, dtype=np.uint16) + blue
            hi = np.maximum(np.maximum(red, green), blue)
            lo = np.minimum(np.minimum(red, green), blue)
            mask[y : y + 256] = (
                (hi - lo <= self.chroma) & (total >= 3 * self.low) & (total <= 3 * self.high)
            )
        return mask


def mend_seams(
    raw: np.ndarray,
    page: pymupdf.Page,
    win: Bounds,
    rate: float,
    max_gap: int,
) -> np.ndarray:
    """Заполнить узкую щель только поперёк общего ребра двух изображений.

    Соседи проверяются по исходнику, без каскада через уже закрытые промежутки.
    Разность с исходником остаётся кандидатом на проверку, в т.ч. на перекрестиях.
    """
    fixed = raw.copy()
    if max_gap < 1:
        return fixed
    rects = [
        tuple(info["bbox"])
        for info in page_cache.images(page)
        if min(pymupdf.Rect(info["bbox"]).width, pymupdf.Rect(info["bbox"]).height) >= 60
        and pymupdf.Rect(info["bbox"]).intersects(pymupdf.Rect(win))
    ]
    for axis in (0, 1):
        source, target = (raw, fixed) if axis == 0 else (raw.T, fixed.T)
        height, width = source.shape
        starts: dict[int, list[tuple[int, int]]] = defaultdict(list)
        ends: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for rect in rects:
            bounds = [round((v - win[i % 2]) * rate) for i, v in enumerate(rect)]
            span = max(0, bounds[1 - axis]), min(height, bounds[3 - axis])
            starts[bounds[axis]].append(span)
            ends[bounds[axis + 2]].append(span)
        for col in starts.keys() & ends.keys():
            if not 0 < col < width:
                continue
            for top, bottom in starts[col]:
                for a, b in ends[col]:
                    rows = slice(max(top, a), min(bottom, b))
                    for gap in range(1, max_gap + 1):
                        for left in range(max(1, col - gap), min(col + 1, width - gap)):
                            right = left + gap
                            band = source[rows, left:right]
                            bridge = source[rows, left - 1] & source[rows, right] & ~band.any(1)
                            target[rows, left:right] |= bridge[:, None]
    return fixed
