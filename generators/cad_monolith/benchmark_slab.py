"""Синтетический контроль фильтра 7/5 отдельно от новой политики сохранения колец."""

import json
import sys
from statistics import median
from time import perf_counter

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from cad_monolith.params import load_params
from cad_monolith.plan_masks import MaskProfile, extract
from cad_monolith.raster_tiles import _morph_close, _morph_open
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo
from cad_monolith.version import GENERATOR_VERSION


def _mask(count: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    mask = np.zeros((2048, 3072), dtype=bool)
    mask[21:-21, 100:-100] = True
    for _ in range(count):
        y, x = rng.integers(30, 1950), rng.integers(120, 2900)
        mask[y : y + rng.integers(2, 65), x : x + rng.integers(2, 60)] = False
    mask[:, 1535:1537] = False
    return mask


def _pillow(mask: np.ndarray) -> np.ndarray:
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    for kernel in (
        ImageFilter.MaxFilter(7),
        ImageFilter.MinFilter(7),
        ImageFilter.MinFilter(5),
        ImageFilter.MaxFilter(5),
    ):
        im = im.filter(kernel)
    return np.asarray(im) > 127


def _numpy(mask: np.ndarray) -> np.ndarray:
    return _morph_open(_morph_close(mask, 7), 5)


def main() -> None:
    mask = _mask(600)
    timings: dict[str, list[float]] = {"pillow": [], "numpy": []}
    expected = _pillow(mask)
    for step in range(6):
        operations = [("pillow", _pillow), ("numpy", _numpy)]
        for key, operation in operations[:: 1 if step % 2 else -1]:
            start = perf_counter()
            actual = operation(mask)
            elapsed = (perf_counter() - start) * 1000
            np.testing.assert_array_equal(actual, expected)
            if step:
                timings[key].append(elapsed)
    scale = ScaleInfo(STATUS_CONFIRMED, 2540 / 72, "axis_grid", "dimension_checks_passed", None)
    win = (0.0, 0.0, 1536.0, 1024.0)
    params = load_params(None)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1536, height=1024)
        for i, tile in enumerate(np.split(_mask(80), 2, axis=1)):
            rgb = np.repeat(np.where(tile, 221, 255).astype(np.uint8)[:, :, None], 3, axis=2)
            pix = pymupdf.Pixmap(pymupdf.csRGB, 1536, 2048, rgb.tobytes(), False)
            page.insert_image((768 * i, 0, 768 * (i + 1), 1024), pixmap=pix)
        samples = []
        for _ in range(6):
            start = perf_counter()
            layers = extract(
                pdf, page, win, [], [win], [scale], "horizontal", params, MaskProfile()
            )
            samples.append((perf_counter() - start) * 1000)
        peak = None
        if sys.platform == "linux":
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            json.dumps(
                {
                    "version": GENERATOR_VERSION,
                    "identical_filters_ms": {
                        name: median(times) for name, times in timings.items()
                    },
                    "extract_cold_ms": samples[0],
                    "extract_warm_ms": median(samples[1:]),
                    "slabs": len(layers.slab),
                    "rings": layers.rings,
                    "openings": len(layers.openings),
                    "review": len(layers.review),
                    "notes": layers.notes,
                    "process_peak_kib": peak,
                }
            )
        )


if __name__ == "__main__":
    main()
