import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageFilter
from shapely.geometry import Point, box

from cad_monolith.calibrate import draft_profile_from_probe
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Layers, MaskProfile, extract
from cad_monolith.primitive_review import PrimitiveReview
from cad_monolith.profile import PROFILE_SCHEMA, apply_profile
from cad_monolith.raster_tiles import _assemble_clean_raster, _morph_dilate, _morph_erode
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo


@pytest.mark.parametrize("size", [1, 3, 5, 7, 9, 15, 31])
def test_square_filters_are_bit_exact(size: int) -> None:
    rng = np.random.default_rng(42)
    for i in range(32):
        source = rng.random((1 + i * 3, 97)) < (i + 1) / 33
        mask = source[:, ::-1]
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        for operation, kernel in (
            (_morph_dilate, ImageFilter.MaxFilter),
            (_morph_erode, ImageFilter.MinFilter),
        ):
            expected = image if size == 1 else image.filter(kernel(size))
            actual = operation(mask, size)
            assert not np.shares_memory(actual, source)
            np.testing.assert_array_equal(actual, np.asarray(expected) > 127)


def _plan(
    denom: int,
    *,
    channels: int = 1,
    single: bool = False,
    mixed: bool = False,
    shade: int = 221,
    profile_path: Path | None = None,
    rotation: int = 0,
) -> Layers:
    k = denom * 25.4 / 72
    scale = ScaleInfo(STATUS_CONFIRMED, k, "axis_grid", "dimension_checks_passed", None)
    size = 2 * round(24000 / k)
    margin = round(4000 / k)
    win = (0.0, 0.0, size / 2, size / 2)
    image = np.full((size, size, channels), 255, dtype=np.uint8)
    image[margin:-margin, margin:-margin] = shade
    a = size // 3
    image[a : a + round(4800 / k), a : a + round(400 / k)] = 255
    image[a : a + 45, a + 70 : a + 71] = 255
    if not single:
        image[:, size // 2 - 1 : size // 2 + 1] = 255
    params, _ = apply_profile(load_params(None), profile_path)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=size / 2, height=size / 2)
        for index, tile in enumerate(np.split(image, 1 if single else 2, axis=1)):
            color = pymupdf.csGRAY if channels == 1 else pymupdf.csRGB
            pix = pymupdf.Pixmap(color, tile.shape[1], size, tile.tobytes(), False)
            x = index * tile.shape[1] / 2
            page.insert_image((x, 0, x + tile.shape[1] / 2, size / 2), pixmap=pix)
        if mixed:
            page.draw_rect((60, 60, 70, 70), color=None, fill=(0.88,) * 3)
            page.draw_rect((74, 74, 84, 84), color=None, fill=(1.0,) * 3)
            page.draw_rect((85, 85, 94, 94), color=None, fill=(0.88,) * 3)
            page.insert_text((10, 15), "6000")
        page.set_rotation(rotation)
        return extract(
            pdf,
            page,
            win,
            [],
            [win],
            [scale],
            "horizontal",
            params,
            MaskProfile.from_params(params),
        )


@pytest.mark.parametrize("denom", [50, 100, 200])
@pytest.mark.parametrize("channels", [1, 3])
def test_seam_and_200mm_hole(denom: int, channels: int) -> None:
    result = _plan(denom, channels=channels)
    assert not result.notes
    assert len(result.slab) == 1
    # Вырез шириной в пиксель уже ядра очистки: закрыт. До 0,02 м² — в статистике.
    assert result.raster_stats["added_minor_count"] == (0 if denom == 200 else 1)
    assert "tile_seam" in {f.reason for f in result.review}
    k = denom * 25.4 / 72
    if denom == 200:
        # 200 мм при 1:200 — 6 px, уже ядра 7 px (v0.14): не проём, а спорное место.
        assert not result.openings and not result.rings
        # Тот же пиксельный вырез здесь 0,056 м²: он в перечне, хоть и мельче ядра.
        sliver, gap = sorted(
            (f.shape for f in result.review if f.reason == "narrow_gap"), key=lambda p: p.area
        )
        assert abs(sliver.area * (denom * 25.4 / 72) ** 2 - 56000) < 1000
    else:
        assert len(result.openings) == result.rings == 1
        (gap,) = result.openings
    assert abs(gap.area * k**2 - 480000) < 40000


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_mixed_uses_visible_order_once(rotation: int) -> None:
    result = _plan(200, mixed=True, rotation=rotation)
    assert result.source == "mixed" and not result.notes
    (slab,) = result.slab
    assert slab.contains(Point(65, 65)) and not slab.contains(Point(79, 79))
    assert any(f.reason == "mixed_overlay" for f in result.review)
    assert all(f.shape.bounds[1] > 15 for f in result.review)


def test_single_raster_respects_volume_palette(tmp_path: Path) -> None:
    path = tmp_path / "volume.json"
    path.write_text(
        json.dumps(
            {
                "name": "dark",
                "schema": PROFILE_SCHEMA,
                "hints": {"slab_gray_min": 170, "slab_gray_max": 185, "slab_chroma": 0},
            }
        )
    )
    assert not _plan(200, single=True, shade=180).slab
    assert not _plan(200, single=True, profile_path=path).slab
    result = _plan(200, single=True, shade=180, profile_path=path)
    assert result.source == "single_raster" and not result.notes
    assert len(result.slab) == len(result.openings) == 1


def test_transparent_pixels_show_background() -> None:
    rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    rgba[:100] = (221, 221, 221, 255)
    with pymupdf.open() as doc:
        page = doc.new_page(width=100, height=100)
        pix = pymupdf.Pixmap(pymupdf.csRGB, 200, 200, rgba.tobytes(), True)
        page.insert_image(page.rect, pixmap=pix)
        canvas, *_ = _assemble_clean_raster(doc, page, (0, 0, 100, 100), 2)
        assert np.all(canvas[:100] == 221) and np.all(canvas[100:] == 255)


def test_volume_palette_requires_consensus() -> None:
    def page(tone: float) -> dict[str, object]:
        return {
            "kind": "horizontal",
            "axes": {},
            "page_size_pt": [500, 500],
            "text_samples": {"thickness": {}},
            "top_pens": [{"pen_pt": 0.1, "ortho_ratio": 1, "total_len_pt": 500}],
            "top_fills": [{"color": [tone] * 3, "bbox_area_pt2": 160000}],
        }

    def hints(*shades: float) -> object:
        probe = {"pages": [page(t) for t in shades]}
        return draft_profile_from_probe(probe, load_params(None), "v")["hints"]

    assert hints(0.7) == hints(0.7, 0.85) == {}
    assert hints(0.7, 0.71) == {"slab_gray_min": 173, "slab_gray_max": 186}


def test_primitive_id_requires_edges_and_one_local_label() -> None:
    win = (0.0, 0.0, 200.0, 200.0)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=200)
        shape = box(25, 30, 150, 100)
        page.draw_rect(shape.bounds)
        page.insert_text((50, 60), "shaft")
        page.insert_text((165, 160), "shaft")
        evidence = PrimitiveReview(page, win, box(*win)).evidence(shape, 0.5)
        assert evidence["suggestion"] == "possible_opening"
        assert evidence["edge_count"] == 4
        shifted = box(25.2, 30.2, 150.2, 100.2)
        proposed = PrimitiveReview(page, win, box(*win)).evidence(shifted, 0.5)
        assert proposed["source_ring_pt"] == list(shape.exterior.coords)[:-1]
        page.draw_line((25, 30), (150, 30))
        conflict = PrimitiveReview(page, win, box(*win)).evidence(shape, 0.5)
        assert conflict["ambiguous"] == 1 and conflict["suggestion"] == "review"
        assert conflict["source_ring_pt"] is None
        # Длинная линия перекрывает сторону, но не заканчивается в нужном углу.
        page = pdf.new_page(width=200, height=200)
        page.draw_polyline([(25, 30), (25, 100), (150, 100), (150, 30)])
        page.draw_line((25, 30), (151, 30))
        broken = PrimitiveReview(page, win, box(*win)).evidence(shifted, 0.5)
        assert broken["edge_count"] == 4 and broken["source_ring_pt"] is None


def test_missing_opening_does_not_cut_material() -> None:
    win = (0.0, 0.0, 300.0, 300.0)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=300)
        page.draw_rect((20, 20, 280, 280), color=None, fill=(0.87,) * 3)
        page.draw_rect((40, 40, 60, 60), color=None, fill=(0.87,) * 3)
        page.draw_rect((100, 100, 160, 160))
        page.insert_text((111, 130), "shaft")
        scale = ScaleInfo(STATUS_CONFIRMED, 35, "axis_grid", "dimension_checks_passed", None)
        result = extract(
            pdf, page, win, [], [win], [scale], "horizontal", load_params(), MaskProfile()
        )
        assert not result.openings and result.slab[0].area == 260**2
        assert [f.reason for f in result.review] == ["missing_opening"]
        assert result.evidence["review-0"]["suggestion"] == "possible_opening"
        page.draw_rect((90, 90, 170, 170))
        assert not PrimitiveReview(page, win, box(*win)).missing(result.slab[0], box(0, 0, 1, 1))
