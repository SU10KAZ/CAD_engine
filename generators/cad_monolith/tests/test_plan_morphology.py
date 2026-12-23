"""Очистка контура плиты на тайлах (v0.16). Только синтетика."""

import numpy as np
import pymupdf
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from cad_monolith import plan_masks
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Layers, MaskProfile, extract
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo

SLAB = (50.0, 50.0, 850.0, 850.0)
SIDE = 900.0

type Rect = tuple[float, float, float, float]


def _scale(denom: int) -> ScaleInfo:
    k = denom * 25.4 / 72  # мм на пункт
    return ScaleInfo(STATUS_CONFIRMED, k, "axis_grid", "dimension_checks_passed", None)


def _extract(
    rate: float,
    holes: list[Rect],
    tabs: list[Rect] | None = None,
    dots_px: int = 0,
    tiles: int = 2,
    diagonal: tuple[int, int, int] | None = None,
    denom: int = 200,
) -> Layers:
    """Серая плита с белыми пустотами и серыми выступами, разрезанная на тайлы."""
    size = round(SIDE * rate)
    image = np.full((size, size), 255, dtype=np.uint8)

    def paint(rect: Rect, value: int) -> None:
        x0, y0, x1, y1 = (round(v * rate) for v in rect)
        image[y0:y1, x0:x1] = value

    paint(SLAB, 221)
    for rect in holes:
        paint(rect, 255)
    for rect in tabs or []:
        paint(rect, 221)
    if diagonal:
        # Щель под 45° шириной в пиксель: (x, y, длина) в px.
        x0, y0, length = diagonal
        for step in range(length):
            image[y0 + step, x0 + step] = 255
    if dots_px:
        # Обрывки подписей и тонких линий: крапины 2×2 px через 8 px.
        for dy in (0, 1):
            for dx in (0, 1):
                image[160 + dy:160 + dots_px + dy:8, 160 + dx:160 + dots_px + dx:8] = 255
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=SIDE, height=SIDE)
        step = size // tiles
        for index in range(tiles):
            tile = image[:, index * step:(index + 1) * step]
            pix = pymupdf.Pixmap(pymupdf.csGRAY, step, size, tile.tobytes(), False)
            x = index * SIDE / tiles
            page.insert_image((x, 0, x + SIDE / tiles, SIDE), pixmap=pix)
        return extract(
            pdf, page, (0, 0, SIDE, SIDE), [], [(0, 0, SIDE, SIDE)], [_scale(denom)],
            "horizontal", load_params(None), MaskProfile(),
        )


def test_dense_speckle_keeps_slab() -> None:
    result = _extract(2, [], dots_px=1544)  # 193² крапин: больше бюджета компонент
    assert result.source == "tiles" and not result.notes
    (slab,) = result.slab
    assert slab.area == pytest.approx(box(*SLAB).area, rel=0.005)
    assert not slab.interiors and not result.openings and not result.review
    assert result.raster_stats["added_minor_count"] == 37_249
    assert result.raster_stats["added_minor_pt2"] == 37_249
    assert result.raster_stats["removed_minor_count"] == 0


def test_real_opening_survives_cleanup() -> None:
    hole = (300.0, 300.0, 330.0, 320.0)
    result = _extract(2, [hole])
    (opening,) = result.openings
    assert opening.area == pytest.approx(box(*hole).area, rel=0.01)
    assert opening.symmetric_difference(box(*hole)).area < 0.01 * opening.area
    assert not result.notes and not result.review


def test_narrow_slot_closed_and_thin_tab_removed_but_reported() -> None:
    slot = (300.0, 300.0, 302.0, 400.0)  # уже ядра 3,5 pt
    tab = (850.0, 500.0, 900.0, 501.5)  # уже ядра 2,5 pt
    speck = (500.0, 500.0, 501.0, 501.0)
    stub = (850.0, 700.0, 851.0, 701.0)
    result = _extract(2, [slot, speck], tabs=[tab, stub])
    (slab,) = result.slab
    assert not result.openings and not slab.interiors and not result.notes
    assert slab.area == pytest.approx(box(*SLAB).area, rel=0.001)
    fragments = {f.reason: f.shape for f in result.review}
    assert set(fragments) == {"narrow_gap", "narrow_bridge"} and len(result.review) == 2
    assert fragments["narrow_gap"].equals(box(*slot))
    assert fragments["narrow_bridge"].equals(box(*tab))
    stats = result.raster_stats
    assert (stats["added_minor_count"], stats["added_minor_pt2"]) == (1, 1.0)
    assert (stats["removed_minor_count"], stats["removed_minor_pt2"]) == (1, 1.0)


def test_review_overflow_keeps_mask_and_largest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plan_masks, "_MAX_REVIEW", 2)
    slots = [(100.0 + 100 * i, 300.0, 102.0 + 100 * i, 340.0 + 40 * i) for i in range(4)]
    result = _extract(2, slots)
    (slab,) = result.slab
    assert slab.area == pytest.approx(box(*SLAB).area, rel=0.001)
    # Не заметка: заметка отменяет маски вида.
    assert result.notes == [] and result.review_truncated
    assert sorted(f.shape.area for f in result.review) == [box(*s).area for s in slots[2:]]


@pytest.mark.parametrize("rate", [3.0, 25 / 6, 4.5])
def test_cleanup_is_resolution_independent(rate: float) -> None:
    holes = [(300.0, 300.0, 330.0, 320.0), (500.0, 200.0, 502.0, 400.0)]
    base, other = _extract(2, holes), _extract(rate, holes)
    assert other.raster_stats["px_per_pt"] == pytest.approx(rate, rel=0.001)
    for layers in (base, other):
        assert len(layers.slab) == len(layers.openings) == 1
        assert [f.reason for f in layers.review] == ["narrow_gap"]
    assert other.slab[0].area == pytest.approx(base.slab[0].area, rel=0.002)
    assert other.openings[0].area == pytest.approx(base.openings[0].area, rel=0.02)
    # Допуск — один пиксель по ширине щели.
    assert other.review[0].shape.area == pytest.approx(base.review[0].shape.area, rel=0.1)


@pytest.mark.parametrize(("rate", "kernels"), [(2, (7, 5)), (25 / 6, (15, 11))])
def test_kernel_keeps_physical_size(rate: float, kernels: tuple[int, int]) -> None:
    stats = _extract(rate, []).raster_stats
    assert (stats["close_px"], stats["open_px"]) == kernels


def test_single_raster_geometry_is_not_cleaned() -> None:
    slot = (300.0, 300.0, 301.0, 400.0)
    result = _extract(2, [slot], tiles=1)
    assert result.source == "single_raster"
    (slab,) = result.slab
    assert len(slab.interiors) == len(result.openings) == 1
    assert slab.area == box(*SLAB).area - box(*slot).area
    assert [f.reason for f in result.review] == ["narrow_gap"]
    assert "added_minor_count" not in result.raster_stats


def test_inclined_slot_is_one_review_place() -> None:
    result = _extract(2, [], diagonal=(600, 600, 200))
    (fragment,) = result.review
    assert fragment.reason == "narrow_gap" and fragment.shape.is_valid
    assert fragment.shape.bounds == pytest.approx((300, 300, 400, 400), abs=0.05)
    assert fragment.shape.area == pytest.approx(200 / 4, rel=0.05)
    assert result.raster_stats["added_minor_count"] == 0 and not result.review_truncated


def test_short_inclined_chain_is_one_minor_place() -> None:
    """Короткая цепочка вдоль косой кромки широка габаритом, но мала площадью."""
    result = _extract(2, [], diagonal=(600, 600, 20))
    assert not result.review
    assert result.raster_stats["added_minor_count"] == 1


@pytest.mark.parametrize(("tiles", "applied"), [(2, True), (1, False)])
def test_cleanup_fragment_says_whether_applied(tiles: int, applied: bool) -> None:
    result = _extract(2, [(300.0, 300.0, 301.0, 400.0)], tiles=tiles)
    (fragment,) = result.review
    assert (fragment.reason, fragment.applied) == ("narrow_gap", applied)


def test_dropped_island_is_counted() -> None:
    island = (870.0, 870.0, 872.5, 872.5)  # 5×5 px: ядро её не срезает, отсев по площади — да
    result = _extract(2, [], tabs=[island])
    assert len(result.slab) == 1 and not result.review
    assert result.raster_stats["dropped_island_count"] == 1
    assert result.raster_stats["dropped_island_pt2"] == 6.25
    assert _extract(2, []).raster_stats["dropped_island_count"] == 0


# 1:500, ядро закрытия шире настоящих проёмов.


@pytest.mark.parametrize(("hole", "restored"), [
    ((300.0, 300.0, 303.0, 304.0), True),     # 0,53×0,71 м, 0,37 м² — проём
    ((300.0, 300.0, 302.0, 303.0), False),    # широкая, но 0,19 м² < small_ring_m2
    ((300.0, 300.0, 301.5, 306.0), False),    # 0,26 м — щель уже 300 мм, мельче порога в pt
    ((300.0, 300.0, 301.5, 320.0), False),    # 0,93 м², но средняя ширина 0,26 м
])
def test_closed_opening_is_restored_or_reported(hole: Rect, restored: bool) -> None:
    result = _extract(2, [hole], denom=500)
    assert not result.notes and len(result.slab) == 1
    if restored:
        (opening,) = result.openings
        assert opening.symmetric_difference(box(*hole)).area < 0.01 * opening.area
        assert result.rings == 1 and not result.review
    else:
        assert not result.openings and not result.slab[0].interiors
        (fragment,) = result.review
        assert (fragment.reason, fragment.applied) == ("narrow_gap", True)
        assert fragment.shape.equals(box(*hole))
    assert result.raster_stats["added_minor_count"] == 0


def test_tiny_closed_void_stays_in_statistics() -> None:
    result = _extract(2, [(300.0, 300.0, 300.5, 300.5)], denom=500)  # 0,008 м²
    assert not result.review and not result.openings
    assert result.raster_stats["added_minor_count"] == 1


def _stripes(step_px: int) -> list[Rect]:
    """Белая штриховка в 1 px по части плиты и щель 2×400 pt вне её (rate 2)."""
    lines = [(x / 2, 60.0, (x + 1) / 2, 750.0) for x in range(120, 1400, step_px)]
    return [*lines, (150.0, 775.0, 550.0, 777.0)]


def test_run_budget_keeps_review_by_tiles() -> None:
    """Настоящий raster_run_budget на перечне правок: участки собираются по плиткам."""
    holes = _stripes(3)
    result = _extract(2, holes)
    assert result.review_truncated and not result.notes and not result.openings
    gaps = [f for f in result.review if f.reason == "narrow_gap"]
    assert all(f.applied for f in gaps)
    covered = unary_union([f.shape for f in gaps])
    for rect in (holes[0], holes[-2], holes[-1]):
        assert covered.intersection(box(*rect)).area == pytest.approx(box(*rect).area)
    # Штрих на стыке тайлов закрыт как шов: он в tile_seam, не в narrow_gap.
    listed = unary_union([f.shape for f in result.review])
    assert listed.area == pytest.approx(sum(box(*r).area for r in holes), rel=0.001)


def test_run_budget_of_a_tile_leaves_its_rectangle() -> None:
    """Плитка тоже не помещается в бюджет: один прямоугольник по габариту её пикселей."""
    holes = _stripes(2)
    result = _extract(2, holes)
    assert result.review_truncated and not result.openings
    gaps = [f for f in result.review if f.reason == "narrow_gap"]
    assert all(f.applied for f in gaps)
    largest = max((f.shape for f in gaps), key=lambda shape: shape.area)
    assert largest.equals(box(60.0, 60.0, 511.5, 512.0))
    covered = unary_union([f.shape for f in gaps])
    assert covered.intersection(box(*holes[-1])).area == pytest.approx(box(*holes[-1]).area)


def test_applied_cleanup_takes_review_limit_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plan_masks, "_MAX_REVIEW", 1)
    # Шов на стыке тайлов длиннее щели, но щель уже вырезана из контура очисткой.
    result = _extract(2, [(449.5, 100.0, 450.5, 800.0), (300.0, 300.0, 302.0, 400.0)])
    assert result.review_truncated
    assert [(f.reason, f.applied) for f in result.review] == [("narrow_gap", True)]


@pytest.mark.parametrize(("end", "notes"), [(899.0, []), (900.0, ["edge_cut"])])
def test_closing_does_not_glue_slab_to_window_edge(end: float, notes: list[str]) -> None:
    result = _extract(2, [], tabs=[(850.0, 100.0, end, 850.0)])
    assert result.notes == notes and not result.review
    (slab,) = result.slab
    assert slab.bounds[2] == end


@pytest.mark.parametrize("denom", [200, 1000])
def test_lattice_of_slits_is_not_an_opening(denom: int) -> None:
    """Сеть щелей в 1 px: «средняя ширина» по габариту велика, а настоящей ширины нет."""
    lines = [300.0 + 10 * i for i in range(9)]
    holes = [(300.0, y, 380.5, y + 0.5) for y in lines]
    holes += [(x, 300.0, x + 0.5, 380.5) for x in lines]
    result = _extract(2, holes, denom=denom)
    (slab,) = result.slab
    assert not result.openings and not slab.interiors
    assert [(f.reason, f.applied) for f in result.review] == [("narrow_gap", True)]
