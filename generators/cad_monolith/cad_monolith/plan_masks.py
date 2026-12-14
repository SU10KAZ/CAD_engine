"""Локальные кандидаты одного вида КР. Геометрия PDF в pt, без расчёта итогов."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pymupdf
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith.axes import Window
from cad_monolith.context import Ctx
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import probe
from cad_monolith.key_plan import KeyCorner, key_corner
from cad_monolith.legend_hatch import HatchMatch, match_hatch
from cad_monolith.params import Params
from cad_monolith.raster_tiles import (
    _assemble_clean_raster,
    _extract_vertical_mask_closed_hatch,
    _extract_vertical_mask_thick_contour,
    _mask_to_polygons,
    _morph_close,
    _morph_open,
    _native_tile_px_per_pt,
)
from cad_monolith.scale import ScaleInfo
from cad_monolith.vertical import run_hatch


@dataclass(frozen=True)
class MaskProfile:
    """Гипотезы оформления. Подтверждать на опорах каждого семейства чертежей."""

    gray_min: int = 205
    gray_max: int = 243
    chroma: int = 10
    min_slab_m2: float = 5.
    min_vertical_m2: float = .08
    small_ring_m2: float = .35
    hatch_density: float = .05
    edge_overlap: float = .10
    edge_band_pt: float = 2.
    support_share: float = .90
    close_px: int = 7
    open_px: int = 5

    def __post_init__(self) -> None:
        if not (0 < self.gray_min < self.gray_max < 255 and 0 <= self.chroma <= 255):
            raise ValueError("invalid_gray")
        if not all(math.isfinite(v) and v > 0 for v in (
            self.min_slab_m2, self.min_vertical_m2, self.small_ring_m2, self.hatch_density,
            self.edge_band_pt,
        )):
            raise ValueError("invalid_threshold")
        if not 0 <= self.edge_overlap < .5 or not .5 < self.support_share <= 1:
            raise ValueError("invalid_overlap")
        if not all(type(v) is int and 0 < v <= 31 and v%2 for v in (self.close_px,self.open_px)):
            raise ValueError("invalid_kernel")


@dataclass(frozen=True)
class Fragment:
    origin: Literal["slab", "vertical", "ring"]
    reason: str
    shape: Polygon


@dataclass
class Layers:
    source: str
    slab: list[Polygon] = field(default_factory=list)
    vertical: list[Polygon] = field(default_factory=list)
    openings: list[Polygon] = field(default_factory=list)
    review: list[Fragment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rings: int = 0
    key_corner: KeyCorner | None = None
    hatch_match: HatchMatch | None = None


def _slab_tiles(
    doc: pymupdf.Document, page: pymupdf.Page, win: Window, profile: MaskProfile,
) -> list[Polygon]:
    arr,x,y,rate = _assemble_clean_raster(doc, page, win, 2.)
    gray = arr.mean(axis=2,dtype=np.float32)
    mask = ((np.ptp(arr,axis=2) <= profile.chroma) &
            (gray >= profile.gray_min) & (gray <= profile.gray_max))
    closed = _morph_open(_morph_close(mask,profile.close_px),profile.open_px)
    return _mask_to_polygons(closed,x,y,rate,min_px=30,simplify_pt=.5)


def _vertical_tiles(
    doc: pymupdf.Document, page: pymupdf.Page, win: Window, k: float, notes: list[str],
) -> list[Polygon]:
    rate = _native_tile_px_per_pt(page,win)
    arr,x,y,rate = _assemble_clean_raster(doc,page,win,rate)
    gray = arr.mean(axis=2,dtype=np.float32).astype(np.uint8)
    del arr
    mask,count = _extract_vertical_mask_thick_contour(gray,k,rate,wx0=x,wy0=y)
    if not count:
        notes.append("fallback_hatch")
        mask = _extract_vertical_mask_closed_hatch(gray,k,rate,wx0=x,wy0=y)
    return _mask_to_polygons(mask,x,y,rate,min_px=12,simplify_pt=.4)


def _parts(shape: BaseGeometry) -> list[Polygon]:
    if shape.geom_type == "GeometryCollection":
        return [p for child in shape.geoms for p in _parts(child)]
    return polygons_of(shape)


def separate(
    layers: Layers, slabs: Sequence[Polygon], uprights: Sequence[Polygon],
    allowed: BaseGeometry, grid: BaseGeometry, k: float, profile: MaskProfile,
) -> None:
    """Вырезы — ссылки на пустоты заливки. Исключения и вертикали не становятся проёмами."""
    material: BaseGeometry = Polygon()
    for shapes, limit, dest in (
        (slabs,profile.min_slab_m2,layers.slab),
        (uprights,profile.min_vertical_m2,layers.vertical),
    ):
        origin: Literal["slab", "vertical"] = "slab" if dest is layers.slab else "vertical"
        for pg in _parts(unary_union(shapes).intersection(allowed)):
            if pg.area*k*k < limit*1e6:
                layers.review.append(Fragment(origin, "small_component", pg))
            elif (not pg.intersects(grid)
                  and material.intersection(pg).area < profile.support_share*pg.area):
                layers.review.append(Fragment(origin, "outside_grid", pg))
            else:
                dest.append(pg)
                if pg.intersects(allowed.boundary) and "edge_cut" not in layers.notes:
                    layers.notes.append("edge_cut")
        if dest is layers.slab:
            material = unary_union(layers.slab)
    vertical = unary_union(layers.vertical)
    seen: BaseGeometry = Polygon()
    for part in sorted(layers.slab,key=lambda p: Polygon(p.exterior).area,reverse=True):
        for ring in part.interiors:
            layers.rings += 1
            void = Polygon(ring)
            # Внутри выреза может находиться другой остров той же плиты.
            if void.intersects(allowed.boundary):
                layers.review.append(Fragment("ring", "exclusion", void))
                continue
            gaps = void.difference(material).difference(seen)
            seen = seen.union(void)
            for gap in _parts(gaps):
                overlap = gap.intersection(vertical)
                inside = gap.buffer(-profile.edge_band_pt)
                if overlap.area > 0 and (
                    overlap.area > gap.area*profile.edge_overlap or inside.is_empty
                    or inside.intersection(overlap).area > 0
                ):
                    layers.review.append(Fragment("ring", "vertical_contact", gap))
                    continue
                for clear in _parts(gap.difference(vertical)):
                    if clear.area*k*k < profile.small_ring_m2*1e6:
                        layers.review.append(Fragment("ring", "small_ring", clear))
                    else:
                        layers.openings.append(clear)


def extract(
    doc: pymupdf.Document, page: pymupdf.Page, win: Window, exclusions: Sequence[Window],
    grids: Sequence[Window], scales: Sequence[ScaleInfo], kind: str, params: Params,
    profile: MaskProfile,
) -> Layers:
    if kind not in {"foundation","horizontal","vertical","combined"}:
        raise ValueError("unknown_kind")
    if not grids or len(grids) != len(scales):
        raise ValueError("missing_grid")
    values = []
    for scale in scales:
        value = scale.mm_per_pt
        if (not scale.confirmed or value is None or not math.isfinite(value) or value <= 0
                or scale.source not in ("axis_grid","dimension_chains")
                or scale.engine_status != "dimension_checks_passed"):
            raise ValueError("unconfirmed_scale")
        values.append(value)
    if max(values)/min(values) > 1.005:
        raise ValueError("incompatible_scales")
    # Первая сетка — явно назначенная основная. Коэффициент нужен лишь для фильтров.
    k = values[0]
    allowed = box(*win).difference(unary_union([box(*w) for w in exclusions]))
    if any(not box(*g).intersects(allowed) for g in grids) or allowed.is_empty:
        raise ValueError("grid_outside_region")
    grid = unary_union([box(*w) for w in grids])
    q = probe(page,win)
    result = Layers(q.source)
    if q.source not in {"tiles","vector"} or q.unsupported:
        result.notes.append("unsupported_graphics")
        return result
    slabs: list[Polygon] = []
    uprights: list[Polygon] = []
    want_slab = kind != "vertical"
    want_vertical = kind in {"vertical","combined"}
    if q.source == "tiles":
        rate = _native_tile_px_per_pt(page,win) if want_vertical else 2.
        if (win[2]-win[0])*(win[3]-win[1])*rate**2 > 100_000_000:
            result.notes.append("raster_budget")
            return result
        if want_slab:
            slabs = _slab_tiles(doc,page,win,profile)
        if want_vertical:
            uprights = _vertical_tiles(doc,page,win,k,result.notes)
    else:
        if want_slab:
            for paint in q.paints:
                if profile.gray_min <= paint.gray <= profile.gray_max:
                    slabs.extend(_parts(paint.shape))
        if want_vertical:
            ctx = Ctx(page,params,page.get_drawings(),win,k,None)
            candidates = run_hatch(ctx)
            if ctx.log.get("hatch_cover_median",0) < profile.hatch_density:
                result.notes.append("weak_hatch")
            else:
                uprights = [part for c in candidates for part in _parts(c.poly)]
    separate(result,slabs,uprights,allowed,grid,k,profile)
    if want_slab and not result.slab:
        result.notes.append("missing_slab")
    if want_vertical and not result.vertical:
        result.notes.append("missing_vertical")
    return result


def _vertical_samples(page: pymupdf.Page) -> list[tuple[int,Window]]:
    """Образцы слева от явного описания вертикалей. ROI может задеть легенду."""
    paints = probe(page, tuple(page.rect * page.derotation_matrix)).paints
    samples: list[tuple[int,Window]] = []
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip().lower()
            if not re.match(r"^[-–—]\s*монолитные\s+(?:железобетон+ые\s+)?"
                            r"вертикальные\s+конструкции\b", text):
                continue
            x,y,_,v = line["bbox"]
            h = v-y
            matches = []
            for paint in paints:
                a,b,c,d = paint.shape.bounds
                if (0 < x-c < 3*h and abs((b+d-y-v)/2) < .35*h and .5*h <= d-b <= 2*h
                        and 2*(d-b) <= c-a <= 8*h
                        and paint.shape.area >= .99*(c-a)*(d-b)):
                    matches.append(paint.gray)
                    samples.append((paint.gray,(a,b,c,d)))
            if len(matches) != 1:
                raise ValueError("ambiguous_legend")
    return samples


def roof_pair(page: pymupdf.Page, windows: list[Window]) -> tuple[Window,Window] | None:
    """План покрытия и схема парапетов с повторным фоном той же плиты."""
    if len(windows) != 2:
        return None
    slabs: set[Window] = set()
    parapets: set[Window] = set()
    for block in page.get_text("dict", flags=0)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip().lower()
            owners = [w for w in windows if pymupdf.Rect(line["bbox"]) in pymupdf.Rect(w)]
            if re.match(r"^плита\s+покрытия\b", text):
                slabs.update(owners)
            elif re.match(r"^схема\s+\S+\s+парапетов\b", text):
                parapets.update(owners)
    if not parapets:
        return None
    # При пересечении рамок заголовок второй схемы может попасть и в первую.
    if len(slabs) != 1 or len(parapets-slabs) != 1:
        raise ValueError("ambiguous_roof")
    return next(iter(slabs)), next(iter(parapets-slabs))


def control_window(win: Window, neighbor: Window) -> Window:
    """Для масштаба берём только полосу вне соседней схемы."""
    x,y,u,v = win
    a,b,c,d = neighbor
    if min(u,c) <= max(x,a) or min(v,d) <= max(y,b):
        return win
    strips = [(x,y,a,v),(c,y,u,v),(x,y,u,b),(x,d,u,v)]
    return max(strips, key=lambda w: (w[2]-w[0])*(w[3]-w[1]))


def directed_layers(
    page: pymupdf.Page, win: Window, exclusions: Sequence[Window], support: Window,
    scale: ScaleInfo, kind: str, profile: MaskProfile,
    *, neighbor: Window | None = None,
) -> tuple[Layers, list[int]]:
    """Векторная заливка без прямоугольной сетки. Опора — марки и размерные отрезки."""
    k = scale.mm_per_pt
    if (not scale.confirmed or k is None or not math.isfinite(k) or k <= 0
            or scale.source != "dimension_chains"
            or scale.engine_status != "dimension_checks_passed"):
        raise ValueError("unconfirmed_scale")
    if kind not in {"horizontal","foundation","vertical"}:
        raise ValueError("unknown_kind")
    q = probe(page,win,neighbor=neighbor)
    if q.tile_count or (q.unsupported and kind != "vertical") or not q.paints:
        raise ValueError("unsupported_graphics")
    result = Layers("vector")
    vertical = kind == "vertical"
    if vertical:
        refs = _vertical_samples(page)
        shades = {gray for gray,_ in refs}
        samples = [bounds for _,bounds in refs]
        if q.unsupported:
            result.hatch_match = match_hatch(page, win, q, refs, profile.min_vertical_m2*1e6/k**2)
            shades = {result.hatch_match.plan_gray}
    else:
        shades = {p.gray for p in q.paints if profile.gray_min <= p.gray <= profile.gray_max}
        samples = []
    allowed = box(*win).difference(unary_union([box(*w) for w in [*exclusions,*samples]]))
    if result.hatch_match:
        for paint in q.paints:
            if paint.gray not in shades and paint.gray < 230:
                for part in _parts(paint.shape.intersection(allowed)):
                    result.review.append(Fragment("vertical","unconfirmed_hatch",part))
    if not shades:
        raise ValueError("missing_legend" if vertical else "missing_slab")
    shapes = [part for p in q.paints if p.gray in shades for part in _parts(p.shape)]
    separate(result, [] if vertical else shapes, shapes if vertical else [],
             allowed, box(*support), k, profile)
    if (kind == "horizontal" and result.notes == ["edge_cut"] and len(shapes) == 1
            and box(*win).contains_properly(shapes[0])):
        # Возвращаем ровно угол единственной исходной заливки. Ни остальные
        # исключения, ни область поиска смежных заливок не расширяются.
        slab = shapes[0]
        hits = [w for w in exclusions if slab.intersects(box(*w))]
        if len(hits) == 1 and sum(p.shape.intersects(box(*hits[0])) for p in q.paints) == 1:
            corner = key_corner(page, slab, hits[0])
            if corner:
                result = Layers("vector", key_corner=corner)
                separate(result, [slab], [], box(*win), box(*support), k, profile)
    if not (result.slab or result.vertical) or result.notes:
        raise ValueError("incomplete_layers")
    if not vertical:
        # Смежная заливка может быть перепадом с другой отметкой верха.
        material = unary_union(result.slab)
        other = unary_union([p.shape for p in q.paints if p.gray not in shades])
        for pg in _parts(other.intersection(allowed).difference(material)):
            if pg.area*k*k >= profile.min_slab_m2*1e6 and pg.distance(material) <= .25:
                result.review.append(Fragment("slab","adjacent_fill",pg))
    return result, sorted(shades)
