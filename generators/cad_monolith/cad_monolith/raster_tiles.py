"""Детерминированный экстрактор монолита для листов КР с растровыми тайлами Revit.

Использует только встроенные растровые тайлы вида в окне плана (без векторных размерных цепочек,
осей и текста), а привязку координат, масштаб и подписи толщин/отметок берёт из вектора PDF.
Поддерживает:
- извлечение плит и проёмов по светло-серой заливке Revit;
- разбиение фундаментных плит по зонам толщин (линии раздела + Вороной по подписям);
- извлечение вертикальных элементов (колонны, пилоны, стены, ядра) по штриховке 45°;
- отсечение наружных металлоконструкций/решёток террас вне контура монолитной плиты.
"""

from __future__ import annotations

import collections
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymupdf
from PIL import Image
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union, voronoi_diagram

from cad_monolith import page_cache
from cad_monolith.classify import classify_shape
from cad_monolith.elements import CORE, FOUNDATION, SLAB, SLAB_HOLE, WALL, El
from cad_monolith.geom import parts_of
from cad_monolith.hints import SheetHints
from cad_monolith.params import Params
from cad_monolith.slab_pixels import Palette, mend_seams

_MULTILINE_SLAB_T_RE = re.compile(
    r"(?:толщ\.|тщ\.)\s*плиты\s*(\d{2,4})(?:\s*мм)?", re.IGNORECASE
)
_ELEV_RE = re.compile(r"^[+-]\d+\.\d{3}$")


def has_revit_raster_tiles(
    page: pymupdf.Page, win: tuple[float, float, float, float]
) -> bool:
    """Проверяет, есть ли в окне плана крупные встроенные растровые тайлы Revit (>= 25%)."""
    wx0, wy0, wx1, wy1 = win
    win_area = max(1.0, (wx1 - wx0) * (wy1 - wy0))
    tile_count = 0
    covered_area = 0.0
    for info in page_cache.images(page):
        bx0, by0, bx1, by1 = info["bbox"]
        if (bx1 - bx0) < 60.0 or (by1 - by0) < 60.0:
            continue
        ix0, iy0 = max(bx0, wx0), max(by0, wy0)
        ix1, iy1 = min(bx1, wx1), min(by1, wy1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        tile_count += 1
        covered_area += (ix1 - ix0) * (iy1 - iy0)
    return tile_count >= 2 and (covered_area / win_area) >= 0.25


def _native_tile_px_per_pt(
    page: pymupdf.Page,
    win: tuple[float, float, float, float],
    default: float = 2.0,
    max_px_per_pt: float = 4.5,
) -> float:
    """Вычисляет нативное разрешение (px/pt) крупных растровых тайлов Revit в окне `win`."""
    wx0, wy0, wx1, wy1 = win
    rates: list[float] = []
    for info in page_cache.images(page):
        bx0, by0, bx1, by1 = info["bbox"]
        w_pt = bx1 - bx0
        h_pt = by1 - by0
        if w_pt < 60.0 or h_pt < 60.0:
            continue
        if bx1 < wx0 or bx0 > wx1 or by1 < wy0 or by0 > wy1:
            continue
        a, _b, _c, d, _e, _f = info["transform"]
        pw, ph = float(info["width"]), float(info["height"])
        if abs(a) < 1e-3 and abs(d) < 1e-3:
            rates.extend([ph / w_pt, pw / h_pt])
        else:
            rates.extend([pw / w_pt, ph / h_pt])
    if not rates:
        return default
    med = float(np.median(rates))
    return max(default, min(max_px_per_pt, med))


def _assemble_clean_raster(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    win: tuple[float, float, float, float],
    px_per_pt: float = 1.5,
) -> tuple[np.ndarray, float, float, float]:
    """Склеивает только встроенные растровые тайлы вида в окне `win` в координатах MediaBox."""
    wx0, wy0, wx1, wy1 = win
    cw = max(1, math.ceil((wx1 - wx0) * px_per_pt))
    ch = max(1, math.ceil((wy1 - wy0) * px_per_pt))
    if cw * ch > 100_000_000:
        raise ValueError("raster_budget")
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    masks = {item[0]: item[1] for item in page.get_images() if item[1]}

    for info in page_cache.images(page, xrefs=True):
        bx0, by0, bx1, by1 = info["bbox"]
        if (bx1 - bx0) < 60.0 or (by1 - by0) < 60.0:
            continue
        if bx1 < wx0 or bx0 > wx1 or by1 < wy0 or by0 > wy1:
            continue
        tw = max(1, round((bx1 - bx0) * px_per_pt))
        th = max(1, round((by1 - by0) * px_per_pt))
        if max(tw * th, info["width"] * info["height"]) > 100_000_000:
            raise ValueError("raster_budget")
        xref = info["xref"]
        if not xref:
            raise ValueError("inline_tile")
        pix = pymupdf.Pixmap(doc, xref)
        if pix.colorspace is None:
            raise ValueError("stencil_tile")
        if pix.colorspace.n != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        if xref in masks and not pix.alpha:
            pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, masks[xref]))
        # Буфер MuPDF содержит предумноженную альфу (RGBa, не RGBA).
        im = Image.frombytes("RGBa" if pix.alpha else "RGB", (pix.width, pix.height), pix.samples)
        if pix.alpha:
            im = im.convert("RGBA")

        a, b, c, d, _e, _f = info["transform"]
        if abs(a) < 1e-3 and abs(d) < 1e-3:
            if b < 0 and c > 0:
                im = im.transpose(Image.Transpose.ROTATE_90)
            elif b > 0 and c < 0:
                im = im.transpose(Image.Transpose.ROTATE_270)
            elif b > 0 and c > 0:
                im = im.transpose(Image.Transpose.TRANSPOSE)
            else:
                im = im.transpose(Image.Transpose.TRANSVERSE)
        else:
            if abs(b) >= 1e-3 or abs(c) >= 1e-3:
                raise ValueError("skewed_tile")
            if a < 0:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if d < 0:
                im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if im.size == (tw, th):
            im_r = im
        elif im.width > tw * 1.2 or im.height > th * 1.2:
            im_r = im.resize((tw, th), Image.Resampling.BILINEAR)
        else:
            im_r = im.resize((tw, th), Image.Resampling.NEAREST)
        ox = round((bx0 - wx0) * px_per_pt)
        oy = round((by0 - wy0) * px_per_pt)
        canvas.paste(im_r, (ox, oy), im_r if pix.alpha else None)

    return np.asarray(canvas), wx0, wy0, px_per_pt


def _square_filter(mask: np.ndarray, size: int, *, dilate: bool) -> np.ndarray:
    """Два одномерных прохода. Повтор края не меняет OR/AND; за краем пропускаем."""
    if size <= 0 or not size % 2:
        raise ValueError("invalid_kernel")
    source = np.asarray(mask, dtype=bool)
    height, width = source.shape
    result = np.empty_like(source, order="C")
    radius = size // 2
    combine = np.logical_or if dilate else np.logical_and
    # Вертикальный проход читает полное поле, включая соседние полосы.
    rows = max(1, 4_194_304 // max(width, 1))
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        strip = source[start:stop].copy()
        for delta in range(1, min(radius + 1, height)):
            lo, hi = max(start, delta), min(stop, height - delta)
            if lo < stop:
                target = strip[lo - start:]
                combine(target, source[lo - delta:stop - delta], out=target)
            if start < hi:
                target = strip[:hi - start]
                combine(target, source[start + delta:hi + delta], out=target)
        band = result[start:stop]
        band[:] = strip
        for delta in range(1, min(radius + 1, width)):
            combine(band[:, delta:], strip[:, :-delta], out=band[:, delta:])
            combine(band[:, :-delta], strip[:, delta:], out=band[:, :-delta])
    return result


def _morph_dilate(mask: np.ndarray, size: int) -> np.ndarray:
    return _square_filter(mask, size, dilate=True)


def _morph_erode(mask: np.ndarray, size: int) -> np.ndarray:
    return _square_filter(mask, size, dilate=False)


def _morph_close(mask: np.ndarray, size: int) -> np.ndarray:
    return _morph_erode(_morph_dilate(mask, size), size)


def _flood_fill_exterior(barrier: np.ndarray) -> np.ndarray:
    """Возвращает True для всех пикселей `~barrier`, достижимых с границы (4-связность)."""
    h, w = barrier.shape
    vis = np.zeros((h, w), dtype=bool)
    free = ~barrier
    q: collections.deque[tuple[int, int]] = collections.deque()
    for x in range(w):
        if free[0, x]:
            vis[0, x] = True
            q.append((0, x))
        if free[h - 1, x] and not vis[h - 1, x]:
            vis[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if free[y, 0] and not vis[y, 0]:
            vis[y, 0] = True
            q.append((y, 0))
        if free[y, w - 1] and not vis[y, w - 1]:
            vis[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        y, x = q.popleft()
        if y > 0 and free[y - 1, x] and not vis[y - 1, x]:
            vis[y - 1, x] = True
            q.append((y - 1, x))
        if y + 1 < h and free[y + 1, x] and not vis[y + 1, x]:
            vis[y + 1, x] = True
            q.append((y + 1, x))
        if x > 0 and free[y, x - 1] and not vis[y, x - 1]:
            vis[y, x - 1] = True
            q.append((y, x - 1))
        if x + 1 < w and free[y, x + 1] and not vis[y, x + 1]:
            vis[y, x + 1] = True
            q.append((y, x + 1))
    return vis


def _label_components_area(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Быстрая маркировка 4-связных компонент через runs + массив площадей в пикселях."""
    h, w = mask.shape
    runs_by_row: list[list[tuple[int, int]]] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            runs_by_row.append([])
            continue
        padded = np.empty(w + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = row
        padded[-1] = 0
        diff = np.diff(padded.astype(np.int8))
        starts = np.nonzero(diff == 1)[0]
        ends = np.nonzero(diff == -1)[0]
        runs_by_row.append(list(zip(starts.tolist(), ends.tolist(), strict=False)))

    parent: list[int] = []
    run_info: list[tuple[int, int, int]] = []
    row_run_ids: list[list[int]] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for y, runs in enumerate(runs_by_row):
        ids: list[int] = []
        for x0, x1 in runs:
            rid = len(parent)
            parent.append(rid)
            run_info.append((y, x0, x1))
            ids.append(rid)
        row_run_ids.append(ids)
        if y > 0 and ids and row_run_ids[y - 1]:
            prev_ids = row_run_ids[y - 1]
            pi = 0
            for rid in ids:
                _, x0, x1 = run_info[rid]
                while pi < len(prev_ids) and run_info[prev_ids[pi]][2] <= x0:
                    pi += 1
                pj = pi
                while pj < len(prev_ids) and run_info[prev_ids[pj]][1] < x1:
                    union(rid, prev_ids[pj])
                    pj += 1

    root_to_idx: dict[int, int] = {}
    areas: list[int] = [0]
    labels = np.zeros((h, w), dtype=np.int32)
    for rid, (y, x0, x1) in enumerate(run_info):
        root = find(rid)
        idx = root_to_idx.get(root)
        if idx is None:
            idx = len(areas)
            root_to_idx[root] = idx
            areas.append(0)
        areas[idx] += x1 - x0
        labels[y, x0:x1] = idx
    return labels, areas


def _detect_45deg_hatch_pixels(dark: np.ndarray) -> np.ndarray:
    """Возвращает пиксели тонких диагональных штрихов ±45° (длина 3 px, без линий 0°/90°)."""
    h, w = dark.shape
    pad = np.pad(dark, 1, mode="constant", constant_values=False)
    c = pad[1 : h + 1, 1 : w + 1]
    d_slash = c & pad[0:h, 2 : w + 2] & pad[2 : h + 2, 0:w]
    d_bslash = c & pad[0:h, 0:w] & pad[2 : h + 2, 2 : w + 2]
    h_line = c & pad[1 : h + 1, 0:w] & pad[1 : h + 1, 2 : w + 2]
    v_line = c & pad[0:h, 1 : w + 1] & pad[2 : h + 2, 1 : w + 1]
    return np.asarray((d_slash | d_bslash) & (~(h_line | v_line)), dtype=bool)


def _extract_vertical_mask_closed_hatch(
    gray: np.ndarray,
    k: float,
    scale_px: float,
    *,
    wx0: float,
    wy0: float,
    hints: SheetHints | None = None,
) -> np.ndarray:
    """Извлекает вертикали через замкнутые ячейки штриховки ±45° внутри чёрного контура."""
    gap_px = hints.close_gap_px if (hints is not None and hints.close_gap_px) else 3
    max_cell_m2 = hints.max_cell_m2 if (hints is not None and hints.max_cell_m2) else 2.2
    dark = gray < 140
    diag45_near = _morph_dilate(_detect_45deg_hatch_pixels(gray < 200), 3)
    barrier = _morph_close(dark, gap_px)
    # Локальное усиление замыкания контура в проблемных рамках от ИИ-правщика (дырки в стенах/ядрах)
    if hints is not None and hints.missing_wall_bboxes_pt:
        h_img, w_img = gray.shape
        for bx0, by0, bx1, by1 in hints.missing_wall_bboxes_pt:
            ix0 = max(0, int((bx0 - wx0) * scale_px))
            iy0 = max(0, int((by0 - wy0) * scale_px))
            ix1 = min(w_img, math.ceil((bx1 - wx0) * scale_px))
            iy1 = min(h_img, math.ceil((by1 - wy0) * scale_px))
            if ix1 - ix0 < 4 or iy1 - iy0 < 4:
                continue
            roi = _morph_close(gray[iy0:iy1, ix0:ix1] < 175, 9)
            barrier[iy0:iy1, ix0:ix1] |= roi
    ext = _flood_fill_exterior(barrier)
    enclosed = (~barrier) & (~ext)
    max_cell_px = int(max_cell_m2 * 1e6 / (k * k) * scale_px * scale_px)
    lbl, areas = _label_components_area(enclosed)
    n_labels = len(areas)
    diag_hits = np.bincount(lbl[diag45_near], minlength=n_labels)
    keep_lut = np.zeros(n_labels, dtype=bool)
    for idx in range(1, n_labels):
        if areas[idx] <= 0:
            continue
        ratio = diag_hits[idx] / areas[idx]
        if areas[idx] > max_cell_px:
            # Большая ячейка допустима только при плотной штриховке и без
            # явного ограничения профиля. Одиночная засечка шахты недостаточна.
            if not (hints and hints.max_cell_m2) and ratio >= 0.30:
                keep_lut[idx] = True
            continue
        if (diag_hits[idx] >= 4 and ratio >= 0.06) or ratio >= 0.12:
            keep_lut[idx] = True
    hatch_cells = keep_lut[lbl]
    border_of_cells = _morph_dilate(hatch_cells, 5) & barrier
    solid_vert = hatch_cells | border_of_cells
    return _morph_open(_morph_close(solid_vert, 3), 3)


def _extract_vertical_mask_thick_contour(
    gray: np.ndarray,
    k: float,
    scale_px: float,
    *,
    wx0: float,
    wy0: float,
    hints: SheetHints | None = None,
) -> tuple[np.ndarray, int]:
    """Извлекает вертикали по толстым контурам (>= 2 px) и строгой 45° штриховке (1 px).

    Работает на нативном разрешении тайлов: осевые/пунктирные/лестничные линии шириной 1 px
    не попадают в барьер и не режут стены и ядра жёсткости на обрывки.
    """
    h, w = gray.shape
    if h < 4 or w < 4:
        return np.zeros_like(gray, dtype=bool), 0

    black = gray < 140
    er2 = black[:-1, :-1] & black[:-1, 1:] & black[1:, :-1] & black[1:, 1:]
    thick = np.zeros_like(black)
    thick[:-1, :-1] |= er2
    thick[:-1, 1:] |= er2
    thick[1:, :-1] |= er2
    thick[1:, 1:] |= er2
    thin_hatch = (gray < 200) & (~thick)

    if int(thick.sum()) < max(50, int(0.15 * int(black.sum()))):
        return np.zeros_like(gray, dtype=bool), 0

    gap_px = hints.close_gap_px if (hints is not None and hints.close_gap_px) else 3
    barrier = _morph_close(thick, gap_px)
    if hints is not None and hints.missing_wall_bboxes_pt:
        for bx0, by0, bx1, by1 in hints.missing_wall_bboxes_pt:
            ix0 = max(0, int((bx0 - wx0) * scale_px))
            iy0 = max(0, int((by0 - wy0) * scale_px))
            ix1 = min(w, math.ceil((bx1 - wx0) * scale_px))
            iy1 = min(h, math.ceil((by1 - wy0) * scale_px))
            if ix1 - ix0 < 4 or iy1 - iy0 < 4:
                continue
            barrier[iy0:iy1, ix0:ix1] |= _morph_close(gray[iy0:iy1, ix0:ix1] < 175, 9)

    lbl, areas = _label_components_area(~barrier)
    border_labels = (
        set(np.unique(lbl[0, :]).tolist())
        | set(np.unique(lbl[-1, :]).tolist())
        | set(np.unique(lbl[:, 0]).tolist())
        | set(np.unique(lbl[:, -1]).tolist())
    )
    border_labels.discard(0)

    diag45 = _detect_45deg_hatch_pixels(thin_hatch)
    n_labels = len(areas)
    diag_hits = np.bincount(lbl[diag45], minlength=n_labels)

    min_area_px = max(40, int(0.04 * 1e6 / (k * k) * scale_px * scale_px))
    max_area_px = int(350.0 * 1e6 / (k * k) * scale_px * scale_px)
    keep_lut = np.zeros(n_labels, dtype=bool)
    kept_count = 0
    for idx in range(1, n_labels):
        if idx in border_labels:
            continue
        area_px = areas[idx]
        if area_px < min_area_px or area_px > max_area_px:
            continue
        dh = int(diag_hits[idx])
        if dh >= 8 and (dh / area_px) >= 0.012:
            keep_lut[idx] = True
            kept_count += 1

    if kept_count == 0:
        return np.zeros_like(gray, dtype=bool), 0

    border_k = max(5, round(scale_px * 2.2) | 1)
    mask_in = keep_lut[lbl]
    mask_border = _morph_dilate(mask_in, border_k) & barrier
    return _morph_close(mask_in | mask_border, 3), kept_count


def _morph_open(mask: np.ndarray, size: int) -> np.ndarray:
    return _morph_dilate(_morph_erode(mask, size), size)


_MAX_RUNS = 300_000
_MAX_COMPONENTS = 30_000
_MAX_RECTS = 50_000


def _run_edges(mask: np.ndarray, *, starts: bool) -> Iterator[tuple[int, int, np.ndarray]]:
    """Границы интервалов в порядке строк. Даже одна широкая строка идёт частями."""
    h, w = mask.shape
    step = 1_048_576
    rows = max(1, step // max(1, w))
    for y in range(0, h, rows):
        band = mask[y:y + rows]
        for x in range(0, w, step):
            part = band[:, x:x + step]
            edges = np.empty(part.shape, dtype=bool)
            if starts:
                edges[:, 0] = part[:, 0] if not x else part[:, 0] > band[:, x - 1]
                edges[:, 1:] = part[:, 1:] > part[:, :-1]
            else:
                stop = x + part.shape[1]
                edges[:, -1] = part[:, -1] if stop == w else part[:, -1] > band[:, stop]
                edges[:, :-1] = part[:, :-1] > part[:, 1:]
            yield y, x, edges


def _edge_points(mask: np.ndarray, *, starts: bool) -> Iterator[tuple[int, int]]:
    for y, x, edges in _run_edges(mask, starts=starts):
        ys, xs = np.nonzero(edges)
        for dy, dx in zip(ys, xs, strict=True):
            yield y + int(dy), x + int(dx)


def _label_runs(
    mask: np.ndarray, *, diagonal: bool = False, max_runs: int | None = None,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Горизонтальные интервалы (y, x0, x1) и корень компоненты каждого.

    Связность 4; с diagonal — 8: касание углами тоже связь.
    """
    # До nonzero и Python-объектов: у шахматной маски до полусотни миллионов интервалов.
    limit = _MAX_RUNS if max_runs is None else max_runs
    count = 0
    for _, _, edges in _run_edges(mask, starts=True):
        count += np.count_nonzero(edges)
        if count > limit:
            raise ValueError("raster_run_budget")
    if not count:
        return [], []

    parent: list[int] = []
    run_info: list[tuple[int, int, int]] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Два указателя по интервалам; пустые строки не требуют отдельных списков.
    reach = int(diagonal)
    pi = 0
    starts = _edge_points(mask, starts=True)
    ends = _edge_points(mask, starts=False)
    for (y, x0), (_, last) in zip(starts, ends, strict=True):
        rid = len(parent)
        parent.append(rid)
        x1 = last + 1
        run_info.append((y, x0, x1))
        while pi < rid:
            py, _, right = run_info[pi]
            if py == y or (py == y - 1 and right + reach > x0):
                break
            pi += 1
        pj = pi
        while pj < rid and run_info[pj][0] == y - 1 and run_info[pj][1] < x1 + reach:
            union(rid, pj)
            pj += 1
    return run_info, [find(rid) for rid in range(len(run_info))]


@dataclass(frozen=True)
class _Blob:
    """Компонента маски: габарит и площадь в пикселях, без полигонов."""

    x0: int
    y0: int
    x1: int
    y1: int
    area: int
    runs: list[tuple[int, int, int]]

    def crop(self) -> np.ndarray:
        mask = np.zeros((self.y1 - self.y0, self.x1 - self.x0), dtype=bool)
        for y, x0, x1 in self.runs:
            mask[y - self.y0, x0 - self.x0:x1 - self.x0] = True
        return mask


def _blobs(
    mask: np.ndarray, *, diagonal: bool = False, max_runs: int | None = None,
) -> list[_Blob]:
    """Компоненты маски с габаритом и площадью."""
    run_info, roots = _label_runs(mask, diagonal=diagonal, max_runs=max_runs)
    comps: dict[int, list[tuple[int, int, int]]] = collections.defaultdict(list)
    for run, root in zip(run_info, roots, strict=True):
        comps[root].append(run)
    return [
        _Blob(
            min(x0 for _, x0, _ in runs), runs[0][0], max(x1 for _, _, x1 in runs),
            runs[-1][0] + 1, sum(x1 - x0 for _, x0, x1 in runs), runs,
        )
        for runs in comps.values()
    ]


def _split_blobs(mask: np.ndarray, side_px: float) -> tuple[list[_Blob], int, int]:
    """Крупные участки и (число, площадь в px) мелких.

    4-связный участок крупный — не меньше `side_px` по обеим сторонам габарита либо площадью
    от side_px². Остальные, касающиеся друг друга углами, — одно место (щель под углом не
    рассыпается на пиксели); оно крупное только по площади: габарит цепочки вдоль косой
    кромки широк, а материала в ней нет. С крупными участками цепочки не склеиваются.
    Отбор до полигонизации: тысячи крапин не расходуют бюджет компонент.
    """
    large: list[_Blob] = []
    rest = mask.copy()
    for blob in _blobs(mask):
        if blob.area >= side_px**2 or min(blob.x1 - blob.x0, blob.y1 - blob.y0) >= side_px:
            large.append(blob)
            for y, x0, x1 in blob.runs:
                rest[y, x0:x1] = False
    minor_count = minor_px = 0
    for blob in _blobs(rest, diagonal=True):
        if blob.area >= side_px**2:
            large.append(blob)
        else:
            minor_count += 1
            minor_px += blob.area
    return large, minor_count, minor_px


def _mask_to_polygons(
    mask: np.ndarray,
    wx0: float,
    wy0: float,
    px_per_pt: float,
    min_px: int = 30,
    simplify_pt: float = 0.8,
    skipped: list[int] | None = None,
) -> list[Polygon]:
    """Преобразует бинарную маску в список `shapely.Polygon` (с отверстиями) без OpenCV."""
    run_info, roots = _label_runs(mask)
    comps: dict[int, list[tuple[int, int, int]]] = collections.defaultdict(list)
    comp_px: dict[int, int] = collections.defaultdict(int)
    for rid, (_, x0, x1) in enumerate(run_info):
        root = roots[rid]
        if root not in comps and len(comps) >= _MAX_COMPONENTS:
            raise ValueError("raster_component_budget")
        comps[root].append(run_info[rid])
        comp_px[root] += x1 - x0

    inv = 1.0 / px_per_pt
    polys: list[Polygon] = []
    rect_count = 0
    for root, rlist in comps.items():
        if comp_px[root] < min_px:
            # Площади отсеянных островков в px — для статистики вида.
            if skipped is not None:
                skipped.append(comp_px[root])
            continue
        rects: list[Polygon] = []
        rlist.sort(key=lambda t: (t[1], t[2], t[0]))
        i = 0
        n = len(rlist)
        while i < n:
            y0, x0, x1 = rlist[i]
            y1 = y0 + 1
            while (
                i + 1 < n
                and rlist[i + 1][1] == x0
                and rlist[i + 1][2] == x1
                and rlist[i + 1][0] == y1
            ):
                y1 += 1
                i += 1
            rect_count += 1
            if rect_count > _MAX_RECTS:
                raise ValueError("raster_rect_budget")
            px0, py0 = wx0 + x0 * inv, wy0 + y0 * inv
            px1, py1 = wx0 + x1 * inv, wy0 + y1 * inv
            rects.append(Polygon([(px0, py0), (px1, py0), (px1, py1), (px0, py1)]))
            i += 1
        u = unary_union(rects)
        for part in parts_of(u):
            if isinstance(part, Polygon) and not part.is_empty:
                sp = part.simplify(simplify_pt, preserve_topology=True)
                if isinstance(sp, Polygon) and not sp.is_empty:
                    polys.append(sp)
    return polys


def _find_vector_slab_labels(
    page: pymupdf.Page, win: tuple[float, float, float, float], rot90: bool
) -> list[dict[str, Any]]:
    ws = [(w[0], w[1], w[2], w[3], str(w[4])) for w in page_cache.words(page)]

    def nearest_elev(cx: float, cy: float) -> str | None:
        hits = []
        for e in ws:
            if not _ELEV_RE.fullmatch(e[4]):
                continue
            ex, ey = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
            if rot90:
                if abs(ey - cy) < 35 and 0 < cx - ex < 35:
                    hits.append((abs(cx - ex) + abs(ey - cy), e[4]))
            else:
                if abs(ex - cx) < 35 and 0 < cy - ey < 35:
                    hits.append((abs(cy - ey) + abs(ex - cx), e[4]))
        return min(hits)[1] if hits else None

    out = []
    for b in page_cache.blocks(page):
        for line in b.get("lines", []):
            spans = line.get("spans") or []
            if not spans:
                continue
            text = "".join(s["text"] for s in spans).strip()
            m = _MULTILINE_SLAB_T_RE.search(text)
            if not m:
                continue
            bb = line["bbox"]
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if win[0] <= cx <= win[2] and win[1] <= cy <= win[3]:
                out.append({"t_mm": int(m.group(1)), "elev": nearest_elev(cx, cy), "pt": (cx, cy)})
    return out


def extract_raster_tiles(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    kind: str,
    win: tuple[float, float, float, float],
    k: float,
    p: Params,
    *,
    rot90: bool,
    px_per_pt: float = 2.0,
    hints: SheetHints | None = None,
) -> tuple[list[El], list[El], dict[str, Any]]:
    """Извлекает элементы монолита из чистых растровых тайлов Revit на странице PDF."""
    arr, wx0, wy0, scale_px = _assemble_clean_raster(doc, page, win, px_per_pt=px_per_pt)
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    gray = ((r + g + b) // 3).astype(np.uint8)
    del r, g, b

    elements: list[El] = []
    holes: list[El] = []
    labels = _find_vector_slab_labels(page, win, rot90)

    def m2(a_pt2: float) -> float:
        return a_pt2 * k * k / 1e6

    slab_union_geom: Any = None
    total_slab_area_m2 = 0.0
    seam_changes: list[tuple[float, float, float, float]] = []
    if kind in ("horizontal", "combined", "foundation"):
        gray_slab = Palette.from_params(p).select(arr)
        closed_slab = mend_seams(gray_slab, page, win, scale_px, 2)
        if not np.array_equal(closed_slab, gray_slab):
            seam_changes = [
                pg.bounds for pg in _mask_to_polygons(
                    closed_slab ^ gray_slab, wx0, wy0, scale_px, min_px=1, simplify_pt=0
                )
            ]
        slab_polys = _mask_to_polygons(
            closed_slab,
            wx0,
            wy0,
            scale_px,
            min_px=int(4.0 * 1e6 / (k * k) * scale_px * scale_px),
            simplify_pt=1.0,
        )
        valid_slabs = [sp for sp in slab_polys if m2(sp.area) >= 5.0]
        if valid_slabs:
            slab_union_geom = unary_union(valid_slabs)
            total_slab_area_m2 = m2(slab_union_geom.area)
        cls_out = FOUNDATION if kind == "foundation" else SLAB

        distinct_label_t = sorted({int(lb["t_mm"]) for lb in labels if lb.get("t_mm")})
        if kind == "foundation" and slab_union_geom is not None and len(distinct_label_t) > 1:
            dark_sep = _morph_dilate(_morph_close(gray < 195, 7), 3)
            zones_mask = _morph_open(gray_slab & (~dark_sep), 3)
            z_min_px = max(30, int(8.0 * 1e6 / (k * k) * scale_px * scale_px))
            z_polys = _mask_to_polygons(
                zones_mask, wx0, wy0, scale_px, min_px=z_min_px, simplify_pt=1.0
            )
            by_t_polys: dict[int, list[Any]] = {}
            for zp in z_polys:
                inside_z = [lb for lb in labels if zp.contains(Point(*lb["pt"]))]
                dt = sorted({int(lb["t_mm"]) for lb in inside_z if lb.get("t_mm")})
                if len(dt) == 1:
                    by_t_polys.setdefault(dt[0], []).append(zp)
                elif len(dt) > 1:
                    mp = MultiPoint([Point(*lb["pt"]) for lb in inside_z])
                    vd = voronoi_diagram(mp, envelope=zp.envelope.buffer(50.0))
                    for cell in vd.geoms:
                        inter = zp.intersection(cell)
                        if inter.is_empty:
                            continue
                        owner = next(
                            (lb for lb in inside_z if cell.contains(Point(*lb["pt"]))), None
                        )
                        if owner is None:
                            owner = min(inside_z, key=lambda lb: inter.distance(Point(*lb["pt"])))
                        by_t_polys.setdefault(int(owner["t_mm"]), []).append(inter)
                elif labels:
                    nearest_z = min(labels, key=lambda lb: zp.distance(Point(*lb["pt"])))
                    by_t_polys.setdefault(int(nearest_z["t_mm"]), []).append(zp)

            claimed = Polygon()
            final_by_t: dict[int, Any] = {}
            for t_val in sorted(by_t_polys.keys()):
                u = unary_union(by_t_polys[t_val]).intersection(slab_union_geom)
                final_by_t[t_val] = u
                claimed = unary_union([claimed, u])
            rem = slab_union_geom.difference(claimed)
            for buf_pt in (4.0, 12.0, 30.0, 80.0, 200.0):
                if rem.is_empty or m2(rem.area) < 0.2:
                    break
                for t_val in sorted(final_by_t.keys()):
                    add = rem.intersection(final_by_t[t_val].buffer(buf_pt))
                    if not add.is_empty:
                        final_by_t[t_val] = unary_union([final_by_t[t_val], add])
                        rem = rem.difference(add)

            elev_all = collections.Counter(lb["elev"] for lb in labels if lb.get("elev"))
            elev_def = elev_all.most_common(1)[0][0] if elev_all else None
            zi = 0
            for t_val, geom in sorted(final_by_t.items()):
                for part in parts_of(geom):
                    if not isinstance(part, Polygon) or part.is_empty or m2(part.area) < 2.0:
                        continue
                    part_s = part.simplify(1.0, preserve_topology=True)
                    if not isinstance(part_s, Polygon) or part_s.is_empty:
                        continue
                    area_m2 = m2(part_s.area)
                    det_z: dict[str, Any] = {
                        "elevation": elev_def,
                        "t_mm": t_val,
                        "openings_n": 0,
                        "area_gross_m2": round(m2(Polygon(part_s.exterior).area), 3),
                        "area_net_m2": round(area_m2, 3),
                        "zone_split": True,
                        "source": "revit_clean_raster_tiles",
                    }
                    elements.append(
                        El(f"rf{zi}", FOUNDATION, part_s, det_z, {"t_mm": t_val, "elev": elev_def})
                    )
                    zi += 1
        else:
            for si, sp in enumerate(valid_slabs):
                area_m2 = m2(sp.area)
                inside = [lb for lb in labels if sp.contains(Point(*lb["pt"]))]
                if not inside and labels:
                    nearest = min(labels, key=lambda lb: sp.distance(Point(*lb["pt"])))
                    if sp.distance(Point(*nearest["pt"])) < 80.0:
                        inside = [nearest]
                tc = collections.Counter(lb["t_mm"] for lb in inside)
                t_mm = tc.most_common(1)[0][0] if tc else None
                elv = collections.Counter(lb["elev"] for lb in inside if lb["elev"])
                elev = elv.most_common(1)[0][0] if elv else None
                ring_poly = Polygon(sp.exterior)
                hole_n = 0
                for ir in sp.interiors:
                    hp = Polygon(ir)
                    if m2(hp.area) >= 0.35:
                        holes.append(
                            El(f"o{len(holes)}", SLAB_HOLE, hp, {"kind": "hole", "zone": f"rs{si}"})
                        )
                        hole_n += 1
                det: dict[str, Any] = {
                    "elevation": elev,
                    "t_mm": t_mm,
                    "openings_n": hole_n,
                    "area_gross_m2": round(m2(ring_poly.area), 3),
                    "area_net_m2": round(area_m2, 3),
                    "labels_inside": {str(kk): vv for kk, vv in tc.items()},
                    "source": "revit_clean_raster_tiles",
                }
                elements.append(El(f"rs{si}", cls_out, sp, det, {"t_mm": t_mm, "elev": elev}))

    if kind in ("vertical", "combined"):
        v_px_per_pt = _native_tile_px_per_pt(page, win, default=px_per_pt)
        if v_px_per_pt > px_per_pt + 0.15:
            v_arr, v_wx0, v_wy0, v_scale_px = _assemble_clean_raster(
                doc, page, win, px_per_pt=v_px_per_pt
            )
            v_gray = v_arr.mean(axis=2).astype(np.uint8)
        else:
            v_gray, v_wx0, v_wy0, v_scale_px = gray, wx0, wy0, scale_px

        v_mask, kept_count = _extract_vertical_mask_thick_contour(
            v_gray, k, v_scale_px, wx0=v_wx0, wy0=v_wy0, hints=hints
        )
        if kept_count == 0:
            v_mask = _extract_vertical_mask_closed_hatch(
                gray, k, scale_px, wx0=wx0, wy0=wy0, hints=hints
            )
            p_wx0, p_wy0, p_scale_px = wx0, wy0, scale_px
        else:
            p_wx0, p_wy0, p_scale_px = v_wx0, v_wy0, v_scale_px

        min_v_px = max(12, int(0.08 * 1e6 / (k * k) * p_scale_px * p_scale_px))
        v_polys = _mask_to_polygons(
            v_mask, p_wx0, p_wy0, p_scale_px, min_px=min_v_px, simplify_pt=0.4
        )
        slab_gate = (
            slab_union_geom.buffer(4.0)
            if (kind == "combined" and slab_union_geom is not None and total_slab_area_m2 >= 400.0)
            else None
        )
        holes_union = (
            unary_union([h.geom for h in holes if not h.geom.is_empty])
            if (kind == "combined" and holes)
            else None
        )
        v_idx = 0
        for raw_vp in v_polys:
            geom_v = raw_vp.difference(holes_union) if holes_union is not None else raw_vp
            for vp in parts_of(geom_v):
                if not isinstance(vp, Polygon) or vp.is_empty:
                    continue
                area_m2 = m2(vp.area)
                if area_m2 < 0.08 or area_m2 > 350.0:
                    continue
                if slab_gate is not None:
                    ov_slab = vp.intersection(slab_gate).area / max(1e-6, vp.area)
                    if ov_slab < 0.18:
                        continue
                bx0, by0, bx1, by1 = vp.bounds
                cls, info = classify_shape(vp, k, p, with_thickness=True)
                w_m = (bx1 - bx0) * k / 1000.0
                h_m = (by1 - by0) * k / 1000.0
                if cls == WALL and max(w_m, h_m) >= 5.0 and min(w_m, h_m) >= 2.0 and area_m2 >= 2.0:
                    cls = CORE
                info["source"] = "revit_clean_raster_tiles"
                elements.append(El(f"rv{v_idx}", cls, vp, info, {}))
                v_idx += 1

    return elements, holes, {
        "labels": labels, "px_per_pt": px_per_pt, "tile_seams_review_pt": seam_changes,
    }
