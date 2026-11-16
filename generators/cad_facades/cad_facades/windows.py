"""Окна векторного вида фасада: ячейки рам со штриховкой стекла, сгруппированные в пролёты.

1. Рамы — горизонтальные и вертикальные отрезки обводки (наклон до `frame_angle_tol_deg`) не короче
   `frame_min_len_mm`; концы продлеваются на `frame_snap_pt`, чтобы почти сомкнутые рамы замкнулись.
2. Ячейки — грани разбиения плоскости рамами (Shapely `polygonize`), площадью от квадрата
   `cell_min_mm` до доли `cell_max_view_ratio` вида (фон между контуром здания и рамкой — не
   ячейка).
3. Стекло — ячейка, в которой не меньше `glass_min_hatch` середин штрихов стекла: наклон 45°/135° (±
   `hatch_angle_tol_deg`), длина от `hatch_min_len_pt` до `hatch_max_len_mm`, нейтрально-серый цвет
   (`hatch_gray_*`). Открывающаяся створка часто без штриховки, зато с тёмными диагоналями
   открывания: ячейка с `sash_min_lines` и больше тёмных диагоналей, охватывающих не меньше
   `sash_min_ratio` и ширины, и высоты ячейки, — тоже стекло (плоская «V» на простенке — нет).
   Фактура простенков — штрихи короче `seg_min_pt` — отброшена ещё при чтении листа.
4. Окно — стеклянные ячейки, соседние через импост или раму не толще `window_gap_mm` при перекрытии
   по другой оси не меньше `window_overlap_min` меньшей ячейки. Плита между этажами и простенки
   толще — разделяют окна. Окно уже `window_min_width_mm` или ниже `window_min_height_mm` — не окно.

Высоты — по привязке отметок вида; без привязки по острию (`fitted`/`weak`) окна не строятся.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString

from cad_facades.extract import Box, Seg
from cad_facades.params import Params


@dataclass(frozen=True, slots=True)
class WindowBox:
    box: Box
    cells: int
    hatch: int
    sash: int


def _axis_aligned(s: Seg, tol_deg: float) -> str | None:
    a = s.angle_deg()
    if min(a, 180.0 - a) <= tol_deg:
        return "h"
    if abs(a - 90.0) <= tol_deg:
        return "v"
    return None


def _neutral(color: tuple[float, float, float] | None, p: Params) -> float | None:
    if color is None:
        return None
    if max(color) - min(color) > p.num("hatch_gray_spread"):
        return None
    return sum(color) / 3


def _extend(s: Seg, d: float) -> LineString:
    length = s.length
    ux, uy = (s.x1 - s.x0) / length, (s.y1 - s.y0) / length
    return LineString([(s.x0 - ux * d, s.y0 - uy * d), (s.x1 + ux * d, s.y1 + uy * d)])


def _classify(segs: Sequence[Seg], k: float, p: Params) -> tuple[list[Seg], list[Seg], list[Seg]]:
    frame_tol = p.num("frame_angle_tol_deg")
    frame_min = p.num("frame_min_len_mm") / k
    hatch_tol = p.num("hatch_angle_tol_deg")
    hatch_lo, hatch_hi = p.num("hatch_min_len_pt"), p.num("hatch_max_len_mm") / k
    gray_lo, gray_hi = p.num("hatch_gray_min"), p.num("hatch_gray_max")
    sash_dark = p.num("sash_gray_max")
    frames: list[Seg] = []
    hatch: list[Seg] = []
    dark: list[Seg] = []
    for s in segs:
        if s.filled:
            continue
        length = s.length
        if _axis_aligned(s, frame_tol) is not None:
            if length >= frame_min:
                frames.append(s)
            continue
        a = s.angle_deg()
        diagonal = min(abs(a - 45.0), abs(a - 135.0)) <= hatch_tol
        gray = _neutral(s.color, p)
        if (
            diagonal
            and gray is not None
            and gray_lo <= gray <= gray_hi
            and hatch_lo <= length <= hatch_hi
        ):
            hatch.append(s)
        elif gray is not None and gray <= sash_dark and length >= frame_min:
            dark.append(s)
    return frames, hatch, dark


def _cells(frames: Sequence[Seg], area: Box, k: float, p: Params) -> list[shapely.Polygon]:
    snap = p.num("frame_snap_pt")
    noded = shapely.unary_union([_extend(s, snap) for s in frames])
    faces = list(shapely.get_parts(shapely.polygonize(shapely.get_parts(noded))))
    cell_min = (p.num("cell_min_mm") / k) ** 2
    cell_max = p.num("cell_max_view_ratio") * area.area()
    return [f for f in faces if cell_min <= f.area <= cell_max]


def _count_inside(cells: Sequence[shapely.Polygon], segs: Sequence[Seg]) -> list[int]:
    counts = [0] * len(cells)
    if not cells or not segs:
        return counts
    tree = shapely.STRtree(cells)
    mids = shapely.points(np.array([((s.x0 + s.x1) / 2, (s.y0 + s.y1) / 2) for s in segs]))
    pairs = tree.query(mids, predicate="within")
    for cell_index in pairs[1]:
        counts[int(cell_index)] += 1
    return counts


def _sash_counts(cells: Sequence[shapely.Polygon], dark: Sequence[Seg], p: Params) -> list[int]:
    counts = [0] * len(cells)
    if not cells or not dark:
        return counts
    tree = shapely.STRtree(cells)
    mids = shapely.points(np.array([((s.x0 + s.x1) / 2, (s.y0 + s.y1) / 2) for s in dark]))
    ratio = p.num("sash_min_ratio")
    seg_idx, cell_idx = tree.query(mids, predicate="within")
    for si, ci in zip(seg_idx, cell_idx, strict=True):
        x0, y0, x1, y1 = cells[int(ci)].bounds
        s = dark[int(si)]
        # диагональ открывания проходит почти через всю створку по обеим осям; плоская «V»
        # на простенке (328: 8 пт по высоте при ячейке 83 пт) — не створка
        if abs(s.x1 - s.x0) >= ratio * (x1 - x0) and abs(s.y1 - s.y0) >= ratio * (y1 - y0):
            counts[int(ci)] += 1
    return counts


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _group(boxes: Sequence[Box], gap: float, overlap_min: float) -> list[list[int]]:
    parent = list(range(len(boxes)))
    if not boxes:
        return []
    grown = shapely.box(
        np.array([b.x0 - gap for b in boxes]),
        np.array([b.y0 - gap for b in boxes]),
        np.array([b.x1 + gap for b in boxes]),
        np.array([b.y1 + gap for b in boxes]),
    )
    tree = shapely.STRtree(grown)
    left, right = tree.query(grown, predicate="intersects")
    for i, j in zip(left, right, strict=True):
        a, b = boxes[int(i)], boxes[int(j)]
        if i >= j:
            continue
        x_overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
        y_overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
        side = y_overlap >= overlap_min * min(a.h, b.h) and x_overlap >= -gap
        stacked = x_overlap >= overlap_min * min(a.w, b.w) and y_overlap >= -gap
        if side or stacked:
            ra, rb = _find(parent, int(i)), _find(parent, int(j))
            if ra != rb:
                parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(_find(parent, i), []).append(i)
    return list(groups.values())


def find_windows(segs: Sequence[Seg], area: Box, k: float, p: Params) -> list[WindowBox]:
    """Окна вида в пт отображаемой страницы; `k` — мм на пт по привязке отметок."""
    inside = [s for s in segs if area.contains(s.x0, s.y0) and area.contains(s.x1, s.y1)]
    frames, hatch, dark = _classify(inside, k, p)
    if not frames:
        return []
    cells = _cells(frames, area, k, p)
    hatch_n = _count_inside(cells, hatch)
    sash_n = _sash_counts(cells, dark, p)
    glass = [
        i
        for i in range(len(cells))
        if hatch_n[i] >= p.count("glass_min_hatch") or sash_n[i] >= p.count("sash_min_lines")
    ]
    boxes = [Box(*(float(v) for v in cells[i].bounds)) for i in glass]
    out: list[WindowBox] = []
    min_w, min_h = p.num("window_min_width_mm") / k, p.num("window_min_height_mm") / k
    for group in _group(boxes, p.num("window_gap_mm") / k, p.num("window_overlap_min")):
        box = Box(
            min(boxes[i].x0 for i in group),
            min(boxes[i].y0 for i in group),
            max(boxes[i].x1 for i in group),
            max(boxes[i].y1 for i in group),
        )
        if box.w < min_w or box.h < min_h:
            continue
        out.append(
            WindowBox(
                box,
                len(group),
                sum(hatch_n[glass[i]] for i in group),
                sum(sash_n[glass[i]] for i in group),
            )
        )
    out.sort(key=lambda w: (round(w.box.y0), w.box.x0))
    return out


def snap_mm(value: float) -> int:
    """Округление высоты до мм (без допущений о модуле)."""
    return math.floor(value + 0.5)
