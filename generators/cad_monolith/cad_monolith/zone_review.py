"""Проверка зон КР по связности заливки. Разметка не заменяет принятую геометрию."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith.plan_evidence import Line, Tag
from cad_monolith.raster_tiles import _label_components_area, _mask_to_polygons, _morph_open


@dataclass(frozen=True)
class Zone:
    thickness_mm: int
    top_mm: int | None
    tags: tuple[int, ...]
    shape: BaseGeometry


@dataclass(frozen=True)
class Review:
    zones: list[Zone]
    rejected: dict[int, str]
    remaining: BaseGeometry


def _anchor(line: Line) -> Point:
    x, y, r, b = line.bounds
    return Point((x+r)/2, (y+b)/2)


XY = tuple[float, float]


def leader_targets(
    tags: Sequence[Tag], circles: Sequence[XY], segments: Sequence[tuple[XY, XY]],
) -> dict[int, tuple[XY, ...]]:
    """Прямая от центра окружности к краю подписи. Конкурирующие цели не ранжируем."""
    hits: dict[int, set[XY]] = defaultdict(set)
    for center in circles:
        for a, b in segments:
            if math.dist(a, center) > .35:
                a, b = b, a
            if math.dist(a, center) > .35 or math.dist(a, b) < 4:
                continue
            for i, tag in enumerate(tags):
                left, t, r, d = tag.label.bounds
                if tag.top:
                    t = min(t, tag.top.bounds[1])
                x, y = b
                horizontal = (
                    abs(a[1]-y) < .35 and abs(y-(t+d)/2) < 2
                    and (a[0] < x <= left <= x+5 or a[0] > x >= r >= x-5)
                )
                vertical = (
                    abs(a[0]-x) < .35 and abs(x-(left+r)/2) < 2
                    and (a[1] < y <= t <= y+6 or a[1] > y >= d >= y-6)
                )
                if horizontal or vertical:
                    hits[i].add(center)
    return {i: tuple(sorted(points)) for i, points in hits.items()}


def _component(labels: np.ndarray, col: int, row: int) -> int:
    h, w = labels.shape
    if not (1 <= col < w-1 and 1 <= row < h-1):
        return 0
    sample = labels[row-1:row+2, col-1:col+2]
    value = int(labels[row, col])
    return value if np.count_nonzero(sample == value) >= 7 else 0


def stable_zones(
    gray: np.ndarray, left: float, top: float, rate: float, slab: BaseGeometry,
    tags: Sequence[Tag], kernels: tuple[int, int] = (7, 9),
    *, targets: dict[int, tuple[XY, ...]] | None = None,
) -> Review:
    """Два раскрытия. Обе сегментации должны давать согласованные группы подписей."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not (0 < gray.size <= 60_000_000):
        raise ValueError("invalid_tile")
    if not math.isfinite(rate) or rate <= 0 or not slab.is_valid or slab.is_empty:
        raise ValueError("invalid_geometry")
    if not (1 <= kernels[0] < kernels[1] <= 31 and all(k % 2 for k in kernels)):
        raise ValueError("invalid_kernels")
    fill = (gray >= 221) & (gray <= 243)
    labels = [_label_components_area(_morph_open(fill, k))[0] for k in kernels]
    rejected: dict[int, str] = {}
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    owners: dict[tuple[int, int], set[int]] = defaultdict(set)
    anchors: dict[int, Point] = {}
    for i, tag in enumerate(tags):
        if targets and i in targets:
            if len(targets[i]) != 1:
                rejected[i] = "ambiguous_leader"
                continue
            pt = Point(targets[i][0])
        else:
            pt = _anchor(tag.label)
        anchors[i] = pt
        if not slab.contains(pt):
            rejected[i] = "off_slab"
            continue
        x, y = int((pt.x-left)*rate), int((pt.y-top)*rate)
        a, b = (_component(lab, x, y) for lab in labels)
        if a:
            owners[0, a].add(i)
        if b:
            owners[1, b].add(i)
        if not a or not b:
            rejected[i] = "no_seed"
            continue
        groups[a, b].append(i)
    zones: list[Zone] = []
    taken: BaseGeometry = Polygon()
    for (a, b), ids in groups.items():
        evidence = owners[0, a] | owners[1, b]
        thickness = {tags[i].thickness_mm for i in evidence}
        levels = {t.z_mm for i in evidence if (t := tags[i].top) is not None}
        if len(thickness) != 1 or len(levels) > 1:
            rejected.update(dict.fromkeys(ids, "conflict"))
            continue
        loose, tight = labels[0] == a, labels[1] == b
        both = loose & tight
        if both.sum() < .90 * (loose | tight).sum():
            rejected.update(dict.fromkeys(ids, "unstable"))
            continue
        shapes = _mask_to_polygons(both, left, top, rate, min_px=30, simplify_pt=.25)
        geom = unary_union(shapes).intersection(slab)
        if not all(geom.contains(anchors[i]) for i in ids):
            rejected.update(dict.fromkeys(ids, "lost_seed"))
            continue
        if taken.intersection(geom).area > 1e-6:
            raise ValueError("zone_overlap")
        zones.append(Zone(next(iter(thickness)), next(iter(levels), None), tuple(ids), geom))
        taken = taken.union(geom)
    return Review(zones, rejected, slab.difference(taken))


def local_heights(lines: Sequence[Line]) -> list[tuple[int, Line]]:
    """Точное обозначение с единицами. h не является доказательством толщины всей плиты."""
    result = []
    for line in lines:
        match = re.fullmatch(r"h\s*=\s*(\d{2,4})\s*(?:мм|mm)", line.text, re.I)
        if match and int(match[1]) > 0:
            result.append((int(match[1]), line))
    return result


@dataclass(frozen=True)
class Track:
    cross: float
    start: float
    end: float


def dashed_tracks(gray: np.ndarray, rate: float, dash_pt: float = 5.67) -> list[Track]:
    """Штриховые линии вдоль строк. Для второго направления передать транспонированный массив."""
    if not (math.isfinite(rate) and math.isfinite(dash_pt) and rate > 0 and dash_pt > 0):
        raise ValueError("invalid_dash")
    dash = rate * dash_pt
    result: list[Track] = []
    for row, values in enumerate(gray):
        dark = values < 200
        if not dark.any():
            continue
        edges = np.flatnonzero(np.diff(dark, prepend=False, append=False))
        starts = edges[::2]
        lengths = edges[1::2] - starts
        hits = starts[(lengths >= .72*dash) & (lengths <= 1.28*dash)]
        if len(hits) < 2:
            continue
        gaps = np.diff(hits)
        cuts = np.flatnonzero((gaps < 1.25*dash) | (gaps > 1.75*dash)) + 1
        for run in np.split(hits, cuts):
            if len(run) >= 2:
                result.append(Track((row+.5)/rate, float(run[0])/rate, float(run[-1]+dash)/rate))
    return result


def _sides(tracks: Sequence[Track], x: float, y: float, span: float) -> list[Track]:
    return [
        t for t in tracks
        if abs(t.cross-y) < span and t.start-9 <= x <= t.end+9
    ]


def dashed_frame(
    horizontal: Sequence[Track], vertical: Sequence[Track], x: float, y: float,
    k: float, span_mm: float = 6000,
) -> Polygon | None:
    """Четыре подтверждённые стороны. Открытые/конкурирующие рамки не достраивать."""
    if not math.isfinite(k) or k <= 0 or not math.isfinite(span_mm) or span_mm <= 0:
        raise ValueError("invalid_scale")
    h = _sides(horizontal, x, y, span_mm/k)
    v = _sides(vertical, y, x, span_mm/k)
    if not h or not v or len(h) > 40 or len(v) > 40:
        return None
    found: list[tuple[float, float, float, float]] = []
    for t in h:
        if t.cross >= y:
            continue
        for b in h:
            if b.cross <= y or (b.cross-t.cross)*k > span_mm:
                continue
            sides = [
                s.cross for s in v
                if abs(t.cross-s.start) < 10 and abs(b.cross-s.end) < 10
            ]
            for left in sides:
                if left >= x or max(abs(t.start-left), abs(b.start-left)) >= 10:
                    continue
                for right in sides:
                    if right <= x or max(abs(t.end-right), abs(b.end-right)) >= 10:
                        continue
                    if (right-left)*k > span_mm:
                        continue
                    rect = (left, t.cross, right, b.cross)
                    if found and any(abs(a-z) > 1.5 for a,z in zip(found[0], rect, strict=True)):
                        return None
                    found.append(rect)
    if not found:
        return None
    return box(*np.median(found, axis=0).tolist())
