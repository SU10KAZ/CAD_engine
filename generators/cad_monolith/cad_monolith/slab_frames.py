"""Парные марки «отметка верха / t=…» в двух ячейках одного плана КР."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import pymupdf
from shapely.geometry import Polygon, box

from cad_monolith import page_cache
from cad_monolith.plan_evidence import LEVEL, Line, Rect


@dataclass(frozen=True)
class Frame:
    top_mm: int
    thickness_mm: int
    bounds_pt: Rect
    element_id: str | None


@dataclass(frozen=True)
class Evidence:
    title_levels_mm: list[int]
    frames: list[Frame]
    unmatched: int


def _edges(page: pymupdf.Page, win: Rect) -> set[Rect]:
    result: set[Rect] = set()
    clip = pymupdf.Rect(win)
    for path in page_cache.drawings(page, clip=clip):
        if path["type"] not in ("s", "fs") or not 0 < path["width"] <= 0.6:
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            if a not in clip or b not in clip:
                continue
            if abs(a.x - b.x) > 0.01 and abs(a.y - b.y) > 0.01:
                continue
            result.add((min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y)))
    return result


def _frames(lower: Line, upper: Line, edges: set[Rect]) -> set[Rect]:
    """Две закрытые строки одинаковой ширины с общей чертой."""
    x, y, r, b = lower.bounds
    u, v, w, d = upper.bounds
    h = b - y
    if not (h > 0 and 0.7 * h < y - v < 1.4 * h and abs(x + r - u - w) < 0.3 * h):
        return set()
    edges = {
        e
        for e in edges
        if min(x, u) - h <= e[0] <= e[2] <= max(r, w) + h
        and v - 0.2 * h <= e[1] <= e[3] <= b + 0.2 * h
    }
    if len(edges) > 64:
        return set()
    result: set[Rect] = set()
    for left, mid, right, end in edges:
        if not (
            end - mid <= 0.01
            and abs(mid - (y + d) / 2) < 0.15 * h
            and 0 < min(x, u) - left < h
            and 0 < right - max(r, w) < h
        ):
            continue
        borders = [
            (t, z)
            for a, t, c, z in edges
            if abs(a - left) < 0.02 and abs(c - right) < 0.02 and z - t <= 0.01
        ]
        for top, _ in borders:
            if abs(top - v) > 0.2 * h:
                continue
            for _, bottom in borders:
                if abs(bottom - b) > 0.2 * h or abs(top + bottom - 2 * mid) > 0.1 * h:
                    continue
                if all(
                    any(
                        abs(a - side) < 0.02
                        and abs(c - side) < 0.02
                        and abs(t - start) < 0.02
                        and abs(z - stop) < 0.02
                        for a, t, c, z in edges
                    )
                    for side in (left, right)
                    for start, stop in ((top, mid), (mid, bottom))
                ):
                    result.add((left, top, right, bottom))
    return result


def slab_frames(
    page: pymupdf.Page, win: Rect, excluded: Sequence[Rect], shapes: dict[str, Polygon]
) -> Evidence:
    """Сохранять локальное свидетельство, не назначая толщину всей заливке."""
    lines = [
        Line("".join(s["text"] for s in line["spans"]).strip(), line["bbox"])
        for block in page_cache.blocks(page, flags=0)
        for line in block.get("lines", [])
    ]
    local = [s for s in lines if s.inside(win) and not any(s.overlaps(e) for e in excluded)]
    levels: set[int] = set()
    labels: list[tuple[Line, int]] = []
    for line in local:
        if re.match(r"^(?:Фрагмент\s+)?плит[аы]\s+(?:покрытия|перекрытия)\b", line.text, re.I):
            title = re.split(r"верх\s+на\s+отм\.?", line.text, flags=re.I)
            if len(title) == 2:
                for match in LEVEL.finditer(title[1]):
                    z = Line(match[0], line.bounds).z_mm
                    if z is not None:
                        levels.add(z)
        m = re.fullmatch(r"t\s*=\s*([1-9]\d{1,3})", line.text, re.I)
        if m:
            labels.append((line, int(m[1])))
    if not labels or len(labels) > 256:
        return Evidence(sorted(levels), [], len(labels))
    tops = [s for s in local if s.z_mm is not None]
    if len(tops) > 1024:
        return Evidence(sorted(levels), [], len(labels))
    edges = _edges(page, win)
    frames: list[Frame] = []
    for label, thickness in labels:
        x, y, r, b = label.bounds
        nearby = [
            s
            for s in tops
            if x <= (s.bounds[0] + s.bounds[2]) / 2 <= r
            and 0.7 * (b - y) < y - s.bounds[1] < 1.4 * (b - y)
        ]
        if len(nearby) != 1:
            continue
        hits = [(top, rect) for top in nearby for rect in _frames(label, top, edges)]
        if len(hits) != 1:
            continue
        top, rect = hits[0]
        if top.z_mm is None or any(Line("", rect).overlaps(e) for e in excluded):
            continue
        frame = box(*rect)
        owners = [key for key, shape in shapes.items() if shape.covers(frame)]
        frames.append(Frame(top.z_mm, thickness, rect, owners[0] if len(owners) == 1 else None))
    return Evidence(sorted(levels), frames, len(labels) - len(frames))
