"""Контроли масштаба в произвольных направлениях внутри одного вида PDF."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import pymupdf

from cad_monolith.axes import Window

type Point = tuple[float, float]
type Segment = tuple[Point, Point]


@dataclass(frozen=True, order=True)
class Dimension:
    start: Point
    end: Point
    value: int

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)

    @property
    def angle(self) -> float:
        return (
            math.degrees(math.atan2(self.end[1] - self.start[1], self.end[0] - self.start[0])) % 180
        )


@dataclass(frozen=True, order=True)
class Marker:
    label: str
    center: Point
    line: Point


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _delta(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _polygon_center(edges: list[Segment]) -> tuple[Point, float] | None:
    """Многогранная окружность: замкнутые стыки, радиус и шаг по всей дуге."""
    n = len(edges)
    if not 16 <= n <= 96:
        return None
    center = (math.fsum(a[0] for a, _ in edges) / n, math.fsum(a[1] for a, _ in edges) / n)
    radius = math.dist(center, edges[0][0])
    if not 5 <= radius <= 25:
        return None
    step = 2 * radius * math.sin(math.pi / n)
    for i, (a, b) in enumerate(edges):
        if (
            math.dist(a, edges[i - 1][1]) > 0.02
            or abs(math.dist(a, center) / radius - 1) > 0.01
            or abs(math.dist(a, b) / step - 1) > 0.03
        ):
            return None
    return center, radius


def _markers(
    words: list[tuple[Point, str]],
    rings: list[tuple[Point, float]],
    rays: list[Segment],
) -> list[Marker]:
    result: set[Marker] = set()
    for center, radius in rings:
        labels = [text for p, text in words if math.dist(p, center) <= 0.45 * radius]
        if len(labels) != 1 or not re.fullmatch(
            r"(?:[А-ЯA-Z]|[0-9]{1,3})(?:/[0-9]+)?[₀-₉]*", labels[0]
        ):
            continue
        # У окружности должна заканчиваться единственная радиальная линия.
        tips = set()
        for a, b in rays:
            if abs(math.dist(a, center) - radius) > 0.25:
                continue
            u, v = _delta(a, center), _delta(b, center)
            if _dot(u, v) > 0 and abs(u[0] * v[1] - u[1] * v[0]) <= 0.25 * math.hypot(*v):
                tips.add(b)
        if len(tips) == 1:
            result.add(Marker(labels[0], center, tips.pop()))
    return sorted(result)


def inspect_view(page: pymupdf.Page, win: Window) -> tuple[list[Marker], list[Dimension]]:
    """Найти отрезки с двумя полными засечками ±45° и сонаправленной подписью."""
    clip = pymupdf.Rect(win)
    halves: dict[Point, set[Point]] = defaultdict(set)
    spans: set[Segment] = set()
    rays: list[Segment] = []
    rings: list[tuple[Point, float]] = []
    for path in page.get_drawings():
        items = path["items"]
        if (
            path["type"] in ("f", "fs")
            and 16 <= len(items) <= 96
            and path["rect"] in clip
            and all(it[0] == "l" for it in items)
        ):
            ring = _polygon_center([((a.x, a.y), (b.x, b.y)) for _, a, b in items])
            if ring:
                rings.append(ring)
        if path["type"] != "s" or path["width"] > 0.95:
            continue
        for item in items:
            if item[0] != "l" or item[1] not in clip or item[2] not in clip:
                continue
            a, b = (item[1].x, item[1].y), (item[2].x, item[2].y)
            length = math.dist(a, b)
            if 2.1 <= length <= 4.25:
                halves[a].add(_delta(b, a))
                halves[b].add(_delta(a, b))
            elif length >= 12 and path["width"] <= 0.6:
                if path["width"] <= 0.45:
                    rays.extend(((a, b), (b, a)))
                spans.add((min(a, b), max(a, b)))
    words = [
        (((x + u) / 2, (y + v) / 2), s) for x, y, u, v, s, *_ in page.get_text("words", clip=clip)
    ]
    markers = _markers(words, rings, rays)
    if not markers:
        return [], []
    ticks = {
        p: [v for v in vs if any(math.hypot(v[0] + w[0], v[1] + w[1]) < 0.05 for w in vs)]
        for p, vs in halves.items()
    }
    candidates: list[Segment] = []
    for a, b in spans:
        if a not in ticks or b not in ticks:
            continue
        d = _delta(a, b)
        if all(
            any(
                abs(abs(_dot(d, v)) / (math.hypot(*d) * math.hypot(*v)) - math.sqrt(0.5)) < 0.01
                for v in ticks[p]
            )
            for p in (a, b)
        ):
            candidates.append((a, b))
    result = set()
    for block in page.get_text("dict", clip=clip, flags=0)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if not re.fullmatch("[0-9]{3,6}", text) or not 300 <= int(text) <= 200000:
                continue
            x, y, u, v = line["bbox"]
            direction = line["dir"]
            size = max(s["size"] for s in line["spans"])
            options = []
            for a, b in candidates:
                offset = ((a[0] + b[0] - x - u) / 2, (a[1] + b[1] - y - v) / 2)
                if (
                    math.hypot(*offset) <= 1.1 * size
                    and abs(_dot(offset, direction)) <= 1
                    and abs(_dot(_delta(a, b), direction)) >= 0.99995 * math.dist(a, b)
                ):
                    options.append(Dimension(a, b, int(text)))
            if len(options) == 1:
                result.update(options)
    return markers, sorted(result)


def fit_dimensions(items: list[Dimension], tolerance: float) -> float | None:
    """Два независимых пролёта в каждом направлении; смешанные масштабы отвергаются."""
    if len(items) < 4:
        return None
    k = statistics.median(c.value / c.length for c in items)
    if any(abs(c.value / c.length / k - 1) > tolerance for c in items):
        return None
    axes: list[float] = []
    for angle in sorted({c.angle for c in items}):
        if any(abs(math.remainder(angle - a, 180)) <= 0.1 for a in axes):
            continue
        direction = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
        extents = [
            (min(_dot(c.start, direction), _dot(c.end, direction)), c.length)
            for c in items
            if abs(math.remainder(c.angle - angle, 180)) <= 0.1
        ]
        if len(extents) >= 2 and any(math.dist(extents[0], b) > 0.5 for b in extents[1:]):
            axes.append(angle)
    # На веерной сетке нет обязательного прямого угла между цепочками.
    if not any(abs(math.remainder(a - b, 180)) >= 45 for a, b in combinations(axes, 2)):
        return None
    fitted = math.fsum(c.value * c.length for c in items) / math.fsum(c.length**2 for c in items)
    return fitted if all(abs(c.value / c.length / fitted - 1) <= tolerance for c in items) else None
