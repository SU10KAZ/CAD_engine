"""Локальная проверка масштаба по прямым размерам с разрезными засечками."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

import pymupdf

from cad_monolith import page_cache
from cad_monolith.axes import Window


@dataclass(frozen=True)
class Control:
    vertical: bool
    track: float
    start: float
    end: float
    value: int

    @property
    def ratio(self) -> float:
        return self.value / (self.end - self.start)


def controls(page: pymupdf.Page, clip: Window, *, bold_ticks: bool = False) -> list[Control]:
    """Две встречные половины засечки, общая линия и подпись по центру."""
    box = pymupdf.Rect(clip)
    halves: dict[tuple[float, float], set[tuple[bool, bool]]] = defaultdict(set)
    runs: dict[tuple[bool, float], list[tuple[float, float]]] = defaultdict(list)
    for path in page_cache.drawings(page, clip=box):
        if path["type"] != "s" or path["width"] > (.9 if bold_ticks else .6):
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            if a not in box or b not in box:
                continue
            dx, dy = b.x-a.x, b.y-a.y
            if 1.5 <= abs(dx) <= 3 and abs(abs(dx)-abs(dy)) <= .15:
                halves[a.x, a.y].add((dx > 0, dy > 0))
                halves[b.x, b.y].add((dx < 0, dy < 0))
            elif path["width"] <= .6 and (dx == 0 or dy == 0):
                vertical = dx == 0
                u, v = (a.y, b.y) if vertical else (a.x, b.x)
                runs[vertical, a.x if vertical else a.y].append((min(u,v), max(u,v)))
    ticks: dict[tuple[bool, float], set[float]] = defaultdict(set)
    for (x,y), signs in halves.items():
        if any((not sx, not sy) in signs for sx, sy in signs):
            ticks[True,x].add(y)
            ticks[False,y].add(x)
    result = []
    for word in page_cache.words(page, clip=box):
        x0,y0,x1,y1,text = word[:5]
        if not (3 <= len(text) <= 6 and text.isascii() and text.isdigit()
                and 500 <= int(text) <= 200000):
            continue
        vertical = y1-y0 > x1-x0
        x,y = (x0+x1)/2, (y0+y1)/2
        mid, across = (y,x) if vertical else (x,y)
        height = min(y1-y0, x1-x0)
        options = []
        for key, positions in ticks.items():
            if key[0] != vertical or abs(key[1]-across) > height:
                continue
            for a,b in pairwise(sorted(positions)):
                if b-a < 25 or abs(mid-(a+b)/2) > 1:
                    continue
                if any(lo <= a+.15 and hi >= b-.15 for lo,hi in runs.get(key, [])):
                    options.append(Control(vertical, key[1], a, b, int(text)))
        if len(options) == 1:
            result.extend(options)
    return sorted(set(result), key=lambda c: (c.vertical,c.track,c.start,c.end,c.value))


def consensus(items: Iterable[Control], tolerance: float) -> tuple[float, list[Control]] | None:
    """Только согласованные размеры двух направлений, без выбора по надписи М."""
    unique = set(items)
    if not unique:
        return None
    k = statistics.median(c.ratio for c in unique)
    valid = [c for c in unique if abs(c.ratio/k-1) <= tolerance]
    if len(valid) < .8*len(unique):
        return None
    for vertical in (False, True):
        spans = {(round(c.start, 1),round(c.end, 1)) for c in valid if c.vertical == vertical}
        if len(spans) < 2:
            return None
    # Одинаковая погрешность концов в pt сильнее искажает короткие размеры.
    # После отсева выбросов подбираем единственный коэффициент через начало.
    fitted = math.fsum(c.value*(c.end-c.start) for c in valid) / math.fsum(
        (c.end-c.start)**2 for c in valid)
    if any(abs(c.ratio/fitted-1) > tolerance for c in valid):
        return None
    return fitted, sorted(valid, key=lambda c: (c.vertical,c.track,c.start,c.end,c.value))
