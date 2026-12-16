"""Диагностика источника геометрии внутри вида, без классификации конструкций."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

import pymupdf
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith import page_cache
from cad_monolith.axes import Window

type Point = tuple[float, float]
MIN_TILE: Final = 60.0


@dataclass(frozen=True)
class Paint:
    gray: int
    bounds: BaseGeometry
    shape: BaseGeometry
    clipped: bool


@dataclass(frozen=True)
class Probe:
    tile_count: int
    tile_coverage: float
    paints: list[Paint]
    unsupported: int
    invalid_light_fills: int = 0
    has_overlay: bool = False

    @property
    def source(self) -> str:
        tiles = self.tile_count >= 1 and self.tile_coverage >= .25
        vector = sum(1 for p in self.paints if p.shape.area >= 20) >= 2
        if tiles:
            if self.paints or self.has_overlay:
                return "mixed"
            return "tiles" if self.tile_count > 1 else "single_raster"
        return "vector" if vector else "unknown"


def _compound(rings: Iterable[list[Point]], even_odd: bool) -> BaseGeometry | None:
    result: BaseGeometry = Polygon()
    for points in rings:
        if len(points) < 3:
            continue
        pg = Polygon(points)
        if not pg.is_valid:
            return None
        if not even_odd and not result.is_empty:
            return None
        result = result.symmetric_difference(pg)
    return result


def _clip(items: list[tuple[object, ...]], even_odd: bool) -> BaseGeometry | None:
    """Не соединять концы разных подпутей. В PDF заливка замыкает их неявно."""
    rings: list[list[Point]] = []
    line: list[Point] = []
    for item in items:
        if item[0] == "l":
            a, b = item[1:3]
            if not isinstance(a, pymupdf.Point) or not isinstance(b, pymupdf.Point):
                return None
            start = (a.x, a.y)
            if not line or line[-1] != start or line[-1] == line[0]:
                line = [start]
                rings.append(line)
            line.append((b.x, b.y))
        elif item[0] == "re" and isinstance(item[1], pymupdf.Rect):
            line = []
            r = item[1]
            if not r.is_empty:
                rings.append([(r.x0,r.y0), (r.x1,r.y0), (r.x1,r.y1), (r.x0,r.y1)])
        else:
            return None
    return _compound(rings, even_odd)


def probe(page: pymupdf.Page, win: Window, *, neighbor: Window | None = None) -> Probe:
    """Вход и выход — неповёрнутые PDF-пункты. Неизвестный клип не заменяем bbox."""
    region = box(*win)
    if win[0] >= win[2] or win[1] >= win[3]:
        raise ValueError("empty_window")
    tiles = []
    for info in page_cache.images(page):
        rect = pymupdf.Rect(info["bbox"])
        if min(rect.width, rect.height) < MIN_TILE:
            continue
        tile = box(*rect).intersection(region)
        if tile.area > 0:
            tiles.append(tile)
    paints: list[Paint] = []
    unsupported = 0
    invalid_light_fills = 0
    overlay = False
    stack: list[tuple[int, BaseGeometry | None]] = []
    for path in page_cache.drawings(page, extended=True):
        level = path["level"]
        while stack and stack[-1][0] >= level:
            stack.pop()
        if path["type"] == "clip":
            stack.append((level, _clip(path["items"], path.get("even_odd", False))))
            continue
        color = path.get("fill")
        if tiles and color and pymupdf.Rect(path["rect"]).intersects(pymupdf.Rect(win)):
            overlay = True
        if not color or max(color)-min(color) > .01 or not .2 < color[0] < .99:
            continue
        full = box(*path["rect"])
        # Фон соседней схемы может заходить в ROI. Проверка ДО обрезки:
        # исходная рамка заливки целиком в соседнем виде и не целиком в нашем.
        if neighbor and box(*neighbor).covers(full) and not region.covers(full):
            continue
        bounds = full.intersection(region)
        if bounds.area <= 0:
            continue
        shape = _clip(path["items"], path.get("even_odd", False))
        # Отдельный счётчик для диагностики вертикалей. Неизвестный clip,
        # перо или тёмная заливка никогда не считаются ошибкой светлого фона.
        if (shape is None and path["type"] == "f" and min(color) >= .9
                and path.get("fill_opacity") == 1 and path.get("even_odd")
                and all(item[0] == "l" for item in path["items"])
                and all(clip is not None for _,clip in stack)):
            invalid_light_fills += 1
        for _, clip in stack:
            if clip is None or shape is None:
                shape = None
                break
            shape = shape.intersection(clip)
        if shape is None:
            unsupported += 1
            continue
        shape = shape.intersection(region)
        if shape.area > 0:
            paints.append(Paint(round(color[0]*255), bounds, shape, bool(stack)))
    return Probe(len(tiles), unary_union(tiles).area/region.area, paints, unsupported,
                 invalid_light_fills, overlay)
