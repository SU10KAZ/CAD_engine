"""Схемы у края листа: угол рамки схемы захваток и компоновочная схема с мелкими осями."""

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

import pymupdf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

from cad_monolith import page_cache
from cad_monolith.axes import MIN_ADAPTIVE_AXES, Window
from cad_monolith.axis_markers import circles

# Кружок оси плана крупнее кружка компоновочной схемы не меньше чем во столько раз.
_OVERVIEW_RING_RATIO: Final = 1.5
# Сетка плана шире схемы не меньше чем во столько раз по площади рамки марок.
_OVERVIEW_AREA_RATIO: Final = 4.0
_OVERVIEW_LABEL: Final = re.compile(r"([0-9]{1,2}|[А-ЯA-Z])['\"’″′]*")


@dataclass(frozen=True)
class KeyCorner:
    exclusion: Window
    cells: int
    edge: tuple[tuple[float, float], tuple[float, float]]
    area_pt2: float


def key_corner(page: pymupdf.Page, slab: Polygon, exclusion: Window) -> KeyCorner | None:
    """Вернуть доказательство только для одного прямого ребра исходной заливки.

    Внутри отсечения нужны пронумерованные смежные ячейки другого пера.
    Весь спорный треугольник должен лежать вне их общей габаритной рамки.
    """
    rect = box(*exclusion)
    cut = slab.intersection(rect)
    edge = slab.exterior.intersection(rect)
    if (
        not isinstance(cut, Polygon)
        or not 0 < cut.area < 0.005 * slab.area
        or len(cut.exterior.coords) != 4
        or cut.interiors
        or not isinstance(edge, LineString)
        or len(edge.coords) != 2
        or edge.length < 20
    ):
        return None
    clip = pymupdf.Rect(exclusion)
    heavy: list[LineString] = []
    outline = False
    for path in page_cache.drawings(page):
        if (
            path["type"] != "s"
            or path["stroke_opacity"] != 1
            or path["dashes"] != "[] 0"
            or not path["color"]
            or max(path["color"]) > 0.5
        ):
            continue
        width = path["width"]
        if width < 0.4:
            continue
        if width >= 1.5 and box(*path["rect"]).distance(cut) < 10:
            return None
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            if width >= 1.5 and a in clip and b in clip:
                heavy.append(LineString((a, b)))
                if len(heavy) > 512:
                    return None
            elif 0.4 <= width <= 1 and a not in clip and b not in clip:
                line = LineString((a, b))
                if (
                    line.length >= edge.length + 10
                    and line.intersects(rect)
                    and line.intersection(rect).hausdorff_distance(edge) < 0.01
                    and line.difference(slab.exterior.buffer(0.02)).is_empty
                ):
                    outline = True
    if not outline or not heavy:
        return None
    strokes = unary_union(heavy)
    if strokes.envelope.distance(cut) < 10:
        return None
    cells = list(polygonize(strokes))
    if not 3 <= len(cells) <= 32 or unary_union(cells).buffer(1).geom_type != "Polygon":
        return None
    words = page_cache.words(page, clip=clip)
    if len(words) > 1024:
        return None
    labels: list[str] = []
    for cell in cells:
        names = [s for x, y, r, b, s, *_ in words if cell.contains(Point((x + r) / 2, (y + b) / 2))]
        if len(names) != 1 or cell.interiors:
            return None
        labels.extend(names)
    if set(labels) != {str(i + 1) for i in range(len(cells))}:
        return None
    return KeyCorner(exclusion, len(cells), (edge.coords[0], edge.coords[1]), cut.area)


def overview_box(
    page: pymupdf.Page, drawings: Iterable[Mapping[str, object]]
) -> Window | None:
    """Рамка марок компоновочной схемы: полная сетка из кружков мельче осей самого плана.

    Без полной сетки крупных марок рядом, при марке плана внутри рамки и при двух похожих
    схемах — отказ: лишний контур остаётся человеку, а план не теряется.
    """
    rings = circles(drawings)
    marks: list[tuple[float, str, float, float]] = []
    for x0, y0, x1, y1, text, *_ in page_cache.words(page):
        label = _OVERVIEW_LABEL.fullmatch(text)
        if label is None:
            continue
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        near = {r for r in rings if math.hypot(r.x - x, r.y - y) <= 0.45 * r.radius}
        if len(near) == 1:
            ring = near.pop()
            marks.append((ring.radius, label[1], ring.x, ring.y))

    def bounds(group: list[tuple[float, str, float, float]]) -> Window:
        xs, ys = [m[2] for m in group], [m[3] for m in group]
        return min(xs), min(ys), max(xs), max(ys)

    found: list[Window] = []
    rest = sorted(marks)
    while rest:
        # Кружки одного вида равны: группа — по радиусу первого, без цепочки приращений.
        group = [m for m in rest if m[0] <= rest[0][0] * 1.03]
        rest = rest[len(group):]
        names = {m[1] for m in group}
        digits = sum(n.isdigit() for n in names)
        if digits < MIN_ADAPTIVE_AXES or len(names) - digits < MIN_ADAPTIVE_AXES:
            continue
        large = [m for m in marks if m[0] >= _OVERVIEW_RING_RATIO * group[-1][0]]
        # Несколько крупных кружков — ещё не план: свою сетку он обязан дать сам.
        titles = {m[1] for m in large}
        numbers = sum(n.isdigit() for n in titles)
        if numbers < MIN_ADAPTIVE_AXES or len(titles) - numbers < MIN_ADAPTIVE_AXES:
            continue
        own, plan = box(*bounds(group)), box(*bounds(large))
        if own.area * _OVERVIEW_AREA_RATIO > plan.area or any(
            own.contains(Point(m[2], m[3])) for m in large
        ):
            continue
        found.append(bounds(group))
    return found[0] if len(found) == 1 else None
