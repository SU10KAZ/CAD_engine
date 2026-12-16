"""Проверка пересечения плиты с пустым углом рамки схемы захваток."""

from dataclasses import dataclass

import pymupdf
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

from cad_monolith import page_cache
from cad_monolith.axes import Window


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
