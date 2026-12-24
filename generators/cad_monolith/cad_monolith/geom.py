"""Общая геометрия: путь PDF → многоугольник, кольца, компоненты, минимальный прямоугольник."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


def parts_of(g: BaseGeometry) -> list[BaseGeometry]:
    """Части составной геометрии (или она сама)."""
    return list(g.geoms) if hasattr(g, "geoms") else [g]


def polygons_of(g: BaseGeometry) -> list[Polygon]:
    return [q for q in parts_of(g) if isinstance(q, Polygon) and not q.is_empty]


def path_polygon(d: dict[str, Any]) -> BaseGeometry | None:
    """Замкнутый путь get_drawings → Polygon (или None): 're', 'qu' и цепочки 'l'/'c'."""
    its = d["items"]
    if len(its) == 1 and its[0][0] == "re":
        r = its[0][1]
        return box(r.x0, r.y0, r.x1, r.y1)
    if len(its) == 1 and its[0][0] == "qu":
        q = its[0][1]
        return Polygon([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
    pts: list[tuple[float, float]] = []
    for it in its:
        if it[0] == "l":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[2].x, it[2].y))
        elif it[0] == "c":
            if not pts:
                pts.append((it[1].x, it[1].y))
            pts.append((it[4].x, it[4].y))
        elif it[0] == "re":
            r = it[1]
            pts += [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
        elif it[0] == "qu":
            q = it[1]
            pts += [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
    if len(pts) < 3:
        return None
    pg = Polygon(pts)
    if not pg.is_valid:
        pg = pg.buffer(0)
    return None if pg.is_empty else pg


def line_edges(item: tuple[Any, ...]) -> list[tuple[Any, Any]]:
    """Прямые стороны элемента обводки: CAD пишет прямоугольник и линиями, и одним 'qu'/'re'.

    Каждая сторона — один раз: штрих, прочерченный туда и обратно, PyMuPDF отдаёт как 'qu'."""
    if item[0] == "l":
        return [(item[1], item[2])]
    if item[0] == "qu":
        q = item[1]
        pts = [q.ul, q.ur, q.lr, q.ll]
    elif item[0] == "re":
        r = item[1]
        pts = [r.tl, r.tr, r.br, r.bl]
    else:
        return []
    sides = [(a, b) for a, b in zip(pts, pts[1:] + pts[:1], strict=True) if a != b]
    return [(a, b) for i, (a, b) in enumerate(sides) if (b, a) not in sides[:i]]


def is_outline(d: Mapping[str, object]) -> bool:
    """Путь с видимой обводкой: линии или фигура, у которой есть и заливка, и обводка."""
    return d["type"] == "s" or (d["type"] == "fs" and bool(d["width"]))


def poly_rings(pg: Polygon) -> list[list[tuple[float, float]]]:
    return [list(pg.exterior.coords)] + [list(r.coords) for r in pg.interiors]


def components(region: BaseGeometry | Iterable[BaseGeometry], tol: float) -> list[BaseGeometry]:
    """Связные компоненты объединения (касание по границе — связь)."""
    geoms = [region] if isinstance(region, BaseGeometry) else list(region)
    flat: list[BaseGeometry] = []
    for g in geoms:
        flat.extend(parts_of(g))
    u = unary_union(flat).buffer(tol).buffer(-tol)
    return parts_of(u)


def min_rect(pg: BaseGeometry) -> tuple[float, float, list[tuple[float, float]]]:
    """Минимальный повёрнутый прямоугольник: (длинная сторона, короткая сторона, углы)."""
    mrr = pg.minimum_rotated_rectangle
    xs, ys = mrr.exterior.coords.xy
    pts = list(zip(xs, ys, strict=False))[:4]
    e1 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    e2 = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    return max(e1, e2), min(e1, e2), pts


def round_rings(rings: list[list[tuple[float, float]]], nd: int) -> list[list[list[float]]]:
    return [[[round(x, nd), round(y, nd)] for x, y in ring] for ring in rings]
