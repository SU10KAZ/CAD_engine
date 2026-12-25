"""Участки кровли по линиям (v1.32): запасной источник, когда заливок на листе нет (стилобат).

1. Отрезки сплошных обводок PDF (и стороны прямоугольников) внутри вида, без дублей.
2. Преграда — отрезок не короче `roof_line_min_length_mm` с параллельной соседкой (угол меньше
   `PAIR_ANGLE`) на расстоянии `roof_line_pair_min_mm`…`roof_line_pair_max_mm`, перекрывающей его
   не меньше чем на долю `roof_line_pair_overlap`: парапет, облицовка, люк. Одиночная линия (уклон,
   ендова) преградой не является.
3. Преграды раздуваются на половину `roof_line_gap_mm`; свободные области с подписью уклона, не
   касающиеся края вида, раздуваются обратно.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pymupdf
import shapely
from shapely import STRtree
from shapely.geometry import Point, Polygon, box

from cad_walls.levels import MITRE, Frame, _diff, _display, _inter, _parts, _union_all
from cad_walls.params import Params

if TYPE_CHECKING:
    from cad_walls.roof import SlopeLabel

# Отрезки (N, 4): x0, y0, x1, y1 в пт отображаемой страницы.
Strokes = npt.NDArray[np.float64]
# Прямоугольник вида: x0, y0, x1, y1 в пт отображаемой страницы.
Bounds = tuple[float, float, float, float]

# Параллельные отрезки: угол между ними меньше, градусы.
PAIR_ANGLE = 1.0
# Дубли отрезков: знаков после запятой в координатах, пт.
ROUND_PT = 1
# Предел острого угла при обратном раздувании области.
MITRE_LIMIT = 2.0
# Свободная область — кандидат, если подпись не дальше этой доли раздутия преграды.
NEAR_LABEL = 1.5
# Участок по линиям, накрывший большую долю участка по заливкам, — протечка.
LEAK_SHARE = 0.5
# Спрямление контура участка, мм: лишние узлы после закрытия швов и раздувания.
SIMPLIFY_MM = 1.0


def order(poly: Polygon) -> tuple[int, tuple[int, ...]]:
    """Порядок участков: по убыванию площади, поровну — по рамке."""
    return -round(poly.area), tuple(round(v) for v in poly.bounds)


def view_bounds(page: pymupdf.Page, view_zone: Bounds | None) -> Bounds:
    """Отображаемая страница, обрезанная видом."""
    r = page.rect
    out = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
    if view_zone is None:
        return out
    return (
        max(out[0], view_zone[0]),
        max(out[1], view_zone[1]),
        min(out[2], view_zone[2]),
        min(out[3], view_zone[3]),
    )


def read_strokes(page: pymupdf.Page, view_zone: Bounds | None, params: Params) -> Strokes:
    """Отрезки сплошных обводок, рамка которых задевает вид; отсортированы, без дублей.

    Пороги `params` заданы в мм и применяются в `line_areas`: кадр вида здесь не нужен.
    """
    x0, y0, x1, y1 = view_bounds(page, view_zone)
    found: set[tuple[float, float, float, float]] = set()
    for d in page.get_drawings():
        dashes = str(d.get("dashes") or "[]").replace(" ", "")
        if "s" not in str(d.get("type", "")) or not dashes.startswith("[]"):
            continue
        for item in d["items"]:
            if item[0] == "l":
                sides = [(item[1], item[2])]
            elif item[0] in ("re", "qu"):
                if item[0] == "re":
                    r = item[1]
                    ring = [r.tl, r.tr, r.br, r.bl]
                else:
                    q = item[1]
                    ring = [q.ul, q.ur, q.lr, q.ll]
                sides = [(ring[i - 1], ring[i]) for i in range(4)]
            else:
                continue
            for a, b in sides:
                (ax, ay), (bx, by) = sorted(
                    tuple(round(v, ROUND_PT) for v in _display(page, pt.x, pt.y)) for pt in (a, b)
                )
                crosses_x = max(ax, bx) >= x0 and min(ax, bx) <= x1
                if crosses_x and max(ay, by) >= y0 and min(ay, by) <= y1:
                    found.add((ax, ay, bx, by))
    return np.array(sorted(found), dtype=np.float64).reshape(-1, 4)


def _paired(seg: Strokes, p: Params) -> Strokes:
    """Отрезки (мм) с параллельной соседкой, перекрывающей их, — преграды."""
    delta = seg[:, 2:] - seg[:, :2]
    length = np.hypot(delta[:, 0], delta[:, 1])
    angle = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
    lines = shapely.linestrings(seg.reshape(-1, 2, 2))
    far = p.num("roof_line_pair_max_mm")
    i, j = STRtree(lines).query(lines, predicate="dwithin", distance=far)
    turn = np.abs(angle[i] - angle[j])
    parallel = (i != j) & (np.minimum(turn, 180 - turn) < PAIR_ANGLE)
    i, j = i[parallel], j[parallel]
    unit = delta[i] / length[i][:, None]
    start = seg[j, :2] - seg[i, :2]
    a = (start * unit).sum(axis=1)
    b = ((seg[j, 2:] - seg[i, :2]) * unit).sum(axis=1)
    overlap = np.minimum(np.maximum(a, b), length[i]) - np.maximum(np.minimum(a, b), 0.0)
    offset = np.abs(start[:, 1] * unit[:, 0] - start[:, 0] * unit[:, 1])
    good = (
        (offset > p.num("roof_line_pair_min_mm"))
        & (offset <= far)
        & (overlap >= p.num("roof_line_pair_overlap") * length[i])
    )
    paired = np.zeros(len(seg), dtype=bool)
    paired[i[good]] = True
    return seg[paired]


def _outline(area: Polygon) -> list[Polygon]:
    return _parts(shapely.normalize(area.simplify(SIMPLIFY_MM, preserve_topology=True)))


def _holds(area: Polygon, points: Sequence[Point], tolerance: float) -> bool:
    return any(area.distance(point) <= tolerance for point in points)


def line_areas(
    strokes: Strokes, slopes: Sequence[SlopeLabel], frame: Frame, bounds: Bounds, params: Params
) -> list[Polygon]:
    """Участки по линиям с подписью уклона внутри, в мм вида."""
    x0, y0 = frame.to_mm(bounds[0], bounds[3])
    x1, y1 = frame.to_mm(bounds[2], bounds[1])
    if not slopes or x1 <= x0 or y1 <= y0:
        return []
    origin = np.array([frame.ox, frame.oy, frame.ox, frame.oy])
    seg = (strokes - origin) * np.array([frame.k, -frame.k, frame.k, -frame.k])
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    seg = seg[length >= params.num("roof_line_min_length_mm")]
    if not len(seg):
        return []
    barriers = _paired(seg, params)
    half = params.num("roof_line_gap_mm") / 2
    wall = shapely.union_all(
        shapely.buffer(shapely.linestrings(barriers.reshape(-1, 2, 2)), half, cap_style="square")
    )
    view = box(x0, y0, x1, y1)
    border = view.exterior
    points = [Point(frame.to_mm(s.x_pt, s.y_pt)) for s in slopes]
    min_area = params.num("roof_line_min_area_m2") * 1e6
    out: list[Polygon] = []
    for free in _parts(shapely.difference(view, wall)):
        if free.intersects(border) or not _holds(free, points, half * NEAR_LABEL):
            continue
        grown = free.buffer(half, join_style=MITRE, mitre_limit=MITRE_LIMIT)
        for area in _parts(grown):
            # 1 пт листа: подпись на самой линии контура считается внутри
            if area.area >= min_area and _holds(area, points, frame.k):
                out += _outline(area)
    return sorted(out, key=order)


def clip_areas(
    areas: Sequence[Polygon],
    found: Sequence[Polygon],
    points: Sequence[Point],
    frame: Frame,
    params: Params,
) -> list[Polygon]:
    """Участки по линиям без уже найденных по заливкам (`found`).

    Накрывший участок по заливкам больше чем на `LEAK_SHARE` его площади — протечка, отбрасывается
    целиком. Остаток меньше минимума или без подписи из `points` отбрасывается.
    """
    min_area = params.num("roof_line_min_area_m2") * 1e6
    taken = _union_all(found) if found else None
    out: list[Polygon] = []
    for area in areas:
        if any(_inter(area, f).area > LEAK_SHARE * f.area for f in found):
            continue
        for piece in _parts(area if taken is None else _diff(area, taken)):
            if piece.area >= min_area and _holds(piece, points, frame.k):
                out += _outline(piece)
    return sorted(out, key=order)
