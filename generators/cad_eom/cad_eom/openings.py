"""Заливки с областью отсечения на архитектурном листе: знаки отверстий и стены с проёмами.

И знак отверстия в плите (чёрный клин), и стена с проёмом записаны в PDF одинаково: заливка на всю
рамку и область отсечения из отрезков. Без учёта отсечения ниша читается сплошной стеной — подпись
стояка оказывается «в стене», а шахты и помещения за ней пропадают. Клин из стен убирается, стена
заменяется своими видимыми частями.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import shapely
from shapely.geometry import Polygon

from cad_eom.given import simple_parts
from cad_eom.model import Pt
from cad_mep.pdfsrc import WallFill, display_matrix
from cad_mep.plan import PlanInput

Box = tuple[float, float, float, float]
SIGN_SIDE_MM = (140.0, 4000.0)  # стороны отверстия
SIGN_SHARE = (0.02, 0.3)  # клин занимает малую часть отверстия
SIGN_ANGLE = 20.0  # градусов: клин сходит на нет (на листах АР до 12); угол стены — прямой
SIGN_DARK = 0.25  # клин чёрный; стены на листах серые и белые со штриховкой
WALL_MIN_MM = 50.0
SEGMENTS_MAX = 400
SCOPE = 6  # заливка стоит сразу за областью отсечения
JOIN_PT = 0.02  # конец отрезка и начало следующего: ближе — тот же контур
TOUCH_PT = 1.5


@dataclass(frozen=True)
class Clip:
    """Область отсечения заливки, пт отображаемой страницы: рамка, видимые части, клин ли это."""

    box: Box
    parts: tuple[tuple[Pt, ...], ...]
    sign: bool


def _rings(path: Sequence[tuple[Any, ...]]) -> list[list[tuple[float, float]]] | None:
    """Путь — в замкнутые контуры: новый начинается там, где отрезки не стыкуются; прямоугольник
    PyMuPDF отдаёт одним элементом. Кривые — None: это не знак и не стена."""
    out: list[list[tuple[float, float]]] = []
    joined = False
    for i in path:
        if i[0] == "l":
            a, b = (i[1].x, i[1].y), (i[2].x, i[2].y)
            if not joined or abs(out[-1][-1][0] - a[0]) + abs(out[-1][-1][1] - a[1]) > JOIN_PT:
                out.append([a])
            out[-1].append(b)
            joined = True
        elif i[0] in ("re", "qu"):
            q = i[1].quad if i[0] == "re" else i[1]
            out.append([(p.x, p.y) for p in (q.ul, q.ur, q.lr, q.ll)])
            joined = False
        else:
            return None
    return [r for r in out if len(r) >= 3]


def _colour(items: Sequence[Mapping[str, Any]], level: int) -> Sequence[float] | None:
    """Цвет первой заливки внутри области отсечения."""
    for q in items:
        if q["level"] <= level:
            return None
        if q.get("fill"):
            colour: Sequence[float] = q["fill"]
            return colour
    return None


def _sharpest(ring: Sequence[Pt]) -> float:
    """Наименьший угол контура, градусы."""
    pts = [q for q, p in zip(ring, [ring[-1], *ring], strict=False) if math.dist(q, p) > JOIN_PT]
    out = 180.0
    for a, p, b in zip([pts[-1], *pts], pts, [*pts[1:], pts[0]], strict=False):
        u, v = math.atan2(a[1] - p[1], a[0] - p[0]), math.atan2(b[1] - p[1], b[0] - p[0])
        out = min(out, abs((math.degrees(u - v) + 180.0) % 360.0 - 180.0))
    return out


def fill_clips(page: pymupdf.Page, mm_per_pt: float) -> list[Clip]:
    a, b, c, d, e, f = display_matrix(page)
    items = page.get_drawings(extended=True)
    out: list[Clip] = []
    for k, g in enumerate(items):
        path = g.get("items") or []
        if g["type"] != "clip" or not 1 <= len(path) <= SEGMENTS_MAX:
            continue
        colour = _colour(items[k + 1 : k + SCOPE], g["level"])
        rings = _rings(path) if colour is not None else None
        if colour is None or not rings:
            continue
        at = [[(a * x + c * y + e, b * x + d * y + f) for x, y in r] for r in rings]
        # контур внутри контура — отверстие (правило чётности)
        shape = functools.reduce(shapely.symmetric_difference, [Polygon(r).buffer(0) for r in at])
        if shape.is_empty:
            continue
        x0, y0, x1, y1 = shape.bounds
        sides = sorted(((x1 - x0) * mm_per_pt, (y1 - y0) * mm_per_pt))
        if sides[0] < WALL_MIN_MM:
            continue
        share = shape.area / ((x1 - x0) * (y1 - y0))
        sign = (
            max(colour) <= SIGN_DARK
            and len(at) == 1
            and _sharpest(at[0]) <= SIGN_ANGLE
            and SIGN_SHARE[0] < share < SIGN_SHARE[1]
            and SIGN_SIDE_MM[0] <= sides[0]
            and sides[1] <= SIGN_SIDE_MM[1]
        )
        parts = [tuple(q.exterior.coords[:-1]) for q in simple_parts(shape)]
        out.append(Clip((x0, y0, x1, y1), tuple(parts), sign))
    return list(dict.fromkeys(out))


def _same(q: Box, b: Box) -> bool:
    return all(abs(u - v) <= TOUCH_PT for u, v in zip(q, b, strict=True))


def _part(ring: Sequence[Pt]) -> WallFill:
    xs, ys = [q[0] for q in ring], [q[1] for q in ring]
    return WallFill(list(ring), (min(xs), min(ys), max(xs), max(ys)))


def visible_walls(fills: Sequence[WallFill], clips: Sequence[Clip]) -> list[WallFill]:
    """Заливки стен такими, какими они видны: без знаков отверстий, стены — по частям."""
    signs = [q for q in clips if q.sign]
    walls = [q for q in clips if not q.sign]
    out: list[WallFill] = []
    for w in fills:
        if any(_same(w.bbox, q.box) for q in signs):  # перегородка внутри отверстия остаётся
            continue
        own = next((q for q in walls if _same(w.bbox, q.box)), None)
        out += [w] if own is None else [_part(r) for r in own.parts]
    return out


def without_signs(plan: PlanInput, pdf: Path, page_index: int) -> PlanInput:
    """Лист, где стены — только их видимые части, а знаки отверстий стенами не считаются."""
    x0, y0, x1, y1 = plan.zone
    with pymupdf.open(str(pdf)) as doc:
        clips = [
            q
            for q in fill_clips(doc[page_index], plan.frame.scale)
            if q.box[2] > x0 and q.box[0] < x1 and q.box[3] > y0 and q.box[1] < y1
        ]
    if not clips:
        return plan
    fills = visible_walls(plan.page.wall_fills, clips)
    return dataclasses.replace(plan, page=dataclasses.replace(plan.page, wall_fills=fills))
