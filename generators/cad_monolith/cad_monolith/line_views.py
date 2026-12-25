"""Лист линейных схем с несколькими планами: у каждого плана своя сетка, рамка и штриховка.

Лист с одним планом сюда не попадает. Общего масштаба и общих осей у листа нет: проход по рамкам
пишет сетку каждого вида, а маски строятся по видам, когда размерами подтверждён масштаб каждого.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pymupdf
from shapely.errors import ShapelyError
from shapely.geometry import MultiPoint, box
from shapely.geometry.base import BaseGeometry

from cad_monolith import line_plans, page_cache, zone_beams
from cad_monolith.axes import Axes, Window
from cad_monolith.context import Ctx
from cad_monolith.elements import El
from cad_monolith.hatch_family import HatchStyle, leading_style, same_family, upright
from cad_monolith.params import Params
from cad_monolith.plan_regions import Region

UNREAD = "unread_plan"
OUTSIDE = "plan_outside_region"
SHARED = "shared_region"
EMPTY = "region_without_plan"


def _region_window(page: pymupdf.Page, bounds: Region) -> Window:
    w, h = page.rect.width, page.rect.height
    rect = pymupdf.Rect(bounds[0] * w, bounds[1] * h, bounds[2] * w, bounds[3] * h)
    clip = rect * page.derotation_matrix
    return clip.x0, clip.y0, clip.x1, clip.y1


def _marks_reach(grid: Axes) -> BaseGeometry:
    """Кружки марок сетки. Перебор складывает и ряды разных планов: такие марки в двух рамках."""
    points = [(v, grid.row_ys[0]) for v in grid.x_by_num.values()]
    points += [(grid.col_xs[0], v) for v in grid.y_by_let.values()]
    if grid.rotation_deg == 90:
        points = [(y, x) for x, y in points]
    return MultiPoint(points)


def _owners(shape: BaseGeometry, windows: Sequence[Window]) -> list[int]:
    return [i for i, w in enumerate(windows) if box(*w).covers(shape)]


def _match(
    plans: Sequence[line_plans.Plan], unread: Sequence[Axes], windows: Sequence[Window],
    *, partial: bool,
) -> list[line_plans.Plan | None] | str:
    """План каждой рамки. Все или ни одного; с `partial` рамка непрочитанного плана пуста."""
    if unread and not partial:
        return UNREAD
    found: list[line_plans.Plan | None] = [None] * len(windows)
    for plan in plans:
        own = _owners(box(*plan.net), windows)
        if len(own) != 1:
            return OUTSIDE
        if found[own[0]] is not None:
            return SHARED
        found[own[0]] = plan
    # Непрочитанный план в рамке прочитанного отметить нечем: рамка у них одна.
    if any(found[i] is not None for grid in unread for i in _owners(_marks_reach(grid), windows)):
        return SHARED
    if not partial and None in found:
        return EMPTY
    return found


def axes_record(axes: Axes) -> dict[str, object]:
    return {
        "x_pt": {axes.digit_label(n): round(v, 3) for n, v in sorted(axes.x_by_num.items())},
        "y_pt": {axes.letter_label(s): round(v, 3) for s, v in sorted(axes.y_by_let.items())},
        "rotation_deg": axes.rotation_deg,
    }


def frame_record(plan: line_plans.Plan) -> dict[str, list[float]]:
    """Рамка плана в исходных pt: вся область марок, сетка осей и окно поиска штриховки."""
    return {"clip": list(plan.clip), "net": list(plan.net), "window": list(plan.window)}


def _candidate(roi: int, bounds: Region, plan: line_plans.Plan | None) -> dict[str, object]:
    base: dict[str, object] = {"roi": roi, "bounds_norm": list(bounds)}
    if plan is None or plan.axes.building_suffix is None:
        return {**base, "axes": None, "building_axes": {}, "reason": "Сетка плана не прочитана"}
    grid = axes_record(plan.axes)
    marks = {*plan.axes.x_labels.values(), *plan.axes.y_labels.values()}
    return {
        **base, "axes": grid, "building_axes": {plan.axes.building_suffix: grid},
        "line_confirmed_marks": sorted(marks), "line_frame": frame_record(plan),
    }


def region_views(
    page: pymupdf.Page, p: Params, regions: Sequence[Region], *, partial: bool = False,
) -> dict[str, object] | None:
    """Диагностика видов листа с несколькими планами; None — обычный лист, прежний путь.

    `partial` показывает прочитанные планы и помечает рамку непрочитанного. По умолчанию
    непрочитанный план отменяет весь лист, причина остаётся в `line_views`.
    """
    if len(regions) < 2 or not line_plans.is_line_plan(page):
        return None
    unread: list[Axes] = []
    try:
        if line_plans.locate(page, p) is not None:
            return None
        plans = line_plans.locate_views(page, p, unread=unread)
    except (ArithmeticError, LookupError, RuntimeError, ValueError, ShapelyError) as exc:
        # Сбой чтения планов не отменяет уже готовую диагностику рамок листа.
        return {"line_views": {"refused": f"{type(exc).__name__}: {exc}"[:200]}}
    if not plans or len(plans) + len(unread) < 2:
        return None
    note: dict[str, object] = {
        "read": len(plans),
        "unread": [[*grid.x_labels.values(), *grid.y_labels.values()] for grid in unread],
    }
    found = _match(plans, unread, [_region_window(page, r) for r in regions], partial=partial)
    if isinstance(found, str):
        return {"line_views": {**note, "refused": found}}
    return {
        "line_views": note,
        "region_candidates": [
            _candidate(i, bounds, plan)
            for i, (bounds, plan) in enumerate(zip(regions, found, strict=True), 1)
        ],
    }


@dataclass(frozen=True)
class Family:
    """Общая штриховка вертикалей однотипных листов корпуса, угол — в видимом положении."""

    building: str
    style: HatchStyle
    pages: tuple[int, ...]

    def out(self) -> dict[str, object]:
        style = self.style
        return {
            "building": self.building, "pen": style.pen, "angle": style.angle,
            "color": list(style.color), "pages": list(self.pages),
        }


def families(doc: pymupdf.Document, plans: Mapping[int, line_plans.Plan | None]) -> list[Family]:
    """Согласованные стили тома. Листы разного поворота сравниваются в видимом положении."""
    pages: dict[tuple[str, HatchStyle], set[int]] = defaultdict(set)
    for n, plan in plans.items():
        if plan and plan.style and plan.axes.building_suffix:
            style = upright(plan.style, doc[n - 1].rotation)
            pages[plan.axes.building_suffix, style].update(plan.peers)
    return [Family(b, style, tuple(sorted(found))) for (b, style), found in pages.items()]


def view_style(
    own: HatchStyle | None, building: str | None, rotation: int, known: Sequence[Family],
) -> tuple[HatchStyle | None, tuple[int, ...]]:
    """Стиль вида, если он совпал с единственным семейством своего корпуса."""
    fits = [f for f in known if f.building == building]
    if own is None or len(fits) != 1 or not same_family(upright(own, rotation), fits[0].style):
        return None, ()
    return own, fits[0].pages


def view_masks(
    page: pymupdf.Page, plan: line_plans.Plan, k: float, params: Params, base: Params,
    known: Sequence[Family], others: Sequence[Window], title: str | None,
) -> tuple[list[El], dict[str, object]]:
    """Маски одного плана листа. Стиль голосует на базовых параметрах, как у листов тома."""
    drawings = page_cache.drawings(page)
    own = leading_style(Ctx(page, base, drawings, plan.window, k, None))
    style, peers = view_style(own, plan.axes.building_suffix, page.rotation, known)
    # Заголовок не прочитан — тип вида неизвестен: чужой заголовок листа его не заменяет.
    ctx = Ctx(page, params, drawings, plan.window, k, None, title=title or " ")
    items = line_plans.extract(ctx, replace(plan, style=style, peers=peers), k)
    # Штриховка ищется по всему листу, соседний план рядом с сеткой даёт спорные контуры.
    foreign = [box(*net) for net in others]
    kept: list[El] = []
    for item in items:
        if not any(item.geom.intersects(net) for net in foreign):
            kept.append(item)
        elif item.cls not in ("review", "stairs"):
            raise ValueError("overlapping_views")
    ctx.log["other_view_contours"] = len(items) - len(kept)
    if style and kept:
        zone_beams.log_plates(ctx, kept, style.pen, k)
    return kept, ctx.log
