"""Участки толщины и балки линейного плана — добавка к уже принятым контурам листа.

Плита, вертикали, отверстия и спорные места не меняются: новые элементы только дописываются.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from shapely import union_all
from shapely.errors import ShapelyError
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith import hidden_supports, marked_parts, page_cache, plan_beams, plate_zones
from cad_monolith.context import Ctx
from cad_monolith.elements import BEAM, FOUNDATION, SLAB, El
from cad_monolith.geom import polygons_of
from cad_monolith.sheet_marks import Seg, Thin, rows, segments, thickness_notes

ZONE = "zone"
UNRESOLVED_ZONE = "unresolved_zone"
_VERTICAL = ("vertical", "column", "wall", "pillar")
# Выноска к балке по краю плиты заходит за контур на ширину линии и вылет.
_FIELD_PT = 30.0
# Без принятой плиты поле плана — окно осей с выпуском перекрытия.
_WINDOW_PT = 60.0


def _cover(items: Sequence[El], *classes: str) -> BaseGeometry:
    return union_all([el.geom for el in items if el.cls in classes])


def zone_items(plate: plate_zones.Plate, k: float) -> list[El]:
    """Участки и неясные зоны плиты элементами листа."""
    return [
        El(f"{prefix}{i}", cls, zone.shape, plate_zones.record(zone, plate, k))
        for prefix, cls, zones in (
            ("z", ZONE, plate.zones),
            ("uz", UNRESOLVED_ZONE, plate.unresolved),
        )
        for i, zone in enumerate(zones, 1)
    ]


def _plate(
    ctx: Ctx, items: Sequence[El], walls: BaseGeometry, segs: Sequence[Seg], k: float
) -> plate_zones.Plate:
    plate = _cover(items, SLAB, FOUNDATION)
    if plate.is_empty:
        return plate_zones.Plate(plate)
    notes = thickness_notes(
        page_cache.words(ctx.page), re.compile(ctx.p.text("label_t_regex")), Thin(segs, walls)
    )
    layered = page_cache.drawings(ctx.page, extended=True)
    slabs = [el.geom for el in items if el.cls in (SLAB, FOUNDATION)]
    return plate_zones.find(plate, walls, segs, layered, notes, k, slabs)


def _log_plates(ctx: Ctx, items: Sequence[El], found: plate_zones.Plate) -> None:
    ctx.log["thickness"] = plate_zones.summary(found)
    ctx.log["plates"] = {
        el.id: plate_zones.origin(el.geom, found) for el in items if el.cls in (SLAB, FOUNDATION)
    }


def log_plates(ctx: Ctx, items: Sequence[El], pen: float, k: float) -> None:
    """Только толщины плит вида: участки остаются без масок, их число пишется рядом."""
    walls = _cover(items, *_VERTICAL)
    try:
        found = _plate(ctx, items, walls, segments(ctx.drawings, pen), k)
        _log_plates(ctx, items, found)
    except (ArithmeticError, LookupError, ValueError, ShapelyError) as error:
        ctx.log["zone_beams_failed"] = type(error).__name__


def extract(ctx: Ctx, items: Sequence[El], pen: float, k: float) -> list[El]:
    """Отказ добавки принятых контуров не отменяет."""
    try:
        return _extract(ctx, items, pen, k)
    except (ArithmeticError, LookupError, ValueError, ShapelyError) as error:
        ctx.log["zone_beams_failed"] = type(error).__name__
        return []


def _extract(ctx: Ctx, items: Sequence[El], pen: float, k: float) -> list[El]:
    """pen — перо штриховки листа: от него считаются доли толстых и средних линий."""
    walls, plate = _cover(items, *_VERTICAL), _cover(items, SLAB, FOUNDATION)
    segs = segments(ctx.drawings, pen)
    found = _plate(ctx, items, walls, segs, k)
    result = zone_items(found, k)
    field = (
        union_all([Polygon(g.exterior) for g in polygons_of(plate)]).buffer(_FIELD_PT)
        if not plate.is_empty
        else box(*ctx.win).buffer(_WINDOW_PT)
    )
    beams, missed = plan_beams.find(rows(page_cache.blocks(ctx.page)), segs, walls, field, k)
    marked, _, unseen = marked_parts.beams(ctx.page.parent, ctx.page, field, segs, k, walls)
    beams += [b for b in marked if not any(plan_beams.overlaps(b.shape, o.shape) for o in beams)]
    below = union_all(hidden_supports.find([b.shape for b in beams], segs, walls, k))
    result += [
        El(f"bm{i}", BEAM, shape, details)
        for i, (shape, details) in enumerate(plan_beams.elements(beams, found, k, below), 1)
    ]
    _log_plates(ctx, items, found)
    ctx.log["beams"] = {
        **plan_beams.summary([el.details for el in result if el.cls == BEAM]),
        "labels_without_beam": [
            {"text": note.text, "reason": why, "label_pt": [round(v, 1) for v in note.box.bounds]}
            for note, why in missed
        ],
        **({"marks_without_beam": unseen} if unseen else {}),
    }
    return result
