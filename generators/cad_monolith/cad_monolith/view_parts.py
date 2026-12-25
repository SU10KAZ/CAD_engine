"""Участки толщины, балки и капители вида плиты — добавка к принятым маскам вида.

Плита, вертикали, отверстия и спорные места не меняются. Подписи «t=…» и марки читаются первыми:
без них вид не разбирается.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pymupdf
from shapely import union_all
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith import marked_parts, page_cache, plan_beams, plate_zones, schedule
from cad_monolith.capitals import Capital
from cad_monolith.elements import BEAM, El
from cad_monolith.params import Params
from cad_monolith.sheet_marks import Seg, Thin, segments, thickness_notes
from cad_monolith.zone_beams import zone_items


@dataclass
class Parts:
    items: list[El] = field(default_factory=list)
    capitals: list[Capital] = field(default_factory=list)
    log: dict[str, Any] = field(default_factory=dict)


def _pen(paths: Sequence[dict[str, Any]]) -> float | None:
    """Самое ходовое перо листа: им чертят размеры, оси и рамки подписей."""
    length: dict[float, float] = defaultdict(float)
    for s in segments(paths, 1.0):
        if s.gray <= 0.1:
            length[round(s.pen, 2)] += s.line.length
    return max(length, key=lambda pen: length[pen], default=None)


def extract(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    allowed: BaseGeometry,
    slabs: Sequence[Polygon],
    uprights: Sequence[Polygon],
    params: Params,
    k: float,
) -> Parts:
    pattern = re.compile(params.text("label_t_regex"))
    words = [w for w in page_cache.words(page) if allowed.contains(Polygon.from_bounds(*w[:4]))]
    labelled = any(pattern.fullmatch(w[4]) for w in words)
    if not labelled and not schedule.legend(page):
        return Parts()
    layered = page_cache.drawings(page, extended=True)
    paths = [p for p in layered if p["type"] not in ("clip", "group")]
    pen = _pen(paths)
    if pen is None:
        return Parts()
    segs = [s for s in segments(paths, pen) if allowed.intersects(s.line)]
    walls, slab = union_all(list(uprights)), union_all(list(slabs))
    notes = thickness_notes(words, pattern, Thin(segs, walls))
    plate = plate_zones.find(slab, walls, segs, layered, notes, k, slabs)
    result = Parts(zone_items(plate, k))
    result.log["thickness"] = plate_zones.summary(plate)
    result.log["plates"] = [plate_zones.origin(g, plate) for g in slabs]
    whole = marked_parts.sealed(plate, k)
    marked = marked_parts.capitals(doc, page, allowed, segs, whole, k)
    if marked.capitals or marked.missed:
        result.capitals = marked.capitals
        result.log["marked_capitals"] = marked_parts.summary(marked)
    _beams(doc, page, allowed, segs, whole, k, result)
    return result


def _beams(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    allowed: BaseGeometry,
    segs: Sequence[Seg],
    plate: plate_zones.Plate,
    k: float,
    result: Parts,
) -> None:
    found, supports, missed = marked_parts.beams(doc, page, allowed, segs, k)
    if not found and not missed:
        return
    records: list[dict[str, Any]] = []
    for i, (shape, details) in enumerate(
        plan_beams.elements(found, plate, k, union_all(supports)), 1
    ):
        records.append(details)
        result.items.append(El(f"bm{i}", BEAM, shape, details))
    result.log["beams"] = plan_beams.summary(records) | {"marks_without_beam": missed}
