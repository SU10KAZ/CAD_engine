"""Компонента монолита листа вертикалей и сборка из неё элементов с классом по форме."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shapely.geometry.base import BaseGeometry

from cad_monolith.classify import classify_shape
from cad_monolith.context import Ctx
from cad_monolith.elements import COLUMN, OTHER, PILLAR, UNCLASSIFIED, WALL, El


@dataclass
class Comp:
    """Связная компонента монолита: контур, метка источника и грани контура внутри неё."""

    poly: BaseGeometry
    tag: dict[str, Any] | None = None
    faces: list[BaseGeometry] = field(default_factory=list)


def build_elements(
    comps: list[Comp], ctx: Ctx, prefix: str, with_thickness: bool = True
) -> list[El]:
    p, k = ctx.p, ctx.k
    els: list[El] = []
    for i, c in enumerate(
        sorted(comps, key=lambda c: (round(c.poly.centroid.y / 50), c.poly.centroid.x))
    ):
        pg = c.poly
        tag = dict(c.tag) if c.tag else {}
        if k is None:
            els.append(El(f"{prefix}{i}", UNCLASSIFIED, pg, {}, tag))
            continue
        cls, info = classify_shape(pg, k, p, with_thickness)
        if tag.get("wall_remainder") and cls in (COLUMN, PILLAR):
            info["class_by_shape"] = cls
            cls = WALL
        if pg.area * k * k / 1e6 < p.num("noise_area_m2"):
            cls = OTHER
        els.append(El(f"{prefix}{i}", cls, pg, info, tag))
    return els
