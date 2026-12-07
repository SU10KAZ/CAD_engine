"""Элемент монолита листа (внутреннее представление) и сборка JSON-описания."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import parts_of, poly_rings, round_rings

# Классы: стена, ядро, пилон, колонна, балка, плита, отверстие плиты, фундамент, шум, не определён.
WALL = "wall"
CORE = "core"
PILLAR = "pillar"
COLUMN = "column"
BEAM = "beam"
SLAB = "slab"
SLAB_HOLE = "slab_hole"
FOUNDATION = "foundation"
OTHER = "other"
UNCLASSIFIED = "unclassified"


@dataclass
class El:
    """Элемент: геометрия в пунктах страницы, класс, признаки и допущения."""

    id: str
    cls: str
    geom: BaseGeometry
    details: dict[str, Any] = field(default_factory=dict)
    tag: dict[str, Any] = field(default_factory=dict)
    mark: dict[str, Any] | None = None

    @property
    def area_pt2(self) -> float:
        return float(self.geom.area)

    def area_m2(self, k: float | None) -> float | None:
        return None if k is None else self.geom.area * k * k / 1e6

    @property
    def is_wall_like(self) -> bool:
        return self.cls in (WALL, CORE)

    def rings(self) -> list[list[tuple[float, float]]]:
        polys = [q for q in parts_of(self.geom) if isinstance(q, Polygon)]
        return poly_rings(polys[0]) if len(polys) == 1 else []

    def out(self, frame_to_mm: Any, k: float | None) -> dict[str, Any]:
        """JSON-описание. В мм и м² — только при подтверждённом масштабе; иначе полей нет (не 0)."""
        polys = [q for q in parts_of(self.geom) if isinstance(q, Polygon) and not q.is_empty]
        rec: dict[str, Any] = {
            "id": self.id,
            "class": self.cls,
            "area_pt2": round(self.area_pt2, 2),
            "polygons_pt": [round_rings(poly_rings(q), 3) for q in polys],
        }
        if k is not None and frame_to_mm is not None:
            rec["area_m2"] = round(self.area_pt2 * k * k / 1e6, 4)
            rec["polygons_mm"] = [
                [
                    [[round(v, 1) for v in frame_to_mm(x, y)] for x, y in ring]
                    for ring in poly_rings(q)
                ]
                for q in polys
            ]
        if self.mark is not None:
            rec["mark"] = self.mark
        if self.tag:
            rec["tag"] = self.tag
        rec["details"] = self.details
        return rec
