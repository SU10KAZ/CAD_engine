"""Класс элемента по форме: прямоугольный — по отношению сторон, остальное — «стена»; толщина."""

from __future__ import annotations

from typing import Any

from shapely.geometry.base import BaseGeometry

from cad_monolith.elements import COLUMN, PILLAR, WALL
from cad_monolith.geom import min_rect
from cad_monolith.params import Params
from cad_monolith.thickness import thickness_ridge


def snap_nominal(t_mm: float, p: Params) -> int:
    best = min(p.nums("thickness_nominals_mm"), key=lambda n: abs(n - t_mm))
    return round(best)


def classify_shape(
    pg: BaseGeometry, k: float, p: Params, with_thickness: bool = True
) -> tuple[str, dict[str, Any]]:
    """(класс, детали) по форме; `pg` — в пунктах, `k` — мм на пт."""
    lpt, tpt, _ = min_rect(pg)
    fill = pg.area / (lpt * tpt) if lpt * tpt else 0.0
    length, thick = lpt * k, tpt * k
    info: dict[str, Any] = {
        "rect_L_mm": round(length),
        "rect_T_mm": round(thick),
        "rect_fill": round(fill, 3),
    }
    has_holes = any(len(q.interiors) for q in getattr(pg, "geoms", [pg]))
    if fill >= p.num("rect_fill_min") and not has_holes:
        ratio = length / thick if thick else 99.0
        info["ratio"] = round(ratio, 2)
        if ratio <= p.num("column_ratio_max"):
            cls = COLUMN
        elif ratio <= p.num("pillar_ratio_max"):
            cls = PILLAR
        else:
            cls = WALL
        info["thickness_raw_mm"] = round(thick, 1)
        info["thickness_method"] = "min_rotated_rect"
    else:
        cls = WALL
        info["complex"] = True
        if with_thickness:
            t = thickness_ridge(pg, k, p)
            if t:
                info["thickness_raw_mm"] = round(t[0], 1)
                info["thickness_p10_p90_mm"] = [round(t[1]), round(t[2])]
                info["thickness_method"] = "ridge_median"
    if "thickness_raw_mm" in info:
        info["thickness_nominal_mm"] = snap_nominal(info["thickness_raw_mm"], p)
    return cls, info
