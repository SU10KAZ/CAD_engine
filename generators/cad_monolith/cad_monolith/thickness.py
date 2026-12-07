"""Толщина сложного (непрямоугольного) контура: медиана удвоенного расстояния до границы по гребню.

Только numpy, Pillow и Shapely: собственные многоугольники растрируются Pillow (не страница),
расстояние от центра каждого внутреннего пикселя до границы считает Shapely, гребень — локальные
максимумы 3×3 на numpy, затем уточнение до долей пикселя.
"""

from __future__ import annotations

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import polygons_of
from cad_monolith.params import Params

PAD_PX = 3


def _mask(parts: list[Polygon], minx: float, miny: float, res: float, w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    for part in parts:
        dr.polygon(
            [
                ((x - minx) * res + PAD_PX, (y - miny) * res + PAD_PX)
                for x, y in part.exterior.coords
            ],
            fill=255,
        )
        for r in part.interiors:
            dr.polygon(
                [((x - minx) * res + PAD_PX, (y - miny) * res + PAD_PX) for x, y in r.coords],
                fill=0,
            )
    return np.asarray(im) > 0


def _local_max(e: np.ndarray) -> np.ndarray:
    pad = np.pad(e, 1, constant_values=0.0)
    h, w = e.shape
    out = e.copy()
    for dy in range(3):
        for dx in range(3):
            np.maximum(out, pad[dy : dy + h, dx : dx + w], out=out)
    return out


def thickness_ridge(pg: BaseGeometry, k: float, p: Params) -> tuple[float, float, float] | None:
    """(медиана, p10, p90) толщины в мм по гребню расстояний до границы; None — гребня нет."""
    parts = polygons_of(pg)
    if not parts:
        return None
    minx, miny, maxx, maxy = pg.bounds
    res = p.num("thickness_raster_px_per_pt")
    w = int((maxx - minx) * res) + 2 * PAD_PX
    h = int((maxy - miny) * res) + 2 * PAD_PX
    if w * h > p.num("thickness_raster_max_px"):
        res = p.num("thickness_raster_coarse_px_per_pt")
        w = int((maxx - minx) * res) + 2 * PAD_PX
        h = int((maxy - miny) * res) + 2 * PAD_PX
    m = _mask(parts, minx, miny, res, w, h)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    pts = shapely.points((xs - PAD_PX) / res + minx, (ys - PAD_PX) / res + miny)
    boundary = shapely.union_all([q.boundary for q in parts])
    dist = shapely.distance(pts, boundary)
    e = np.zeros(m.shape, dtype=np.float64)
    e[ys, xs] = dist
    ridge = (e >= _local_max(e) - 1e-9) & (e > p.num("thickness_ridge_min_px") / res)
    ry, rx = np.nonzero(ridge)
    if rx.size == 0:
        return None
    cap = p.count("thickness_ridge_sample_max")
    if rx.size > cap:  # детерминированная прореженная выборка точек гребня: медиана устойчива
        sel = np.linspace(0, rx.size - 1, cap).astype(np.int64)
        ry, rx = ry[sel], rx[sel]
    # уточнение гребня до долей пикселя: максимум расстояния по сетке смещений в пределах пикселя
    n_sub = p.count("thickness_refine_steps")
    offs = (np.arange(n_sub) - (n_sub - 1) / 2.0) / n_sub / res if n_sub > 1 else np.zeros(1)
    best = e[ry, rx].copy()
    base_x = (rx - PAD_PX) / res + minx
    base_y = (ry - PAD_PX) / res + miny
    union = shapely.union_all(parts)
    for ox in offs:
        for oy in offs:
            if ox == 0.0 and oy == 0.0:
                continue
            q = shapely.points(base_x + ox, base_y + oy)
            inside = shapely.contains(union, q)
            d = np.where(inside, shapely.distance(q, boundary), 0.0)
            np.maximum(best, d, out=best)
    vals = 2 * best * k
    return (
        float(np.median(vals)),
        float(np.percentile(vals, 10)),
        float(np.percentile(vals, 90)),
    )
