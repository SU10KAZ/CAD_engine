"""Места у стены МОП: щиты и шкафы, ровная стена без дверей под ними, кто кому мешает."""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Polygon

from cad_eom import geo
from cad_eom.model import Pt
from cad_eom.site import Site
from cad_mep.dxfin import Door

WALL_SAMPLE_MM = 50.0  # шаг проверки ровной стены под корпусом
DOOR_WALL_MM = 400.0  # проём двери той же стены — не глубже этого от лицевой грани
FRONT_MM = 1000.0  # место перед корпусом: с той же стороны коридора его ничем не закрывают


@dataclass(frozen=True)
class Spot:
    """Щит или шкаф у стены: точка лицевой грани напротив середины корпуса, нормаль в помещение,
    половина ширины и глубина корпуса, мм."""

    face: Pt
    normal: Pt
    half_mm: float
    depth_mm: float

    def body(self) -> Polygon:
        t = geo.perp(self.normal)
        a, b = geo.add(self.face, t, -self.half_mm), geo.add(self.face, t, self.half_mm)
        return Polygon(
            [a, b, geo.add(b, self.normal, self.depth_mm), geo.add(a, self.normal, self.depth_mm)]
        )


def clash(a: Spot, b: Spot, gap: float) -> bool:
    """Мешают друг другу: с одной стороны коридора — ближе gap вдоль стены, даже если грани на
    разной глубине; с разных сторон — пересекаются корпусами."""
    if geo.dot(a.normal, b.normal) > 0.7:
        v = geo.sub(b.face, a.face)
        if abs(geo.dot(v, a.normal)) > FRONT_MM:
            return False
        along = abs(geo.dot(v, geo.perp(a.normal)))
        return along < a.half_mm + b.half_mm + gap - 1e-6
    return bool(a.body().intersection(b.body()).area > 1.0)


def _opens_to(s: Site, d: Door, comp: int) -> bool:
    """Дверь выходит в помещение comp (проверяются обе её стороны)."""
    n = d.normal()
    return any(
        geo.comp_at(s.m, geo.add(d.mid, n, sgn * k)) == comp
        for sgn in (1.0, -1.0)
        for k in (150.0, 250.0, 350.0)
    )


def clear_wall(s: Site, spot: Spot, comp: int, door_clear: float) -> bool:
    """Под всей шириной корпуса — ровная стена помещения comp, и он не ближе door_clear к проёму
    двери — в той же стене или в поперечной."""
    p = s.p
    t = geo.perp(spot.normal)
    back = (-spot.normal[0], -spot.normal[1])
    tol = p.num("wall_flat_tol_mm")
    n = max(2, math.ceil(2 * spot.half_mm / WALL_SAMPLE_MM))
    for i in range(n + 1):
        at = geo.add(spot.face, t, -spot.half_mm + 2 * spot.half_mm * i / n)
        f = geo.face_along(s.m, comp, geo.add(at, spot.normal, 300.0), back, 600.0)
        if f is None or abs(geo.dot(geo.sub(f, spot.face), spot.normal)) > tol:
            return False
    reach, body = spot.half_mm + door_clear, spot.body()
    for d in s.doors:
        depth = geo.dot(geo.sub(d.mid, spot.face), spot.normal)
        if not -DOOR_WALL_MM <= depth <= tol or abs(geo.dot(geo.unit(geo.sub(d.b, d.a)), t)) < 0.7:
            # дверь в другой стене мешает, только если она выходит в это же помещение
            if LineString([d.a, d.b]).distance(body) < door_clear and _opens_to(s, d, comp):
                return False
            continue
        a, b = sorted(geo.dot(geo.sub(q, spot.face), t) for q in (d.a, d.b))
        if a < reach and b > -reach:
            return False
    return True
