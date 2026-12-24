"""Бортовые балки на листе плит: рёбра контура зоны, обведённые вторым контуром на ширине балки
(подпись «Бм<n> / bxh(h)»), и выпуклые углы между ними. Проверка рёбер по вертикалям соседнего
листа — этап сборки по уровням."""

from __future__ import annotations

import math
import re
from itertools import pairwise
from typing import Any

from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.elements import BEAM, El
from cad_monolith.geom import is_outline, line_edges


def _beam_labels(ctx: Ctx) -> list[dict[str, Any]]:
    """Подписи «Бм<n> / bxh(h)»."""
    p, win = ctx.p, ctx.win
    ws = [w[:5] for w in page_cache.words(ctx.page)]
    rx = re.compile(p.text("beam_label_regex"))
    out = []
    for w in ws:
        m = rx.fullmatch(w[4])
        if not m or not (win[0] <= w[0] <= win[2] and win[1] <= w[1] <= win[3]):
            continue
        cx = (w[0] + w[2]) / 2
        lab = [
            v
            for v in ws
            if abs((v[0] + v[2]) / 2 - cx) < p.num("beam_series_dx_pt")
            and 0 < w[1] - v[1] < p.num("beam_series_dy_pt")
            and v[4].startswith(p.text("beam_series_prefix"))
        ]
        if lab:
            out.append(
                {
                    "series": lab[0][4],
                    "b": int(m.group(1)),
                    "h": int(m.group(2)),
                    "pt": ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2),
                }
            )
    return out


def _rect(
    a: tuple[float, float], b: tuple[float, float], nx: float, ny: float, off: float
) -> Polygon:
    return Polygon([a, b, (b[0] + nx * off, b[1] + ny * off), (a[0] + nx * off, a[1] + ny * off)])


def find_beams(ctx: Ctx, zones: list[El], pens: tuple[float, ...]) -> list[El]:
    """Бортовые балки: куски полосы вдоль контура зон (рёбра и выпуклые углы) без самих зон."""
    p, k, win = ctx.p, ctx.k, ctx.win
    if k is None:
        return []
    labels_all = _beam_labels(ctx)
    if not labels_all:
        return []
    lines = []
    for d in ctx.drawings:
        if not is_outline(d) or round(d["width"], 2) not in pens:
            continue
        for it in d["items"]:
            for a, b in line_edges(it):
                if win[0] <= (a.x + b.x) / 2 <= win[2] and win[1] <= (a.y + b.y) / 2 <= win[3]:
                    lines.append(LineString([(a.x, a.y), (b.x, b.y)]))
    cover_u = unary_union(lines).buffer(p.num("beam_line_tol_pt"))
    zone_polys = {
        z.id: (Polygon(z.geom.exterior), int(z.details["t_mm"]))
        for z in zones
        if isinstance(z.geom, Polygon)
    }
    all_zones = unary_union([pg for pg, _ in zone_polys.values()])
    out: list[El] = []
    for series in sorted({lb["series"] for lb in labels_all}):
        labels = [lb for lb in labels_all if lb["series"] == series]
        rects: list[tuple[str, Polygon, dict[str, Any]]] = []
        for zid, (zpoly, _t_mm) in zone_polys.items():
            edges: list[dict[str, Any]] = []
            cs = list(zpoly.exterior.coords)
            for a, b in pairwise(cs):
                length = math.hypot(b[0] - a[0], b[1] - a[1])
                if length < p.num("beam_edge_min_pt"):
                    continue
                nx, ny = (b[1] - a[1]) / length, -(b[0] - a[0]) / length
                mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if zpoly.contains(Point(mid.x + nx, mid.y + ny)):
                    nx, ny = -nx, -ny
                seg = LineString([a, b])
                near = [
                    lb
                    for lb in labels
                    if seg.distance(Point(*lb["pt"])) <= p.num("beam_label_near_pt")
                ] or [min(labels, key=lambda lb: seg.distance(Point(*lb["pt"])))]
                near.sort(key=lambda lb: seg.project(Point(*lb["pt"])))
                pr = [seg.project(Point(*lb["pt"])) for lb in near]
                cuts = [0.0] + [(p1 + p2) / 2 for p1, p2 in pairwise(pr)] + [seg.length]
                for lab, s0, s1 in zip(near, cuts, cuts[1:], strict=False):
                    if s1 - s0 < 1e-6:
                        continue
                    off = lab["b"] / k
                    p0, p1_ = seg.interpolate(s0), seg.interpolate(s1)
                    sh = LineString(
                        [(p0.x + nx * off, p0.y + ny * off), (p1_.x + nx * off, p1_.y + ny * off)]
                    )
                    cov = sh.intersection(cover_u).length
                    if cov >= p.num("beam_cover_min") * (s1 - s0):
                        edges.append(
                            {
                                "a": (p0.x, p0.y),
                                "b": (p1_.x, p1_.y),
                                "cover_pt": cov,
                                "h": lab["h"],
                                "b_mm": lab["b"],
                                "normal": (nx, ny),
                            }
                        )
            for e in edges:
                rects.append(
                    (
                        zid,
                        _rect(e["a"], e["b"], e["normal"][0], e["normal"][1], e["b_mm"] / k),
                        {
                            "kind": "edge",
                            "h_mm": e["h"],
                            "b_mm": e["b_mm"],
                            "edge_length_m": round(e["cover_pt"] * k / 1000, 3),
                        },
                    )
                )
            ring = orient(Polygon(zpoly.exterior), 1.0)
            ccs = list(ring.exterior.coords)[:-1]
            n = len(ccs)
            for i in range(n):
                v, p0_, p1c = ccs[i], ccs[i - 1], ccs[(i + 1) % n]
                d1, d2 = (v[0] - p0_[0], v[1] - p0_[1]), (p1c[0] - v[0], p1c[1] - v[1])
                sin_turn = (d1[0] * d2[1] - d1[1] * d2[0]) / (
                    math.hypot(*d1) * math.hypot(*d2) + 1e-9
                )
                if sin_turn < p.num("beam_corner_sin_min"):
                    continue
                tol = p.num("beam_corner_node_tol_pt")
                e_in = [
                    e
                    for e in edges
                    if min(
                        math.hypot(e["a"][0] - v[0], e["a"][1] - v[1]),
                        math.hypot(e["b"][0] - v[0], e["b"][1] - v[1]),
                    )
                    < tol
                ]

                def along(e: dict[str, Any], d: tuple[float, float]) -> bool:
                    dx, dy = e["b"][0] - e["a"][0], e["b"][1] - e["a"][1]
                    m = math.hypot(dx, dy) * math.hypot(*d)
                    return (
                        abs(dx * d[0] + dy * d[1]) / m > p.num("beam_parallel_cos_min")
                        if m
                        else False
                    )

                e1 = [e for e in e_in if along(e, d1)]
                e2 = [e for e in e_in if along(e, d2)]
                if not e1 or not e2:
                    continue
                off = e1[0]["b_mm"] / k
                n1, n2 = e1[0]["normal"], e2[0]["normal"]
                sq = Polygon(
                    [
                        v,
                        (v[0] + n1[0] * off, v[1] + n1[1] * off),
                        (v[0] + (n1[0] + n2[0]) * off, v[1] + (n1[1] + n2[1]) * off),
                        (v[0] + n2[0] * off, v[1] + n2[1] * off),
                    ]
                )
                rects.append(
                    (zid, sq, {"kind": "corner", "h_mm": e1[0]["h"], "b_mm": e1[0]["b_mm"]})
                )
        taken: BaseGeometry | None = None
        for zid, poly, meta in rects:
            g = poly.difference(all_zones)
            if taken is not None:
                g = g.difference(taken)
            if g.is_empty:
                continue
            taken = g if taken is None else unary_union([taken, g])
            details = {
                **meta,
                "series": series,
                "zone": zid,
                "slab_t_mm": zone_polys[zid][1],
                "vertical_check": "pending_neighbour_sheets",
            }
            out.append(El(f"b{len(out)}", BEAM, g, details))
    return out
