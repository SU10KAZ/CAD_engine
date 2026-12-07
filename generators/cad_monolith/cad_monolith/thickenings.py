"""Местные утолщения плиты (капители, подушки): рамки из пунктира и подписи t=NNN."""

from __future__ import annotations

import collections
import math
from typing import Any

import shapely
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union

from cad_monolith.context import Ctx


def local_thickenings(
    ctx: Ctx, dropped: list[dict[str, Any]], parts: list[tuple[str, BaseGeometry, int]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Местные утолщения плиты (капители, подушки): рамка из пунктира (штрихи склеены в прямые) и
    подпись t=NNN, снятая с основной зоны. parts: [(id зоны, контур в pt, t зоны)]."""
    p, win, k = ctx.p, ctx.win, ctx.k
    if k is None:
        raise ValueError("местные утолщения считаются только при подтверждённом масштабе")
    segs: list[tuple[Any, Any, float]] = []
    cnt: collections.Counter[float] = collections.Counter()
    for d in ctx.drawings:
        if d["type"] != "s" or d["width"] > p.num("dash_pen_max"):
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            if not (win[0] <= a.x <= win[2] and win[1] <= a.y <= win[3]):
                continue
            length = math.hypot(a.x - b.x, a.y - b.y)
            straight = p.num("dash_straight_tol_pt")
            if (abs(a.x - b.x) < straight or abs(a.y - b.y) < straight) and p.num(
                "dash_len_min_pt"
            ) < length <= p.num("dash_len_max_pt"):
                cnt[round(length, 1)] += 1
                segs.append((a, b, length))
    if not cnt or not dropped:
        return [], {"dash_len_pt": None}
    dash = cnt.most_common(1)[0][0]
    if cnt[dash] < p.count("dash_min_count"):
        return [], {"dash_len_pt": dash, "note": "dashes_too_few"}
    horiz: dict[float, list[tuple[float, float]]] = collections.defaultdict(list)
    vert: dict[float, list[tuple[float, float]]] = collections.defaultdict(list)
    for a, b, length in segs:
        if abs(length - dash) > p.num("dash_len_tol_pt"):
            continue
        if abs(a.y - b.y) < p.num("dash_straight_tol_pt"):
            horiz[round(a.y, 1)].append((min(a.x, b.x), max(a.x, b.x)))
        else:
            vert[round(a.x, 1)].append((min(a.y, b.y), max(a.y, b.y)))
    gap, ext = p.num("dash_gap_ratio") * dash, p.num("dash_ext_ratio") * dash
    lines: list[LineString] = []
    for dct, is_h in ((horiz, True), (vert, False)):
        for c, iv in dct.items():
            iv.sort()
            runs: list[list[tuple[float, float]]] = []
            cur = [iv[0]]
            for q in iv[1:]:
                if q[0] - cur[-1][1] <= gap:
                    cur.append(q)
                else:
                    runs.append(cur)
                    cur = [q]
            runs.append(cur)
            for run in runs:
                if len(run) >= p.count("dash_run_min"):
                    a0, a1 = run[0][0] - ext, run[-1][1] + ext
                    lines.append(
                        LineString([(a0, c), (a1, c)]) if is_h else LineString([(c, a0), (c, a1)])
                    )
    if not lines:
        return [], {"dash_len_pt": dash, "note": "dashes_not_found"}
    net = unary_union(
        shapely.set_precision(MultiLineString(lines), p.num("dash_snap_precision_pt"))
    )
    lo_a, hi_a = p.nums("local_area_m2")

    def m2(a: float) -> float:
        return a * k * k / 1e6

    rects = [
        f
        for f in polygonize(net)
        if lo_a <= m2(f.area) <= hi_a
        and f.area / f.minimum_rotated_rectangle.area >= p.num("local_rect_fill_min")
    ]
    pairs = sorted(
        (
            (f.distance(Point(*dl["pt"])), ri, di)
            for ri, f in enumerate(rects)
            for di, dl in enumerate(dropped)
        ),
        key=lambda t: t[0],
    )
    out: list[dict[str, Any]] = []
    used_r: set[int] = set()
    used_d: set[int] = set()
    for dist, ri, di in pairs:
        if dist > p.num("local_label_max_pt"):
            break
        if ri in used_r or di in used_d:
            continue
        used_r.add(ri)
        used_d.add(di)
        f = rects[ri]
        zone = next(
            ((zid, t) for zid, pg, t in parts if pg.contains(f.representative_point())), None
        )
        if zone is None:
            continue
        if dropped[di]["t"] - zone[1] <= 0:
            continue
        out.append(
            {
                "zone": zone[0],
                "area_m2": round(m2(f.area), 3),
                "t_local_mm": dropped[di]["t"],
                "t_zone_mm": zone[1],
                "label_dist_pt": round(dist, 1),
                "poly_pt": [[round(x, 3), round(y, 3)] for x, y in f.exterior.coords],
            }
        )
    return out, {
        "dash_len_pt": dash,
        "rects_found": len(rects),
        "labels": len(dropped),
        "assigned": len(used_r),
    }
