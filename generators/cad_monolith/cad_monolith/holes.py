"""Признаки отверстий и вырезов плиты, видимые на самом листе: знак отверстия, текст «отв»,
совпадение с другой зоной листа. Покрытие вертикалями соседних листов — этап сборки по уровням."""

from __future__ import annotations

from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.elements import El


def classify_holes(ctx: Ctx, zones: list[El], holes: list[El]) -> None:
    """Признаки отверстий, видимые на листе: знак, текст «отв», совпадение с другой зоной."""
    p, win = ctx.p, ctx.win
    fills: list[Point] = []
    gray_lo, gray_hi = p.nums("sign_gray_range")
    for d in ctx.drawings:
        if d["type"] not in ("f", "fs") or not d["fill"]:
            continue
        f = d["fill"]
        gray = (
            abs(f[0] - f[1]) < p.num("sign_gray_tol")
            and abs(f[1] - f[2]) < p.num("sign_gray_tol")
            and gray_lo <= f[0] <= gray_hi
        )
        red = (
            f[0] > p.num("sign_red_min")
            and f[1] < p.num("sign_red_max")
            and f[2] < p.num("sign_red_max")
        )
        if not (gray or red):
            continue
        n = len(d["items"])
        lo, hi = (
            (p.count("sign_red_items_min"), p.count("sign_items_max"))
            if red
            else (
                p.count("sign_gray_items_min"),
                p.count("sign_items_max"),
            )
        )
        if not lo <= n <= hi:
            continue
        r = d["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if win[0] <= cx <= win[2] and win[1] <= cy <= win[3]:
            fills.append(Point(cx, cy))
    ftree = STRtree(fills) if fills else None
    prefix = p.text("hole_text_prefix")
    words = [w for w in page_cache.words(ctx.page) if w[4].lower().startswith(prefix)]
    zone_rings = {z.id: Polygon(z.geom.exterior) for z in zones if isinstance(z.geom, Polygon)}
    tol = p.num("sign_inside_tol_pt")
    for h in holes:
        g = h.geom
        gb = g.buffer(tol)
        n_sym = 0
        if ftree is not None:
            n_sym = sum(
                1 for i in ftree.query(gb, predicate="intersects") if gb.contains(fills[int(i)])
            )
        gt = g.buffer(p.num("hole_text_reach_pt"))
        n_otv = sum(1 for w in words if gt.contains(Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)))
        other = None
        for zid, zp in zone_rings.items():
            if zid == h.details["zone"]:
                continue
            ov = g.intersection(zp).area / g.area if g.area else 0.0
            if ov >= p.num("hole_zone_overlap_min"):
                other = {"zone": zid, "overlap": round(ov, 3)}
                break
        if other:
            sheet_class = "other_zone"
        elif n_sym >= 1 or n_otv >= 1:
            sheet_class = "opening_sign"
        else:
            sheet_class = "undetermined"
        h.details.update(
            {
                "sheet_class": sheet_class,
                "symbol_fills": n_sym,
                "text_otv": n_otv,
                "other_zone": other,
            }
        )
