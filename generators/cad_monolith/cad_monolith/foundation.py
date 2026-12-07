"""Фундаментная плита: зоны — серые заливки плана (одна заливка на отметку), толщина — из подписей
«отметка / t=» или «толщ. плиты NNN мм» внутри зоны. Клипы листа не применяются. Белая заливка
поверх серой «стирает» зону (порядок рисования). Если на листе остались подписи толщины вне серых
заливок (незалитые зоны фундаментной плиты, напр. t=600), выполняется добор по замкнутому внешнему
контуру линий."""

from __future__ import annotations

import collections
import math
import re
from typing import Any, Final

import shapely
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from cad_monolith.context import Ctx
from cad_monolith.elements import FOUNDATION, El
from cad_monolith.geom import parts_of, path_polygon

_MULTILINE_SLAB_T_RE: Final = re.compile(
    r"(?:толщ\.|тщ\.)\s*плиты\s*(\d{2,4})(?:\s*мм)?", re.IGNORECASE
)


def _find_foundation_labels(ctx: Ctx) -> list[dict[str, Any]]:
    p, win = ctx.p, ctx.win
    ws = [(w[0], w[1], w[2], w[3], str(w[4])) for w in ctx.page.get_text("words")]
    rt = re.compile(p.text("label_t_regex"))
    re_elev = re.compile(p.text("label_elev_regex_foundation"))
    dx_lim = p.num("label_elev_dx_pt")
    dy_lim = p.num("label_elev_dy_pt")
    rot90 = ctx.frame is not None and ctx.frame.rotation_deg == 90

    def _nearest_elev(cx: float, cy: float) -> str | None:
        hits: list[tuple[float, str]] = []
        for e in ws:
            if not re_elev.fullmatch(e[4]):
                continue
            ex, ey = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
            if rot90:
                if abs(ey - cy) < dx_lim * 1.5 and 0 < cx - ex < dy_lim * 1.5:
                    hits.append((abs(cx - ex) + abs(ey - cy), e[4]))
            else:
                if abs(ex - cx) < dx_lim and 0 < cy - ey < dy_lim:
                    hits.append((abs(cy - ey) + abs(ex - cx), e[4]))
        return min(hits)[1] if hits else None

    labs: list[dict[str, Any]] = []
    seen_pts: list[tuple[float, float]] = []
    for w in ws:
        m = rt.fullmatch(w[4])
        if m and win[0] <= w[0] <= win[2] and win[1] <= w[1] <= win[3]:
            cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            labs.append({"t": int(m.group(1)), "elev": _nearest_elev(cx, cy), "pt": (cx, cy)})
            seen_pts.append((cx, cy))

    # Многословные подписи («тщ. плиты 1600 мм», «толщ. плиты 900 мм»)
    for b in ctx.page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            spans = line.get("spans") or []
            if not spans:
                continue
            text = "".join(s["text"] for s in spans).strip()
            m = _MULTILINE_SLAB_T_RE.search(text)
            if not m:
                continue
            bb = line["bbox"]
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if not (win[0] <= cx <= win[2] and win[1] <= cy <= win[3]):
                continue
            if any(math.hypot(cx - sx, cy - sy) < 10.0 for sx, sy in seen_pts):
                continue
            labs.append({"t": int(m.group(1)), "elev": _nearest_elev(cx, cy), "pt": (cx, cy)})
            seen_pts.append((cx, cy))
    return labs


def _recover_unfilled_zones(
    ctx: Ctx,
    orphan_labs: list[dict[str, Any]],
    existing_union: BaseGeometry | None,
    min_a: float,
    start_idx: int,
) -> list[El]:
    """Добор незалитых зон фундаментной плиты по замкнутым контурам линий в окне плана."""
    if not orphan_labs:
        return []
    p, win, k = ctx.p, ctx.win, ctx.k
    slack = p.num("foundation_win_slack_pt")

    def m2(a: float) -> float | None:
        return None if k is None else a * k * k / 1e6

    # Собираем линии контура по перьям (от толстых к средним, исключая мелкий текст/штриховку)
    by_pen: dict[float, list[LineString]] = collections.defaultdict(list)
    for d in ctx.drawings:
        if d["type"] != "s":
            continue
        w = round(float(d.get("width") or 0.0), 2)
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1], it[2]
            elif it[0] == "re":
                r = it[1]
                pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                if (
                    win[0] - slack <= cx <= win[2] + slack
                    and win[1] - slack <= cy <= win[3] + slack
                ):
                    for idx in range(4):
                        by_pen[w].append(LineString([pts[idx], pts[(idx + 1) % 4]]))
                continue
            else:
                continue
            mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
            if (
                win[0] - slack <= mx <= win[2] + slack
                and win[1] - slack <= my <= win[3] + slack
                and math.hypot(b.x - a.x, b.y - a.y) >= 2.0
            ):
                by_pen[w].append(LineString([(a.x, a.y), (b.x, b.y)]))

    if not by_pen:
        return []

    # Пробуем сначала толстые перья (>= 0.4 pt), затем все перья, чтобы найти замкнутую грань
    thick_segs = [s for w, ss in by_pen.items() if w >= 0.4 for s in ss]
    all_segs = [s for ss in by_pen.values() for s in ss]
    prec = p.num("slab_snap_precision_pt")

    recovered_faces: dict[int, tuple[BaseGeometry, list[dict[str, Any]]]] = {}
    remaining = list(orphan_labs)
    for seg_pool in (thick_segs, all_segs):
        if not remaining or not seg_pool:
            continue
        net = unary_union(shapely.set_precision(MultiLineString(seg_pool), prec))
        faces = list(polygonize(net))
        if not faces:
            continue
        tr = STRtree(faces)
        still_left: list[dict[str, Any]] = []
        for lb in remaining:
            pt = Point(*lb["pt"])
            hits = [int(i) for i in tr.query(pt, predicate="within")]
            if not hits:
                still_left.append(lb)
                continue
            # Берём наименьшую по площади грань, содержащую подпись (но >= min_a)
            cand_faces: list[BaseGeometry] = []
            for hi in hits:
                fg: BaseGeometry = faces[hi]
                if existing_union is not None and not existing_union.is_empty:
                    fg = fg.difference(existing_union)
                for part in parts_of(fg):
                    if part.contains(pt):
                        area_ok = (
                            (m2(part.area) or 0.0) >= min_a
                            if k is not None
                            else part.area >= 50.0
                        )
                        if area_ok:
                            cand_faces.append(part)
            if not cand_faces:
                still_left.append(lb)
                continue
            best = min(cand_faces, key=lambda g: g.area)
            key_id = hash(
                (round(best.area, 1), round(best.centroid.x, 1), round(best.centroid.y, 1))
            )
            if key_id not in recovered_faces:
                recovered_faces[key_id] = (best, [])
            recovered_faces[key_id][1].append(lb)
        remaining = still_left

    out: list[El] = []
    for j, (poly, lbs) in enumerate(recovered_faces.values()):
        tc = collections.Counter(lb["t"] for lb in lbs)
        t = tc.most_common(1)[0][0] if tc else None
        elv = collections.Counter(lb["elev"] for lb in lbs if lb["elev"])
        details: dict[str, Any] = {
            "elevation": elv.most_common(1)[0][0] if elv else None,
            "t_mm": t,
            "fill_gray": None,
            "unfilled_outline_zone": True,
            "labels_inside": {str(kk): vv for kk, vv in tc.items()},
        }
        if k is not None:
            details["area_net_m2"] = round(m2(poly.area) or 0.0, 3)
        out.append(
            El(
                f"f{start_idx}.{j}",
                FOUNDATION,
                poly,
                details,
                {"fill": None, "unfilled_outline_zone": True},
            )
        )
    return out


def run_foundation(ctx: Ctx) -> list[El]:
    p, win, k, log = ctx.p, ctx.win, ctx.k, ctx.log
    labs = _find_foundation_labels(ctx)
    log["labels"] = [
        {"t_mm": lb["t"], "elev": lb["elev"], "pt": [round(lb["pt"][0]), round(lb["pt"][1])]}
        for lb in labs
    ]

    def m2(a: float) -> float | None:
        return None if k is None else a * k * k / 1e6

    min_a = p.num("foundation_fill_min_m2")
    slack = p.num("foundation_win_slack_pt")
    white_min = p.num("white_fill_min")
    gray_lo, gray_hi = p.nums("foundation_gray_range")
    seq: list[tuple[str, BaseGeometry, int, float]] = []
    for d in ctx.drawings:
        if d["type"] not in ("f", "fs") or not d["fill"]:
            continue
        f = d["fill"]
        r = d["rect"]
        big = k is None or (m2(r.width * r.height) or 0.0) >= min_a
        if f[0] > white_min and f[1] > white_min and f[2] > white_min:
            if big and win[0] <= r.x0 and r.x1 <= win[2] + slack:
                wp = path_polygon(d)
                if wp is not None and not wp.is_empty:
                    seq.append(("w", wp, len(seq), 0.0))
            continue
        tol = p.num("foundation_gray_tol")
        if not (abs(f[0] - f[1]) < tol and abs(f[1] - f[2]) < tol and gray_lo < f[0] < gray_hi):
            continue
        if not (win[0] <= r.x0 and r.x1 <= win[2] + slack and r.y1 <= win[3] + slack) or not big:
            continue
        pg = path_polygon(d)
        if pg is not None and not pg.is_empty:
            seq.append(("g", pg, len(seq), round(f[0], 3)))
    whites = [x for x in seq if x[0] == "w"]
    per: dict[float, list[BaseGeometry]] = collections.defaultdict(list)
    for x in seq:
        if x[0] != "g":
            continue
        later = [w[1] for w in whites if w[2] > x[2]]
        pg = x[1].difference(unary_union(later)) if later else x[1]
        if not pg.is_empty:
            per[x[3]].append(pg)
    log["white_fills_later"] = len(whites)
    elements: list[El] = []
    covered_lab_ids: set[int] = set()
    for i, (fv, pgs) in enumerate(sorted(per.items())):
        u = unary_union(pgs)
        for j, part in enumerate(parts_of(u)):
            if k is not None and (m2(part.area) or 0.0) < min_a:
                continue
            inside = []
            for li, lb in enumerate(labs):
                if part.contains(Point(*lb["pt"])):
                    inside.append(lb)
                    covered_lab_ids.add(li)
            tc = collections.Counter(lb["t"] for lb in inside)
            t = tc.most_common(1)[0][0] if tc else None
            elv = collections.Counter(lb["elev"] for lb in inside if lb["elev"])
            details: dict[str, Any] = {
                "elevation": elv.most_common(1)[0][0] if elv else None,
                "t_mm": t,
                "fill_gray": fv,
                "labels_inside": {str(kk): vv for kk, vv in tc.items()},
            }
            if k is not None:
                details["area_net_m2"] = round(m2(part.area) or 0.0, 3)
            elements.append(El(f"f{i}.{j}", FOUNDATION, part, details, {"fill": fv}))

    # Добор незалитых зон фундаментной плиты по внешнему контуру (если есть подписи вне серых зон)
    orphan_labs = [lb for li, lb in enumerate(labs) if li not in covered_lab_ids]
    existing_u = unary_union([e.geom for e in elements]) if elements else None
    unfilled = _recover_unfilled_zones(ctx, orphan_labs, existing_u, min_a, len(per))
    log["unfilled_foundation_zones"] = len(unfilled)
    elements.extend(unfilled)
    return elements
