"""Листы горизонтальных конструкций (плиты перекрытия и покрытия).

Контур плиты и отверстия нарисованы линиями, не заливкой. Зона плиты — грань линий контура, в
которую попала подпись «отметка / t=NNN»; безметочные крупные грани присоединяются по длинной
общей границе. Отверстия — внутренние кольца грани и вырезы контура. На уровне листа отверстию
присваивается только то, что видно на самом листе (знак отверстия, совпадение с другой зоной):
покрытие вертикалями соседних листов — этап сборки по уровням. Бортовые балки — рёбра контура,
обведённые вторым контуром на ширине балки; проверка рёбер по вертикалям соседнего листа — тоже
этап сборки.
"""

from __future__ import annotations

import collections
import math
import re
from typing import Any

import pymupdf
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, polygonize, unary_union
from shapely.strtree import STRtree

from cad_monolith import page_cache
from cad_monolith.beams import find_beams
from cad_monolith.context import Ctx
from cad_monolith.elements import SLAB, SLAB_HOLE, El
from cad_monolith.geom import is_outline, line_edges, parts_of, path_polygon
from cad_monolith.holes import classify_holes
from cad_monolith.params import Params
from cad_monolith.thickenings import local_thickenings

Label = dict[str, Any]
_MULTILINE_SLAB_T_RE = re.compile(
    r"(?:толщ\.|тщ\.)\s*плиты\s*(\d{2,4})(?:\s*мм)?", re.IGNORECASE
)


def _close_gaps(net: BaseGeometry, p: Params) -> list[LineString]:
    """Разрыв контура плиты: два свободных конца линий на одной вертикали или горизонтали (допуск)
    и не дальше предела закрываются отрезком по ТОЧНЫМ координатам; штрихи пунктира не мостятся."""
    cnt: collections.Counter[tuple[float, float]] = collections.Counter()
    exact: dict[tuple[float, float], tuple[tuple[float, float], float]] = {}
    merged = linemerge(net)
    for g in parts_of(merged):
        cs = list(g.coords)
        for pt in (cs[0], cs[-1]):
            key = (round(pt[0], 1), round(pt[1], 1))
            cnt[key] += 1
            exact[key] = (pt, g.length)
    dang = [
        exact[q][0] for q, c in cnt.items() if c == 1 and exact[q][1] >= p.num("gap_line_min_pt")
    ]
    out: list[LineString] = []
    used: set[int] = set()
    tol = p.num("gap_align_tol_pt")
    for i, a in enumerate(dang):
        for j in range(i + 1, len(dang)):
            b = dang[j]
            if i in used or j in used:
                continue
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            if p.num("gap_close_min_pt") <= d <= p.num("gap_close_max_pt") and (
                abs(a[0] - b[0]) < tol or abs(a[1] - b[1]) < tol
            ):
                out.append(LineString([a, b]))
                used.update((i, j))
    return out


def find_labels(ctx: Ctx, elev_regex: str) -> list[Label]:
    """Подписи зон: слово t=NNN или строка «тщ./толщ. плиты NNN мм» и отметка над ней."""
    p, win = ctx.p, ctx.win
    ws = [w[:5] for w in page_cache.words(ctx.page)]
    rt = re.compile(p.text("label_t_regex"))
    re_elev = re.compile(elev_regex)
    re_conc = re.compile(p.text("label_concrete_regex"))
    rot90 = ctx.frame is not None and ctx.frame.rotation_deg == 90
    dx_e, dy_e = p.num("label_elev_dx_pt"), p.num("label_elev_dy_pt")
    dx_c, dy_c = p.num("label_conc_dx_pt"), p.num("label_conc_dy_pt")
    shift = p.num("label_frame_shift_pt")

    def _assoc(cx: float, cy: float) -> tuple[str | None, str | None, tuple[float, float]]:
        elev = None
        conc: list[str] = []
        for e in ws:
            ex, ey = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
            if re_elev.fullmatch(e[4]):
                if rot90:
                    if abs(ey - cy) < dx_e * 1.5 and 0 < cx - ex < dy_e * 1.5:
                        elev = e[4]
                elif abs(ex - cx) < dx_e and 0 < cy - ey < dy_e:
                    elev = e[4]
            if re_conc.fullmatch(e[4]):
                if rot90:
                    if abs(ey - cy) < dx_c and 0 < ex - cx < dy_c:
                        conc.append(e[4])
                elif abs(ex - cx) < dx_c and 0 < ey - cy < dy_c:
                    conc.append(e[4])
        pt = (cx - shift, cy) if rot90 else (cx, cy - shift)
        return elev, (conc[0] if conc else None), pt

    out: list[Label] = []
    seen_pts: list[tuple[float, float]] = []
    for w in ws:
        m = rt.fullmatch(w[4])
        if not m or not (win[0] <= w[0] <= win[2] and win[1] <= w[1] <= win[3]):
            continue
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        elev, conc, pt = _assoc(cx, cy)
        out.append({"t_mm": int(m.group(1)), "elev": elev, "concrete": conc, "pt": pt})
        seen_pts.append((cx, cy))

    for b in page_cache.blocks(ctx.page):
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
            elev, conc, pt = _assoc(cx, cy)
            out.append({"t_mm": int(m.group(1)), "elev": elev, "concrete": conc, "pt": pt})
            seen_pts.append((cx, cy))
    return out


def _run_slab_from_fills(
    ctx: Ctx, labels: list[Label]
) -> tuple[list[El], list[El], list[dict[str, Any]]]:
    """Фолбэк для векторных планов (напр. Revit), где плита нарисована светло-серой заливкой."""
    p, win, k, log = ctx.p, ctx.win, ctx.k, ctx.log
    gray_lo, gray_hi = 0.78, 0.94
    tol = p.num("foundation_gray_tol")
    white_min = p.num("white_fill_min")
    seq: list[tuple[str, BaseGeometry, int]] = []
    for d in ctx.drawings:
        if d["type"] not in ("f", "fs") or not d.get("fill"):
            continue
        f = d["fill"]
        r = d["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if not (win[0] <= cx <= win[2] and win[1] <= cy <= win[3]):
            continue
        if f[0] > white_min and f[1] > white_min and f[2] > white_min:
            pg = path_polygon(d)
            if pg is not None and not pg.is_empty and pg.area >= 20.0:
                seq.append(("w", pg, len(seq)))
        elif abs(f[0] - f[1]) < tol and abs(f[1] - f[2]) < tol and gray_lo <= f[0] <= gray_hi:
            pg = path_polygon(d)
            if pg is not None and not pg.is_empty and pg.area >= 20.0:
                seq.append(("g", pg, len(seq)))

    grays = [x for x in seq if x[0] == "g"]
    if not grays:
        return [], [], []
    whites = [x for x in seq if x[0] == "w"]
    parts_g: list[BaseGeometry] = []
    for _, pg, idx in grays:
        later = [w[1] for w in whites if w[2] > idx]
        res = pg.difference(unary_union(later)) if later else pg
        if not res.is_empty:
            parts_g.append(res)
    if not parts_g:
        return [], [], []

    u = unary_union(parts_g)
    u = u.buffer(0.3).buffer(-0.3)

    def m2(a: float) -> float | None:
        return None if k is None else a * k * k / 1e6

    elements: list[El] = []
    holes: list[El] = []
    min_slab_m2 = 5.0
    open_min = p.num("opening_min_m2")
    title_elevs = {
        round(float(x.replace(",", ".")), 3)
        for x in re.findall(p.text("title_elev_regex"), ctx.title or "")
    }
    for pi, part in enumerate(parts_of(u)):
        if not isinstance(part, Polygon):
            continue
        if k is not None and (m2(part.area) or 0.0) < min_slab_m2:
            continue
        inside_lbs = [lb for lb in labels if part.contains(Point(*lb["pt"]))]
        if not inside_lbs and labels:
            # Если подпись попала чуть мимо (например в проём/рамку), берём ближайшую
            nearest = min(labels, key=lambda lb: part.distance(Point(*lb["pt"])))
            if part.distance(Point(*nearest["pt"])) < 60.0:
                inside_lbs = [nearest]
        t_mm = inside_lbs[0]["t_mm"] if inside_lbs else None
        elev = inside_lbs[0]["elev"] if inside_lbs else None
        conc = inside_lbs[0]["concrete"] if inside_lbs else None
        zid = f"sf0.{pi}"
        ring_poly = Polygon(part.exterior)
        hole_geoms: list[tuple[str, BaseGeometry]] = []
        for r in part.interiors:
            hp = Polygon(r)
            if k is None or (m2(hp.area) or 0.0) >= open_min:
                hole_geoms.append(("hole", hp))
        for kind, g in hole_geoms:
            holes.append(El(f"o{len(holes)}", SLAB_HOLE, g, {"kind": kind, "zone": zid}))
        details: dict[str, Any] = {
            "elevation": elev,
            "t_mm": t_mm,
            "faces_in_zone": 1,
            "openings_n": len(hole_geoms),
            "elevation_in_sheet_title": (
                elev is not None and round(float(elev), 3) in title_elevs if title_elevs else None
            ),
            "slab_source": "gray_fill_fallback",
        }
        if k is not None:
            details["area_gross_m2"] = round(m2(ring_poly.area) or 0.0, 3)
            details["area_net_m2"] = round(m2(part.area) or 0.0, 3)
        elements.append(
            El(zid, SLAB, part, details, {"label_elev": elev, "t_mm": t_mm, "concrete": conc})
        )
    if elements:
        log["slab_source"] = "gray_fill_fallback"
        log["labels"] = [
            {
                "t_mm": lb["t_mm"],
                "elev": lb["elev"],
                "concrete": lb["concrete"],
                "pt": [round(lb["pt"][0]), round(lb["pt"][1])],
            }
            for lb in labels
        ]
    return elements, holes, []


def run_slab(ctx: Ctx) -> tuple[list[El], list[El], list[dict[str, Any]]]:
    """Зоны плиты, отверстия, балки. Возврат: (зоны и балки, отверстия, неопределённое)."""
    p, win, k, log = ctx.p, ctx.win, ctx.k, ctx.log
    primary = tuple(p.nums("slab_pens_primary"))
    secondary = tuple(p.nums("slab_pens_secondary"))

    def in_window(a: pymupdf.Point, b: pymupdf.Point) -> bool:
        return win[0] <= (a.x + b.x) / 2 <= win[2] and win[1] <= (a.y + b.y) / 2 <= win[3]

    # Перо выбирают линии плана: рамка листа и штамп за окном к контуру плиты не относятся.
    len_by_pen: dict[float, float] = collections.defaultdict(float)
    for d in ctx.drawings:
        if is_outline(d):
            for it in d["items"]:
                for a, b in filter(lambda edge: in_window(*edge), line_edges(it)):
                    len_by_pen[round(float(d["width"]), 2)] += math.hypot(a.x - b.x, a.y - b.y)
    pens = primary if len_by_pen[primary[-1]] > p.num("slab_pen_probe_len_pt") else secondary
    log["outline_pens"] = list(pens)
    by: dict[float, list[LineString]] = collections.defaultdict(list)
    for d in ctx.drawings:
        if not is_outline(d):
            continue
        w = round(d["width"], 2)
        if w not in pens:
            continue
        for it in d["items"]:
            # скруглённый угол контура: хорда замыкает контур
            for a, b in [(it[1], it[4])] if it[0] == "c" else line_edges(it):
                if in_window(a, b):
                    by[w].append(LineString([(a.x, a.y), (b.x, b.y)]))
    segs = [s for w in pens for s in by[w]]
    if not segs:
        labels_fb = find_labels(ctx, p.text("label_elev_regex_slab"))
        fb_els, fb_holes, fb_pend = _run_slab_from_fills(ctx, labels_fb)
        if fb_els:
            return fb_els, fb_holes, fb_pend
        log["warning"] = "slab_outline_not_found"
        return [], [], []
    net = unary_union(shapely.set_precision(MultiLineString(segs), p.num("slab_snap_precision_pt")))
    bridges = _close_gaps(net, p)
    if bridges:
        net = unary_union([net, *bridges])
    log["outline_gap_bridges"] = [
        [
            round(b.coords[0][0], 1),
            round(b.coords[0][1], 1),
            round(b.coords[1][0], 1),
            round(b.coords[1][1], 1),
        ]
        for b in bridges
    ]
    faces = list(polygonize(net))
    if not faces:
        log["warning"] = "slab_faces_not_found"
        return [], [], []
    tr = STRtree(faces)
    labels = find_labels(ctx, p.text("label_elev_regex_slab"))
    log["labels"] = [
        {
            "t_mm": lb["t_mm"],
            "elev": lb["elev"],
            "concrete": lb["concrete"],
            "pt": [round(lb["pt"][0]), round(lb["pt"][1])],
        }
        for lb in labels
    ]
    log["faces_total"] = len(faces)

    def m2(a: float) -> float | None:
        return None if k is None else a * k * k / 1e6

    seed_of: dict[int, list[int]] = {}
    for li, lb in enumerate(labels):
        for i in tr.query(Point(*lb["pt"]), predicate="within"):
            seed_of.setdefault(int(i), []).append(li)
    # одна грань с подписями разных (отметка, t): остаются подписи с отметкой из названия листа
    title_elevs = {
        round(float(x.replace(",", ".")), 3)
        for x in re.findall(p.text("title_elev_regex"), ctx.title or "")
    }
    for fi in list(seed_of):
        keys = {(labels[li]["elev"], labels[li]["t_mm"]) for li in seed_of[fi]}
        if len(keys) > 1:
            keep = [
                li
                for li in seed_of[fi]
                if labels[li]["elev"] and round(float(labels[li]["elev"]), 3) in title_elevs
            ]
            if keep:
                dropped_l = [li for li in seed_of[fi] if li not in keep]
                log.setdefault("labels_dropped_same_face", []).extend(
                    {
                        "elev": labels[li]["elev"],
                        "t": labels[li]["t_mm"],
                        "pt": [round(labels[li]["pt"][0], 1), round(labels[li]["pt"][1], 1)],
                    }
                    for li in dropped_l
                )
                seed_of[fi] = keep
    zones: dict[tuple[str | None, int], set[int]] = collections.OrderedDict()
    for fi, lis in seed_of.items():
        key = (labels[lis[0]]["elev"], labels[lis[0]]["t_mm"])
        zones.setdefault(key, set()).add(fi)
    labeled = set(seed_of)
    flood_min = p.num("flood_min_face_m2")
    shared_min = p.num("flood_min_shared_pt")
    if k is not None:  # присоединение безметочных крупных граней по длинной общей границе — в м²
        for _key, fs in zones.items():
            frontier = list(fs)
            while frontier:
                fi = frontier.pop()
                for fj in map(int, tr.query(faces[fi].buffer(p.num("flood_neighbour_buffer_pt")))):
                    if fj in labeled or fj in fs:
                        continue
                    if (m2(faces[fj].area) or 0.0) < flood_min:
                        continue
                    shared = (
                        faces[fi]
                        .buffer(p.num("flood_shared_buffer_pt"))
                        .intersection(faces[fj].boundary)
                        .length
                    )
                    if shared >= shared_min:
                        fs.add(fj)
                        frontier.append(fj)
        owner = collections.Counter(fj for fs in zones.values() for fj in fs)
        log["faces_claimed_twice"] = sum(1 for v in owner.values() if v > 1)
        # грань, до которой дотянулись две зоны и которую не заняла ни одна подпись,
        # достаётся зоне с большей площадью
        twice = [fj for fj, v in owner.items() if v > 1 and fj not in labeled]
        zone_area = {key: sum(faces[i].area for i in fs) for key, fs in zones.items()}
        for fj in twice:
            holders = [key for key, fs in zones.items() if fj in fs]
            win_key = max(holders, key=lambda kk: zone_area[kk])
            for key in holders:
                if key != win_key:
                    zones[key].discard(fj)
        log["faces_claimed_twice_to_larger_zone_m2"] = round(
            sum(m2(faces[fj].area) or 0.0 for fj in twice), 3
        )
        log["faces_claimed_twice_pt"] = [
            {
                "area_m2": round(m2(faces[fj].area) or 0.0, 3),
                "bounds": [round(v, 1) for v in faces[fj].bounds],
            }
            for fj in twice
        ]
    else:
        log["flood_skipped"] = "scale_unconfirmed"
    elements: list[El] = []
    holes: list[El] = []
    pending: list[dict[str, Any]] = []
    open_min = p.num("opening_min_m2")
    for zi, (key, fs) in enumerate(zones.items()):
        pg = unary_union([faces[i] for i in fs])
        pg = pg.buffer(p.num("zone_merge_tol_pt")).buffer(-p.num("zone_merge_tol_pt"))
        for pi, part in enumerate(parts_of(pg)):
            if not isinstance(part, Polygon):
                continue
            zid = f"s{zi}.{pi}"
            ring_poly = Polygon(part.exterior)
            hole_geoms: list[tuple[str, BaseGeometry]] = [
                ("hole", Polygon(r)) for r in part.interiors
            ]
            if k is not None:
                frame = ring_poly.minimum_rotated_rectangle
                notch = frame.difference(ring_poly)
                hole_geoms += [
                    ("notch", n) for n in parts_of(notch) if (m2(n.area) or 0.0) >= open_min
                ]
            for kind, g in hole_geoms:
                holes.append(El(f"o{len(holes)}", SLAB_HOLE, g, {"kind": kind, "zone": zid}))
            title_ok = (
                key[0] is not None and round(float(key[0]), 3) in title_elevs
                if title_elevs
                else None
            )
            details: dict[str, Any] = {
                "elevation": key[0],
                "t_mm": key[1],
                "faces_in_zone": len(fs),
                "openings_n": len(hole_geoms),
                "elevation_in_sheet_title": title_ok,
            }
            if k is not None:
                details["area_gross_m2"] = round(m2(ring_poly.area) or 0.0, 3)
                details["area_net_m2"] = round(m2(part.area) or 0.0, 3)
            conc = next(
                (
                    lb["concrete"]
                    for lb in labels
                    if (lb["elev"], lb["t_mm"]) == key and lb["concrete"]
                ),
                None,
            )
            elements.append(
                El(
                    zid,
                    SLAB,
                    part,
                    details,
                    {"label_elev": key[0], "t_mm": key[1], "concrete": conc},
                )
            )
    classify_holes(ctx, elements, holes)
    parts = [(el.id, el.geom, int(el.details["t_mm"])) for el in elements]
    if k is not None:
        loc, loc_log = local_thickenings(ctx, log.get("labels_dropped_same_face", []), parts)
        log["local_thickenings"] = loc_log
        for el in elements:
            el.details["local_thickenings"] = [
                {kk: vv for kk, vv in x.items() if kk != "zone"} for x in loc if x["zone"] == el.id
            ]
    pending.append(
        {
            "code": "hole_class_needs_neighbour_sheets",
            "message": "класс «след вертикали» отверстий определяется при сборке по уровням",
        }
    )
    elements.extend(find_beams(ctx, elements, pens))
    return elements, holes, pending
