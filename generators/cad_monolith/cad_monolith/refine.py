"""Уточнение элементов вертикалей: колонны, слитые со стеной; классы по маркам; простенки; ядра."""

from __future__ import annotations

import math

from shapely.geometry import LineString, Point, Polygon

from cad_monolith import marks as mk_mod
from cad_monolith.build import Comp, build_elements
from cad_monolith.context import Ctx
from cad_monolith.elements import COLUMN, CORE, OTHER, PILLAR, WALL, El
from cad_monolith.geom import min_rect, parts_of


def split_posts_by_marks(comps: list[Comp], ctx: Ctx) -> list[Comp]:
    """Колонна или пилон, слитые со стеной в одну компоненту: по марке без пары ищется
    прямоугольная грань контура с размерами марки ближе всех к подписи; она становится отдельным
    элементом, остаток компоненты остаётся стеной."""
    p, k, log = ctx.p, ctx.k, ctx.log
    if k is None:
        raise ValueError("выделение колонн по маркам требует подтверждённого масштаба")
    posts = [
        m
        for m in mk_mod.parse_marks(ctx.page, ctx.win, p)
        if m["prefix"] in p.texts("mark_post_prefixes") and m["b"] is not None
    ]
    if not posts:
        return comps
    els = build_elements(comps, ctx, "t", with_thickness=False)
    matched = mk_mod.match_marks(posts, els, p)
    taken = {id(v["mark"]) for v in matched.values()}
    unmatched = [m for m in posts if id(m) not in taken]
    log["post_marks_unmatched_before_split"] = len(unmatched)
    if not unmatched:
        return comps
    comps = list(comps)
    used: set[tuple[int, int]] = set()
    n_split = 0
    n_lost = 0.0
    area_before = sum(c.poly.area for c in comps)
    lo_t, lo_l, rel = (
        p.num("mark_tol_thickness_mm"),
        p.num("mark_tol_length_mm"),
        p.num("mark_tol_rel"),
    )
    fill_min = p.num("rect_fill_min")
    for mk in sorted(unmatched, key=lambda m: m["pt"]):
        lo, hi = sorted((mk["t"], mk["b"]))
        best: tuple[float, int, int] | None = None
        pt = Point(*mk["pt"])
        for ci, c in enumerate(comps):
            for fi, f in enumerate(c.faces):
                if (ci, fi) in used or any(len(q.interiors) for q in parts_of(f)):
                    continue
                length, short, _ = min_rect(f)
                t_mm, l_mm = short * k, length * k
                if f.area * k * k / (length * k * short * k) < fill_min:
                    continue
                if abs(t_mm - lo) <= max(lo_t, rel * lo) and abs(l_mm - hi) <= max(lo_l, rel * hi):
                    dd = f.distance(pt)
                    if dd <= p.num("mark_max_dist_pt") and (best is None or dd < best[0]):
                        best = (dd, ci, fi)
        if best is None:
            continue
        _, ci, fi = best
        c = comps[ci]
        face = c.faces[fi]
        used.add((ci, fi))
        rest_geom = c.poly.difference(face)
        keep_min = p.num("noise_area_m2") * p.num("split_remainder_min_rel")
        parts = [
            q for q in parts_of(rest_geom) if not q.is_empty and q.area * k * k / 1e6 >= keep_min
        ]
        n_lost += rest_geom.area - sum(q.area for q in parts)
        new = [Comp(face, None, [face])]
        for q in parts:
            new.append(
                Comp(
                    q,
                    {"wall_remainder": True},
                    [
                        f
                        for f in c.faces
                        if f.intersection(q).area >= p.num("split_remainder_face_share") * f.area
                    ],
                )
            )
        comps.extend(new)
        comps[ci] = Comp(Polygon(), None, [])
        n_split += 1
    comps = [c for c in comps if not c.poly.is_empty]
    log["post_split_from_wall_by_marks"] = n_split
    log["post_split_area_check_m2"] = {
        "before": round(area_before * k * k / 1e6, 4),
        "after": round(sum(c.poly.area for c in comps) * k * k / 1e6, 4),
        "dropped_slivers": round(n_lost * k * k / 1e6, 4),
    }
    return comps


def refine_vertical(elements: list[El], ctx: Ctx) -> None:
    """Классы по маркам, простенки (часть стены), ядра."""
    p, k, log = ctx.p, ctx.k, ctx.log
    if k is None:
        raise ValueError("уточнение классов требует подтверждённого масштаба")
    marks = mk_mod.parse_marks(ctx.page, ctx.win, p)
    matched = mk_mod.match_marks(marks, elements, p)
    log["marks_in_window"] = len(marks)
    log["marks_matched_to_elements"] = len(matched)
    n_cls = 0
    for e in elements:
        mm = matched.get(e.id)
        if mm:
            mk = mm["mark"]
            e.mark = {
                "text": mk["text"],
                "series": mk["series"],
                "t": mk["t"],
                "b": mk["b"],
                "h": mk["h"],
                "dist_pt": mm["dist_pt"],
            }
            if e.cls != mk["cls"] and e.cls != OTHER:
                e.details["class_by_shape"] = e.cls
                e.cls = mk["cls"]
                n_cls += 1
    log["class_changed_by_mark"] = n_cls
    # простенки: вытянутый прямоугольный кусок без марки, толщина как у стен, ось продолжается
    # стеной
    walls = [e for e in elements if e.cls == WALL]
    wt = sorted(e.details.get("thickness_nominal_mm", 0) for e in walls if e.details.get("complex"))
    near_t = [
        e2.details.get("thickness_nominal_mm")
        for e2 in walls
        if e2.details.get("thickness_nominal_mm")
    ]
    n_stub = 0
    reach_mm, t_tol = p.num("stub_reach_mm"), p.num("stub_thickness_tol_mm")
    for e in elements:
        d = e.details
        if (
            e.mark is not None
            or e.cls not in (COLUMN, PILLAR)
            or d.get("complex")
            or "rect_L_mm" not in d
        ):
            continue
        length, thick = d["rect_L_mm"], d["rect_T_mm"]
        if (
            length / thick < p.num("stub_min_ratio")
            or length > p.num("stub_max_length_mm")
            or not wt
        ):
            continue
        if not any(abs(thick - t) <= t_tol for t in near_t):
            continue
        g = e.geom
        _, _, pts = min_rect(g)
        e1 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        e2_ = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
        a, b = (pts[0], pts[1]) if e1 >= e2_ else (pts[1], pts[2])
        ux, uy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        c = g.centroid
        reach = (length / 2 + reach_mm) / k
        near = length / 2 / k + p.num("stub_ray_start_pt")
        hit = 0
        for sgn in (1, -1):
            ray = LineString(
                [
                    (c.x + sgn * ux * near, c.y + sgn * uy * near),
                    (c.x + sgn * ux * reach, c.y + sgn * uy * reach),
                ]
            )
            if any(w.geom.distance(ray) < p.num("stub_ray_hit_pt") for w in walls if w is not e):
                hit += 1
        if hit >= 1:
            d["class_by_shape"] = e.cls
            d["wall_stub"] = True
            d["wall_stub_ends_hit"] = hit
            e.cls = WALL
            n_stub += 1
    log["wall_stubs_by_collinear_rule"] = n_stub
    # ядро лестницы или лифта: сложная стена, габарит в заданных пределах, площадь не меньше порога
    n_core = 0
    for e in elements:
        d = e.details
        if e.cls == WALL and d.get("complex"):
            b = e.geom.bounds
            w, h = (b[2] - b[0]) * k / 1000, (b[3] - b[1]) * k / 1000
            area = e.geom.area * k * k / 1e6
            if p.num("core_side_min_m") <= max(w, h) <= p.num("core_side_max_m") and area >= p.num(
                "core_area_min_m2"
            ):
                d["core"] = True
                e.cls = CORE
                n_core += 1
    log["core_elements"] = n_core
