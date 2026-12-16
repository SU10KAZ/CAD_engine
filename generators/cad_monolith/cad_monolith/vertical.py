"""Листы вертикальных конструкций (стены, пилоны, колонны, ядра).

Режимы листа: `legend` — монолит по цветам образцов «Условных обозначений» листа; `hatch` — по
сигнатуре штриховки (на листе нет заливок и образцов). Стадия без масштаба: грани, компоненты и
заливки в пунктах; стадия с масштабом: пороги в мм, классы по форме и маркам, толщина.
"""

from __future__ import annotations

import collections
import math
import statistics
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from cad_monolith import page_cache
from cad_monolith.build import Comp, build_elements
from cad_monolith.context import Ctx
from cad_monolith.elements import (
    COLUMN,
    OTHER,
    WALL,
    El,
)
from cad_monolith.geom import components, min_rect, parts_of, path_polygon
from cad_monolith.refine import refine_vertical, split_posts_by_marks
from cad_monolith.thickness import thickness_ridge

Seg = tuple[float, float, float, float, float, tuple[float, ...]]


# ---------- режим hatch ----------
def _lines_in_window(ctx: Ctx) -> list[Seg]:
    win = ctx.win
    out: list[Seg] = []
    for d in ctx.drawings:
        if d["type"] != "s":
            continue
        for it in d["items"]:
            if it[0] != "l":
                continue
            a, b = it[1], it[2]
            mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
            if win[0] <= mx <= win[2] and win[1] <= my <= win[3]:
                out.append(
                    (
                        a.x,
                        a.y,
                        b.x,
                        b.y,
                        round(d["width"], 2),
                        tuple(round(c, 2) for c in (d["color"] or (0, 0, 0))),
                    )
                )
    return out


def _hatch_signature(
    segs: list[Seg], ctx: Ctx
) -> list[tuple[tuple[float, int, tuple[float, ...]], int]]:
    """Доминирующая сигнатура коротких косых тонких линий: (перо, угол, цвет). Перо ниже порога
    исключает метки осей."""
    p = ctx.p
    c: collections.Counter[tuple[float, int, tuple[float, ...]]] = collections.Counter()
    for x0, y0, x1, y1, w, col in segs:
        length = math.hypot(x1 - x0, y1 - y0)
        ang = round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180)
        if (
            length < p.num("hatch_len_max_pt")
            and ang not in (0, 90, 180)
            and w < p.num("hatch_pen_max")
        ):
            c[(w, ang, col)] += 1
    return c.most_common(5)


def _hatch_ends_pens(hat: list[Seg], other: list[Seg], p: Any) -> collections.Counter[float]:
    """Какие перья образуют контур: на чём стоят концы штрихов."""
    o = np.array([s[:4] for s in other])
    ends: collections.Counter[float] = collections.Counter()
    snap = p.num("hatch_end_snap_pt")
    ax_, ay_, bx_, by_ = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
    dx, dy = bx_ - ax_, by_ - ay_
    den = dx * dx + dy * dy + 1e-9
    for x0, y0, x1, y1, *_ in hat:
        for px, py in ((x0, y0), (x1, y1)):
            t = np.clip(((px - ax_) * dx + (py - ay_) * dy) / den, 0, 1)
            dd = np.hypot(ax_ + t * dx - px, ay_ + t * dy - py)
            i = int(np.argmin(dd))
            if dd[i] < snap:
                ends[other[i][4]] += 1
    return ends


def run_hatch(ctx: Ctx) -> list[Comp]:
    p, log = ctx.p, ctx.log
    segs = _lines_in_window(ctx)
    sig = _hatch_signature(segs, ctx)
    log["hatch_signature_top"] = [
        {"pen": s[0][0], "angle": s[0][1], "color": list(s[0][2]), "n": s[1]} for s in sig
    ]
    if not sig:
        log["warning"] = "hatch_signature_not_found"
        return []
    target_angle = p.hint("hatch_target_angle_deg")
    target_pen = p.hint("hatch_target_pen_pt")
    chosen = sig[0][0]
    if target_angle is not None or target_pen is not None:
        ang_tol_pick = max(p.num("hatch_angle_tol_deg"), 3.0)
        for cand, _ in sig:
            cw, cang, _ccol = cand
            ang_ok = target_angle is None or abs(cang - target_angle) <= ang_tol_pick
            pen_ok = target_pen is None or abs(cw - target_pen) <= 0.05
            if ang_ok and pen_ok:
                chosen = cand
                log["hatch_signature_matched_hint"] = True
                break
    hw, hang, hcol = chosen
    log["hatch_selected"] = {"pen": hw, "angle": hang, "color": list(hcol)}
    hat: list[Seg] = []
    other: list[Seg] = []
    ang_tol = p.num("hatch_angle_tol_deg")
    for s in segs:
        ang = math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180
        if s[4] == hw and abs(ang - hang) < ang_tol and s[5] == hcol:
            hat.append(s)
        else:
            other.append(s)
    if not hat or not other:
        log["warning"] = "hatch_or_outline_missing"
        return []
    ends = _hatch_ends_pens(hat, other, p)
    tot = sum(ends.values())
    if not tot:
        log["warning"] = "hatch_ends_not_on_outline"
        return []
    pens = sorted(pen for pen, n in ends.items() if n >= p.num("outline_pen_min_share") * tot)
    log["outline_pens_by_hatch_ends"] = {str(pen): n for pen, n in ends.most_common()}
    log["outline_pens_used"] = pens
    main_pen = ends.most_common(1)[0][0]
    log["outline_main_pen"] = main_pen
    prec = p.num("hatch_snap_precision_pt")

    def level(
        pen_set: set[float],
    ) -> tuple[list[Polygon], dict[int, list[float]]]:
        net = unary_union(
            shapely.set_precision(
                MultiLineString(
                    [LineString([(s[0], s[1]), (s[2], s[3])]) for s in other if s[4] in pen_set]
                ),
                prec,
            )
        )
        faces = list(polygonize(net))
        tr = STRtree(faces)
        cnt: dict[int, list[float]] = collections.defaultdict(lambda: [0, 0.0])
        for x0, y0, x1, y1, *_ in hat:
            m = Point((x0 + x1) / 2, (y0 + y1) / 2)
            for i in tr.query(m, predicate="within"):
                cnt[int(i)][0] += 1
                cnt[int(i)][1] += math.hypot(x1 - x0, y1 - y0)
        return faces, cnt

    # уровень 1: только основное перо контура; уровень 2: основное и прочие перья контура
    f1, c1 = level({main_pen})
    f2, c2 = level(set(pens))
    covs = [
        length / f2[i].area
        for i, (n, length) in c2.items()
        if n >= p.count("hatch_face_min_strokes")
    ]
    if not covs:
        log["warning"] = "no_faces_with_hatch"
        return []
    c0 = statistics.median(covs)
    log["hatch_cover_median"] = round(c0, 4)
    cover_min = p.num("hatch_cover_min_rel") * c0
    log["hatch_cover_min"] = round(cover_min, 4)
    acc1 = [f1[i] for i, (_n, length) in c1.items() if length / f1[i].area >= cover_min]
    acc2 = [f2[i] for i, (_n, length) in c2.items() if length / f2[i].area >= cover_min]
    log["faces_level1"] = {"total": len(f1), "with_hatch": len(c1), "accepted": len(acc1)}
    log["faces_level2"] = {"total": len(f2), "with_hatch": len(c2), "accepted": len(acc2)}
    acc = acc1 + acc2
    if not acc:
        return []
    recovered = _recover_unhatched_walls(f1, acc, ctx)
    log["unhatched_walls_recovered"] = len(recovered)
    all_acc = acc + recovered
    comps = [Comp(c) for c in components(unary_union(all_acc), p.num("component_merge_tol_pt"))]
    ctree = STRtree([c.poly for c in comps])
    for f in (
        all_acc
    ):  # грани принятого монолита по компонентам: нужны, чтобы выделить колонну, слитую со стеной
        for i in ctree.query(f.representative_point(), predicate="intersects"):
            comps[int(i)].faces.append(f)
            break
    return comps


def _recover_unhatched_walls(
    faces_main_pen: list[Polygon],
    accepted: list[Polygon],
    ctx: Ctx,
) -> list[Polygon]:
    """Добор монолитных стен, нарисованных двойным контуром основного пера без косой штриховки.

    Критерии консервативны, чтобы исключить рамки, помещения и подписи:
    - грань из контура `main_pen`, не перекрытая принятыми заштрихованными гранями;
    - внутри грани нет текстовых слов;
    - толщина полосы попадает в диапазон стен (140..450 мм при известном масштабе, иначе близка
      к медиане толщин принятых граней в pt), длина >= 600 мм и отношение сторон >= 2.5;
    - грань либо примыкает к уже принятому монолиту, либо имеет толщину стен этого листа (±35 мм).
    """
    if not faces_main_pen or not accepted:
        return []
    p, k = ctx.p, ctx.k
    acc_union = unary_union(accepted)
    word_pts = [
        Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
        for w in page_cache.words(ctx.page)
        if ctx.win[0] <= (w[0] + w[2]) / 2 <= ctx.win[2]
        and ctx.win[1] <= (w[1] + w[3]) / 2 <= ctx.win[3]
    ]
    wtree = STRtree(word_pts) if word_pts else None

    # Оцениваем характерные толщины уже принятых стен листа
    ref_thicks_pt: list[float] = []
    for f in accepted:
        lpt, tpt, _ = min_rect(f)
        if tpt > 0 and lpt / tpt >= 2.0 and (k is None or 120.0 <= tpt * k <= 500.0):
            ref_thicks_pt.append(tpt)
    med_thick_pt = statistics.median(ref_thicks_pt) if ref_thicks_pt else None

    out: list[Polygon] = []
    for f in faces_main_pen:
        if f.is_empty or f.area <= 0:
            continue
        if acc_union.intersects(f) and f.intersection(acc_union).area > 0.1 * f.area:
            continue
        if wtree is not None and len(wtree.query(f, predicate="contains")) > 0:
            continue
        lpt, tpt, _ = min_rect(f)
        if tpt <= 0 or lpt <= 0:
            continue
        fill = f.area / (lpt * tpt)
        if fill >= 0.80:
            thick_pt = tpt
            ratio = lpt / tpt
            if ratio < 2.5:
                continue
            length_pt = lpt
        else:
            if k is None:
                continue
            ridge = thickness_ridge(f, k, p)
            if not ridge:
                continue
            t_med_mm, t_p10_mm, t_p90_mm = ridge
            if t_p10_mm <= 0 or t_p90_mm / t_p10_mm > 2.2:
                continue
            thick_pt = t_med_mm / k
            length_pt = f.area / thick_pt if thick_pt > 0 else 0.0
            if length_pt / thick_pt < 3.0:
                continue

        if k is not None:
            thick_mm = thick_pt * k
            length_mm = length_pt * k
            if not (140.0 <= thick_mm <= 450.0 and length_mm >= 600.0):
                continue
            touches_acc = f.buffer(1.5).intersects(acc_union)
            matches_ref = (
                med_thick_pt is not None and abs(thick_mm - med_thick_pt * k) <= 35.0
            )
            if not (touches_acc or matches_ref):
                continue
        else:
            if med_thick_pt is None:
                continue
            if not (0.7 * med_thick_pt <= thick_pt <= 1.3 * med_thick_pt):
                continue
            if not f.buffer(1.5).intersects(acc_union):
                continue
        out.append(f)
    return out


# ---------- режим legend ----------
def find_legend(ctx: Ctx) -> list[dict[str, Any]]:
    """Образцы «Условных обозначений»: заливки-прямоугольники справа от строк."""
    p, page = ctx.p, ctx.page
    ws = page_cache.words(page)
    head = [w for w in ws if str(w[4]).startswith(p.text("legend_header_prefix"))]
    if not head:
        return []
    hx, hy = head[0][0], head[0][1]
    row_h = p.num("legend_rows_height_pt")
    lines: dict[int, list[Any]] = collections.defaultdict(list)
    for w in ws:
        if hy < w[1] < hy + row_h and w[0] >= hx - p.num("legend_left_tol_pt"):
            lines[round((w[1] + w[3]) / 2 / p.num("legend_row_bin_pt"))].append(w)
    rows: list[tuple[float, str]] = []
    dashes = p.texts("legend_row_dashes")
    for _, v in sorted(lines.items()):
        v.sort()
        if v[0][4] in dashes or len(v) > p.count("legend_row_min_words"):
            rows.append(
                (statistics.mean((w[1] + w[3]) / 2 for w in v), " ".join(str(w[4]) for w in v))
            )
    sw = []
    for d in ctx.drawings:
        if d["type"] == "f" and d["fill"] and len(d["items"]) == 1 and d["items"][0][0] == "re":
            r = d["rect"]
            if (
                r.width > p.num("legend_swatch_min_w_pt")
                and p.num("legend_swatch_min_h_pt") < r.height < p.num("legend_swatch_max_h_pt")
                and hy < r.y0 < hy + p.num("legend_swatch_height_pt")
                and r.x1 < hx + p.num("legend_swatch_right_pt")
            ):
                sw.append((tuple(round(c, 2) for c in d["fill"]), r))
    res = []
    for fill, r in sorted(sw, key=lambda t: t[1].y0):
        cy = (r.y0 + r.y1) / 2
        txt = min(rows, key=lambda t: abs(t[0] - cy))[1] if rows else ""
        res.append(
            {"fill": fill, "text": txt, "rect": [round(v, 1) for v in (r.x0, r.y0, r.x1, r.y1)]}
        )
    return res


def _clipped_fills(ctx: Ctx, accept: Any) -> dict[tuple[float, ...], list[BaseGeometry]]:
    """Заливки с учётом клипов: заливка стен нарисована прямоугольником под клипом-контуром."""
    win = ctx.win
    per: dict[tuple[float, ...], list[BaseGeometry]] = collections.defaultdict(list)
    stack: list[tuple[int, BaseGeometry | None]] = []
    n_clipped = 0
    for d in ctx.drawings:
        lvl = d.get("level", 0)
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        if d["type"] == "clip":
            stack.append((lvl, path_polygon(d)))
            continue
        if d["type"] not in ("f", "fs") or not d["fill"]:
            continue
        f = tuple(round(c, 2) for c in d["fill"])
        if not accept(f):
            continue
        r = d["rect"]
        if not (win[0] <= r.x0 and r.x1 <= win[2] and r.y1 <= win[3]):
            continue
        pg = path_polygon(d)
        for _, cp in stack:
            if cp is not None and pg is not None:
                pg = pg.intersection(cp)
                n_clipped += 1
        if pg is not None and not pg.is_empty:
            per[f].append(pg)
    ctx.log["fills_clipped_applied"] = n_clipped
    return per


def run_legend(ctx: Ctx) -> list[Comp]:
    p, k, log = ctx.p, ctx.k, ctx.log
    leg = find_legend(ctx)
    log["legend"] = leg
    if not leg:
        log["warning"] = "legend_not_found"
        return []
    fills: dict[tuple[float, ...], list[str]] = {}
    for e in leg:
        fills.setdefault(e["fill"], []).append(e["text"])
    log["legend_fill_groups"] = {str(f): t for f, t in fills.items()}
    per_color = _clipped_fills(ctx, lambda f: f in fills)
    out: list[Comp] = []
    n_thick = 0
    tol = p.num("component_merge_tol_pt")
    for f, pgs in per_color.items():
        # цвет общий у стен и колонн: разделяем ПО КУСКАМ заливки. Прямоугольный кусок с
        # короткой стороной выше толщин стен — колонна; остальное — стены (сливаются по цвету).
        # Без масштаба не делится.
        thin: list[BaseGeometry] = []
        thick: list[BaseGeometry] = []
        for pg in pgs:
            for part in parts_of(pg):
                if part.is_empty or part.area < p.num("legend_piece_min_area_pt2"):
                    continue
                if k is None:
                    thin.append(part)
                    continue
                length, short, _ = min_rect(part)
                fill_r = part.area / (length * short) if length * short else 0.0
                is_thick = short * k > p.num("thick_piece_mm") and fill_r >= p.num("rect_fill_min")
                (thick if is_thick else thin).append(part)
        n_thick += len(thick)
        for piece, group in (("wall", thin), ("thick_rect", thick)):
            if group:
                for c in components(unary_union(group), tol):
                    out.append(Comp(c, {"fill": list(f), "legend": fills[f], "piece": piece}))
    log["thick_pieces"] = n_thick
    log["fills_found"] = {str(f): len(v) for f, v in per_color.items()}
    return out


# ---------- сборка элементов ----------
def post_legend(elements: list[El], ctx: Ctx) -> None:
    """Режим легенды: тонкие куски — всегда «стена»; толстые прямоугольные — «колонна». Правило L/T
    для коротких хвостов стен не применяется."""
    n_over = 0
    for el in elements:
        piece = el.tag.get("piece")
        want = WALL if piece == "wall" else COLUMN
        if el.cls not in (want, OTHER):
            el.details["class_by_shape_L_over_T"] = el.cls
            el.cls = want
            n_over += 1
    ctx.log["class_overridden_by_legend_piece"] = n_over


def extract_vertical(ctx: Ctx, mode: str) -> list[El]:
    """Элементы листа вертикалей в выбранном режиме."""
    if mode == "legend":
        comps = run_legend(ctx)
        els = build_elements(comps, ctx, "m")
        if ctx.k is not None:
            post_legend(els, ctx)
    else:
        comps = run_hatch(ctx)
        if ctx.k is not None:
            comps = split_posts_by_marks(comps, ctx)
        els = build_elements(comps, ctx, "m")
    if ctx.k is not None:
        refine_vertical(els, ctx)
    return els
