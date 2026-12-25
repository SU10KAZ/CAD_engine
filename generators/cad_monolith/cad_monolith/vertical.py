"""Листы вертикальных конструкций (стены, пилоны, колонны, ядра).

Режимы листа: `legend` — монолит по цветам образцов «Условных обозначений» листа; `hatch` — по
сигнатуре штриховки (на листе нет заливок и образцов). Стадия без масштаба: грани, компоненты и
заливки в пунктах; стадия с масштабом: пороги в мм, классы по форме и маркам, толщина.
"""

from __future__ import annotations

import collections
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.build import Comp, build_elements
from cad_monolith.context import Ctx
from cad_monolith.elements import (
    COLUMN,
    OTHER,
    WALL,
    El,
)
from cad_monolith.geom import (
    components,
    line_edges,
    min_rect,
    parts_of,
    path_polygon,
    polygons_of,
)
from cad_monolith.hatch_voids import OPENING, crossed_only, without_voids
from cad_monolith.key_plan import overview_box
from cad_monolith.refine import refine_vertical, split_posts_by_marks
from cad_monolith.thickness import thickness_ridge
from cad_monolith.tick_halves import Seg, tick_halves
from cad_monolith.unhatched import opening_reason

Signature = tuple[float, int, tuple[float, ...]]


# Концы одного угла дальше 2048 pt от начала листа расходятся при округлении на сотые доли pt.
_WELD_PT = 0.04
# Шаг штриха к шагу бетона листа: у своих сечений 0,57–1,15, у штриховки зон плиты 1,89.
_FOREIGN_STEP = 1.4
# Два шага на одном листе. У бетона разных сечений они бывают в 1,40 раза, пропуск каждого второго
# штриха даёт 1,5, зона плиты — 1,89: дальше этого отношения редкая группа бетоном не считается.
_MIXED_STEP = 1.65
# Группа шагов: доля граней листа и их наименьшее число. Случайный частый шаг — до 0,083 граней.
_STEP_GROUP_SHARE = 0.15
_STEP_GROUP_MIN = 3
# Шаги одной группы совпадают с этой точностью.
_STEP_SPREAD = 1.1
# Параллели ближе этого — один штрих, прочерченный дважды или кусками.
_SAME_ROW_PT = 0.3
# Меньший остаток места после вычитания уже известного — кромка, а не само место.
_LEFT = 0.05


# ---------- режим hatch ----------
@dataclass
class _Hits:
    """Штрихи одной грани: длина и смещение каждого поперёк штриховки."""

    lengths: list[float] = field(default_factory=list)
    offsets: list[float] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(self.lengths)

    def gaps(self) -> list[float]:
        """Просветы между соседними параллелями. По одному просвету шаг ещё не доказан."""
        rows: list[float] = []
        for at in sorted(self.offsets):
            if not rows or at - rows[-1] > _SAME_ROW_PT:
                rows.append(at)
        return [b - a for a, b in pairwise(rows)]


def _weld_ends(segs: list[Seg]) -> list[Seg]:
    """Свести свободные концы, разошедшиеся при округлении. Просвет шире допуска остаётся."""
    ends = collections.Counter(end for s in segs for end in {s[:2], s[2:4]})
    free = [end for end, n in ends.items() if n == 1]
    if not free:
        return segs
    points = [Point(end) for end in free]
    near = STRtree(points).query(points, predicate="dwithin", distance=_WELD_PT)
    mates: dict[int, list[int]] = collections.defaultdict(list)
    for i, j in near.T.tolist():
        if i != j:
            mates[i].append(j)
    # Только взаимная пара: в узле из трёх концов выбор был бы произвольным.
    moved = {
        free[i]: free[own[0]] for i, own in mates.items()
        if len(own) == 1 and mates[own[0]] == [i] and own[0] < i
    }
    return [
        (*moved.get(s[:2], s[:2]), *moved.get(s[2:4], s[2:4]), *s[4:]) for s in segs
    ] if moved else segs


def _lines_in_window(ctx: Ctx, area: Window | None = None, *, kind: str = "s") -> list[Seg]:
    """Стороны путей в окне: `s` — линии, `fs` — контуры фигур с заливкой и обводкой."""
    win = area or ctx.win
    out: list[Seg] = []
    for d in ctx.drawings:
        if d["type"] != kind or (kind == "fs" and not d["width"]):
            continue
        for a, b in (edge for it in d["items"] for edge in line_edges(it)):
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


def _hatch_votes(segs: list[Seg], ctx: Ctx) -> collections.Counter[Signature]:
    """Коротких косых тонких линий по (перо, угол, цвет). Перо ниже порога исключает метки осей.

    Половины засечек не считаются: их бывает больше, чем штрихов бетона. Настоящая штриховка
    в той же корзине свой счёт сохраняет."""
    p = ctx.p
    max_len, max_pen = p.num("hatch_len_max_pt"), p.num("hatch_pen_max")
    ticks = tick_halves(
        segs,
        _lines_in_window(ctx, kind="fs"),
        max_len=max_len,
        max_pen=max_pen,
        snap=p.num("hatch_end_snap_pt"),
    )
    c: collections.Counter[Signature] = collections.Counter()
    for i, (x0, y0, x1, y1, w, col) in enumerate(segs):
        ang = round(math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180)
        if (
            math.hypot(x1 - x0, y1 - y0) < max_len
            and ang not in (0, 90, 180)
            and w < max_pen
            and i not in ticks
        ):
            c[(w, ang, col)] += 1
    return c


def _hatch_signature(segs: list[Seg], ctx: Ctx) -> list[tuple[Signature, int]]:
    """Пять самых частых сигнатур штриховки."""
    return _hatch_votes(segs, ctx).most_common(5)


def _pick_signature(
    votes: collections.Counter[Signature], style: Signature | None, ctx: Ctx
) -> Signature | None:
    """Штриховка листа: точный стиль семейства, затем подсказка тома, затем самая частая."""
    p, log = ctx.p, ctx.log
    enough = p.count("hatch_face_min_strokes")
    if style is not None and votes[style] >= enough:
        log["hatch_signature_matched_hint"] = True
        return style
    ranked = votes.most_common()
    target_angle = p.hint("hatch_target_angle_deg")
    target_pen = p.hint("hatch_target_pen_pt")
    if target_angle is not None or target_pen is not None:
        ang_tol = max(p.num("hatch_angle_tol_deg"), 3.0)
        for cand, n in ranked:
            ang_ok = target_angle is None or abs(cand[1] - target_angle) <= ang_tol
            pen_ok = target_pen is None or abs(cand[0] - target_pen) <= 0.05
            if n >= enough and ang_ok and pen_ok:
                log["hatch_signature_matched_hint"] = True
                return cand
    return ranked[0][0] if ranked else None


def _mixed_step(steps: Sequence[float]) -> float | None:
    """Предел шага бетона, когда на листе две группы шагов, иначе None.

    Медиана листа здесь не опора: при многих зонах плиты она сама уходит к редкому шагу.
    """
    enough = max(_STEP_GROUP_MIN, _STEP_GROUP_SHARE * len(steps))
    for low in sorted(steps):
        dense = [s for s in steps if low <= s <= _STEP_SPREAD * low]
        if len(dense) >= enough:
            limit = _MIXED_STEP * statistics.median(dense)
            return limit if sum(s > limit for s in steps) >= enough else None
    return None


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


def run_hatch(
    ctx: Ctx,
    area: Window | None = None,
    foreign: list[Polygon] | None = None,
    *,
    style: Signature | None = None,
) -> list[Comp]:
    """Монолит по штриховке. `style` — точный стиль однотипных листов, если он известен.

    area — область шире окна ctx.win, где контуры собираются тем же стилем: стена за окном не
    режется, а засечки и узлы за окном на выбор штриховки, перьев и плотности не влияют.
    foreign — сюда складываются грани с тем же штрихом, но более редким шагом: это не бетон
    вертикалей, а зона плиты. Без списка шаг проверяется, только если на листе две группы шагов;
    тогда редкая группа уходит в ctx.doubtful.
    """
    p, log = ctx.p, ctx.log
    segs = _lines_in_window(ctx)
    votes = _hatch_votes(segs, ctx)
    log["hatch_signature_top"] = [
        {"pen": s[0][0], "angle": s[0][1], "color": list(s[0][2]), "n": s[1]}
        for s in votes.most_common(5)
    ]
    chosen = _pick_signature(votes, style, ctx)
    if chosen is None:
        log["warning"] = "hatch_signature_not_found"
        return []
    hw, hang, hcol = chosen
    log["hatch_selected"] = {"pen": hw, "angle": hang, "color": list(hcol)}
    ang_tol = p.num("hatch_angle_tol_deg")

    def split(source: list[Seg]) -> tuple[list[Seg], list[Seg]]:
        strokes: list[Seg] = []
        rest: list[Seg] = []
        for s in source:
            ang = math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180
            own = s[4] == hw and abs(ang - hang) < ang_tol and s[5] == hcol
            (strokes if own else rest).append(s)
        return strokes, rest

    hat, other = split(segs)
    # Фигура с заливкой и обводкой задаёт контур, но за штриховку не голосует.
    other.extend(_lines_in_window(ctx, kind="fs"))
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
    drawn = other
    if area:
        segs = _lines_in_window(ctx, area)
        hat, other = split(segs)
        other.extend(_lines_in_window(ctx, area, kind="fs"))
        drawn = other
        other = _weld_ends([s for s in other if s[4] in pens])
    inside = box(*ctx.win)

    across = math.radians(hang)

    def level(pen_set: set[float]) -> tuple[list[Polygon], dict[int, _Hits]]:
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
        hits: dict[int, _Hits] = collections.defaultdict(_Hits)
        for x0, y0, x1, y1, *_ in hat:
            m = Point((x0 + x1) / 2, (y0 + y1) / 2)
            for i in tr.query(m, predicate="within"):
                hits[int(i)].lengths.append(math.hypot(x1 - x0, y1 - y0))
                hits[int(i)].offsets.append(m.y * math.cos(across) - m.x * math.sin(across))
        return faces, hits

    # уровень 1: только основное перо контура; уровень 2: основное и прочие перья контура.
    # Перо толще основного тоже обводит сечения: без него круглую колонну делит на доли ось.
    f1, c1 = level({main_pen})
    f2, c2 = level(set(pens))
    covs = [
        hit.total / f2[i].area
        for i, hit in c2.items()
        if len(hit.lengths) >= p.count("hatch_face_min_strokes")
        and (area is None or f2[i].intersects(inside))
    ]
    if not covs:
        log["warning"] = "no_faces_with_hatch"
        return []
    c0 = statistics.median(covs)
    log["hatch_cover_median"] = round(c0, 4)
    cover_min = p.num("hatch_cover_min_rel") * c0
    log["hatch_cover_min"] = round(cover_min, 4)
    steps = [statistics.median(gaps) for hit in c2.values() if len(gaps := hit.gaps()) > 1]
    step_max = math.inf
    if steps and foreign is not None:
        step_max = _FOREIGN_STEP * statistics.median(steps)
    mixed = _mixed_step(steps)
    if mixed is not None:
        log["mixed_hatch_step"] = True
        step_max = min(step_max, mixed)
    check_step = foreign is not None or mixed is not None
    sparse: list[Polygon] = foreign if foreign is not None else []
    unsure: list[Polygon] = []

    def concrete(faces: list[Polygon], hits: dict[int, _Hits]) -> list[Polygon]:
        found = []
        for i, hit in hits.items():
            if hit.total / faces[i].area < cover_min:
                continue
            gaps = hit.gaps() if check_step else []
            # В коротком сечении бетона один штрих бывает пропущен: просветы в один и в два шага.
            ordinary = sum(gap <= step_max for gap in gaps)
            if not gaps or 4 * ordinary >= len(gaps):
                found.append(faces[i])
            elif len(gaps) > 1:
                sparse.append(faces[i])
            else:
                unsure.append(faces[i])
        return found

    acc1, acc2 = concrete(f1, c1), concrete(f2, c2)
    log["faces_level1"] = {"total": len(f1), "with_hatch": len(c1), "accepted": len(acc1)}
    log["faces_level2"] = {"total": len(f2), "with_hatch": len(c2), "accepted": len(acc2)}
    acc = acc1 + acc2
    for pen in pens:
        if pen > main_pen:
            acc += concrete(*level({pen}))
    acc, dropped = _drop_voids(ctx, acc, hat, drawn, main_pen, steps, cover_min)
    if unsure:
        # Рамка отметки внутри зоны: по двум штрихам шаг не доказан, но кругом только зона.
        zone, solid = unary_union(sparse), unary_union(acc)
        for face in unsure:
            beside_zone = face.intersection(zone).length > 0 and not face.intersects(solid)
            (sparse if beside_zone else acc).append(face)
    if foreign is None and sparse:
        rest = unary_union(sparse).difference(unary_union(acc))
        ctx.doubtful.extend(("sparse_hatch", part) for part in polygons_of(rest))
    if not acc:
        _show(ctx, dropped)
        return []
    recovered: list[Polygon] = []
    marks = [s for s in segs if s[4] < main_pen]
    solid = unary_union(acc)
    plain = [f for f in f1 if not any(f is g for g in sparse)]
    strokes_in = {id(f1[i]): len(hit.lengths) for i, hit in c1.items()}
    for face in _recover_unhatched_walls(plain, acc, ctx, area):
        reason = opening_reason(face, solid, marks)
        if reason is None and strokes_in.get(id(face), 0) < p.count("hatch_face_min_strokes"):
            # Двойной контур без штриховки на заштрихованном листе — балка или стена.
            reason = "unhatched_strip"
        if reason:
            ctx.doubtful.append((reason, face))
        else:
            recovered.append(face)
    log["unhatched_walls_recovered"] = len(recovered)
    all_acc = acc + recovered
    _show(ctx, dropped, all_acc)
    comps = [Comp(c) for c in components(unary_union(all_acc), p.num("component_merge_tol_pt"))]
    ctree = STRtree([c.poly for c in comps])
    for f in (
        all_acc
    ):  # грани принятого монолита по компонентам: нужны, чтобы выделить колонну, слитую со стеной
        for i in ctree.query(f.representative_point(), predicate="intersects"):
            comps[int(i)].faces.append(f)
            break
    return comps


def _drop_voids(
    ctx: Ctx,
    faces: list[Polygon],
    hat: Sequence[Seg],
    drawn: Sequence[Seg],
    main_pen: float,
    steps: Sequence[float],
    cover_min: float,
) -> tuple[list[Polygon], list[tuple[str, Polygon]]]:
    """Принятые грани без ложного бетона и вынутое с причиной; пустоты — ещё и в ctx.voids."""
    if not steps:
        return faces, []
    strokes = [LineString([s[:2], s[2:4]]) for s in hat]
    lines = [LineString([s[:2], s[2:4]]) for s in drawn if s[:2] != s[2:4]]
    near, net = STRtree(strokes), STRtree(lines)
    step = statistics.median(steps)
    crossed = crossed_only(faces, strokes, step)
    if crossed:
        ctx.log["crossed_faces"] = len(crossed)
    texts = [
        Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
        for w in page_cache.words(ctx.page)
        if str(w[4]).strip()
    ]
    result: list[Polygon] = []
    dropped: list[tuple[str, Polygon]] = []
    for i, face in enumerate(faces):
        if i in crossed:
            dropped.append(("crossed_by_leader", face))
            continue
        clean = without_voids(
            face,
            [strokes[int(i)] for i in near.query(face, predicate="intersects")],
            [lines[int(i)] for i in net.query(face, predicate="intersects")],
            [s for s in drawn if s[4] < main_pen],
            texts,
            step=step,
            cover_min=cover_min,
            precision=ctx.p.num("hatch_snap_precision_pt"),
        )
        result.extend(clean.solid)
        # Одна и та же грань бывает принята на обоих уровнях.
        ctx.voids.extend(g for g in clean.empty if not any(g.equals(h) for h in ctx.voids))
        dropped.extend(clean.doubtful)
        _show(ctx, [(OPENING, g) for g in clean.covered])
    if ctx.voids:
        ctx.log["hatch_voids"] = len(ctx.voids)
    return result, dropped


def _show(
    ctx: Ctx, places: Sequence[tuple[str, Polygon]], concrete: Sequence[Polygon] = ()
) -> None:
    """Места из граней — в спорные: без повторов и без того, что принято по другой грани."""
    known = unary_union([*concrete, *(g for _, g in ctx.doubtful)])
    for reason, face in places:
        left = [g for g in polygons_of(face.difference(known)) if g.area >= _LEFT * face.area]
        ctx.doubtful.extend((reason, g) for g in left)
        known = unary_union([known, *left])


def _recover_unhatched_walls(
    faces_main_pen: list[Polygon],
    accepted: list[Polygon],
    ctx: Ctx,
    area: Window | None = None,
) -> list[Polygon]:
    """Добор монолитных стен, нарисованных двойным контуром основного пера без косой штриховки.

    Критерии консервативны, чтобы исключить рамки, помещения и подписи:
    - грань из контура `main_pen`, не перекрытая принятыми заштрихованными гранями;
    - внутри грани нет текстовых слов;
    - толщина полосы попадает в диапазон стен (140..450 мм при известном масштабе, иначе близка
      к медиане толщин принятых граней в pt), длина >= 600 мм и отношение сторон >= 2.5;
    - грань либо примыкает к уже принятому монолиту, либо имеет толщину стен этого листа (±35 мм);
      за окном плана толщины мало: рядом бывают таблицы и рамки.
    """
    if not faces_main_pen or not accepted:
        return []
    p, k = ctx.p, ctx.k
    win = area or ctx.win
    inside = box(*ctx.win)
    acc_union = unary_union(accepted)
    word_pts = [
        Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
        for w in page_cache.words(ctx.page)
        if win[0] <= (w[0] + w[2]) / 2 <= win[2]
        and win[1] <= (w[1] + w[3]) / 2 <= win[3]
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
                med_thick_pt is not None
                and abs(thick_mm - med_thick_pt * k) <= 35.0
                and (area is None or inside.contains(f))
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


def _drop_overview(els: list[El], ctx: Ctx) -> list[El]:
    """Заштрихованный корпус на компоновочной схеме — не вертикаль этого плана, а на проверку."""
    bounds = overview_box(ctx.page, ctx.drawings) if els else None
    if bounds is None:
        return els
    area = box(*bounds)
    result: list[El] = []
    moved = 0
    for el in els:
        if el.cls != "review" and el.geom.intersection(area).area > 0.5 * el.geom.area:
            moved += 1
            el = El(f"k{moved}", "review", el.geom, {"reason": "key_plan"})
        result.append(el)
    if moved:
        ctx.log["overview_dropped"] = moved
    return result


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
    els.extend(
        El(f"r{i}", "review", face, {"reason": reason})
        for i, (reason, face) in enumerate(ctx.doubtful, 1)
    )
    return _drop_overview(els, ctx)
