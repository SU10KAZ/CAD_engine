"""Кондиционирование: фреон от технической ниши до ввода над дверью квартиры и дренаж конденсата.

Наружные блоки ставит собственник в технической нише фасада; застройщик ведёт пару труб R32 от
места блока до ввода в квартиру над дверью (в МОП — глухой короб EI) и дренажный стояк с
электроподогревом. Одна трасса на квартиру. Кабели питания блоков и дренаж техбалкона (К4) здесь
не строятся.

Источник — подпись на плане («Техническая ниша»): помещение, в которое она попала, должно быть
отдельным (не МОП и не квартира) и иметь дверь в МОП. Помещение без марки в сетку трасс не входит,
поэтому для этого модуля строится вторая сетка, где ниша проходима как МОП (основная сетка не
меняется). Размеры труб в ПД не указаны — линии идут без Ø с замечанием ac_size_unknown.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from shapely import STRtree
from shapely.geometry import LineString, Point

from cad_mep import ductlanes
from cad_mep.bundle import Bundle, far_to_near
from cad_mep.dxfin import Door
from cad_mep.labels import Word
from cad_mep.lanes import Layout
from cad_mep.params import Params
from cad_mep.result import Line3D, NodeMark, Pt, Pt3
from cad_mep.rooms import Apartment, DoorLink, Shaft
from cad_mep.route import RouteGrid, build_grid, node_path, spt, tree_chains
from cad_mep.routes3d import half_extent

if TYPE_CHECKING:
    from cad_mep.systems import Planner

FR = "M-KV-FR"
DR = "M-KV-DR"
K4 = "M-VK-K4"
INF = math.inf
IntArr = NDArray[np.int64]


@dataclass
class Run:
    """Участок вдоль фасадной стены ниши, где ставятся блоки (линия на отступе от стены)."""

    axis: str  # x | y — по какой оси идёт участок
    fixed: float  # координата линии блоков по другой оси
    lo: float
    hi: float

    def pt(self, t: float) -> Pt:
        return (t, self.fixed) if self.axis == "x" else (self.fixed, t)


@dataclass
class Niche:
    comp: int
    label: str
    root: int  # узел второй сетки у двери ниши, со стороны ниши
    door: Door
    run: Run | None = None


# ---------- подписи
def source_words(words: list[Word], p: Params) -> list[Word]:
    """Подписи источника фреона на плане; подпись из нескольких слов собирается по строке."""
    rx = re.compile(p.text("ac_source_label_regex"), re.IGNORECASE)
    n_max = p.count("ac_phrase_max_words")
    gap = p.num("ac_phrase_gap_pt")
    tol = p.num("expl_row_y_tol_pt")

    def same_line(a: Word, b: Word) -> bool:
        ya, yb = (a.pt[1] + a.pt[3]) / 2, (b.pt[1] + b.pt[3]) / 2
        return abs(ya - yb) < tol and 0 <= b.pt[0] - a.pt[2] < gap

    out: list[Word] = []
    i = 0
    while i < len(words):
        for n in range(1, n_max + 1):
            seq = words[i : i + n]
            if len(seq) < n or not all(same_line(a, b) for a, b in pairwise(seq)):
                break
            text = " ".join(w.text for w in seq)
            if rx.search(text):
                out.append(
                    Word(
                        text,
                        min(w.x0 for w in seq),
                        min(w.y0 for w in seq),
                        max(w.x1 for w in seq),
                        max(w.y1 for w in seq),
                        (
                            min(w.pt[0] for w in seq),
                            min(w.pt[1] for w in seq),
                            max(w.pt[2] for w in seq),
                            max(w.pt[3] for w in seq),
                        ),
                    )
                )
                i += n - 1
                break
        i += 1
    return out


# ---------- ниши
def _comp_at(pl: Planner, w: Word) -> int | None:
    """Помещение под центром подписи, иначе ближайшее в радиусе привязки марок."""
    m = pl.m
    gr = m.gr
    iy, ix = gr.ij(*w.c)
    r = int(pl.p.num("room_label_snap_mm") // gr.step)
    best: tuple[float, int] | None = None
    for y in range(max(iy - r, 0), min(iy + r + 1, gr.ny)):
        for x in range(max(ix - r, 0), min(ix + r + 1, gr.nx)):
            c = int(m.lab[y, x])
            if c:
                d = math.hypot(y - iy, x - ix)
                if d <= r and (best is None or d < best[0]):
                    best = (d, c)
    return best[1] if best else None


def _door_to_mop(pl: Planner, comp: int) -> DoorLink | None:
    m = pl.m
    for lk in sorted(m.door_links, key=lambda k: k.door.id):
        other = lk.b if lk.a == comp else lk.a if lk.b == comp else None
        if other is not None and other in m.comps and m.comps[other].kind == "mop":
            return lk
    return None


def _find_niches(pl: Planner) -> list[tuple[int, str, Door, int]]:
    """(помещение, подпись, дверь в МОП, знак нормали двери в сторону ниши) по подписям плана."""
    m = pl.m
    found: dict[int, tuple[int, str, Door, int]] = {}
    for w in pl.L.ac_sources:
        comp = _comp_at(pl, w)
        c = m.comps.get(comp) if comp is not None else None
        if comp is None or c is None:
            pl.issue("ac_source_not_found", f"фреон: помещение под подписью «{w.text}» не найдено")
            continue
        if c.kind in ("mop", "shaft") or c.apt is not None:
            pl.issue(
                "ac_source_not_found",
                f"фреон: подпись «{w.text}» попала в {'МОП' if c.kind == 'mop' else 'квартиру'} "
                "или шахту, а не в отдельное помещение — источник не определён",
            )
            continue
        if comp in found:
            continue
        link = _door_to_mop(pl, comp)
        if link is None:
            pl.issue(
                "ac_source_not_found",
                f"фреон: у помещения под подписью «{w.text}» нет двери в МОП — "
                "источник не определён",
            )
            continue
        found[comp] = (comp, w.text, link.door, 1 if link.a == comp else -1)
    return list(found.values())


def _second_grid(pl: Planner, comps: set[int]) -> RouteGrid:
    """Сетка трасс, где помещения-ниши проходимы как МОП; модель и основная сетка не меняются."""
    new = {k: (replace(c, kind="mop") if k in comps else c) for k, c in pl.m.comps.items()}
    return build_grid(replace(pl.m, comps=new), pl.doors, pl.p)


def _faces_outside(pl: Planner, axis: str, fixed: float, lo: float, hi: float, nrm: Pt) -> float:
    """Доля точек стороны ниши, за стеной которых до ac_facade_probe_mm нет помещений.

    От линии стороны по внешней нормали nrm идём с шагом сетки; клетки стен и пустоты (проём,
    полоса фасада, вне плана) пропускаем. Дошли до помещения (комната, МОП, шахта) — сторона
    внутри здания; не дошли — наружная. Сторона на фасаде вогнутой части здания, которую edist
    от выпуклой оболочки не отличает от внутренней, даёт долю, близкую к 1.
    """
    m = pl.m
    gr = m.gr
    probe = pl.p.num("ac_facade_probe_mm")
    out = total = 0
    t = lo
    while t <= hi:
        x, y = (fixed, t) if axis == "y" else (t, fixed)
        reached = False
        d = gr.step
        while d <= probe and not reached:
            iy, ix = gr.ij(x + nrm[0] * d, y + nrm[1] * d)
            reached = gr.inside(iy, ix) and not m.walls[iy, ix] and int(m.lab[iy, ix]) != 0
            d += gr.step
        total += 1
        out += 0 if reached else 1
        t += gr.step
    return out / total if total else 0.0


def _run(pl: Planner, comp: int, door: Door) -> Run | None:
    """Фасадная стена ниши — сторона ближе всего к контуру здания (при равенстве — наружная).

    Расстояние до контура — edist от выпуклой оболочки здания: на вогнутом фасаде все стороны
    ниши «равны». Тогда фасадной берётся сторона, за стеной которой нет помещений
    (_faces_outside); такого признака нет ни у одной — сторона, дальняя от двери (как раньше).
    Блоки стоят на отступе от неё; участок — клетки ниши на этой линии.
    """
    m = pl.m
    gr = m.gr
    ys, xs = np.nonzero(m.lab == comp)
    x0, x1 = float(xs.min()) * gr.step, float(xs.max() + 1) * gr.step
    y0, y1 = float(ys.min()) * gr.step, float(ys.max() + 1) * gr.step
    dx, dy = door.mid
    inset = pl.p.num("ac_unit_wall_inset_mm")
    sides = [
        (abs(dx - x0), "y", x0 + inset, y0, y1, (-1.0, 0.0), x0),
        (abs(dx - x1), "y", x1 - inset, y0, y1, (1.0, 0.0), x1),
        (abs(dy - y0), "x", y0 + inset, x0, x1, (0.0, -1.0), y0),
        (abs(dy - y1), "x", y1 - inset, x0, x1, (0.0, 1.0), y1),
    ]
    # (расстояние до контура здания, доля «наружной» стороны, от двери, участок)
    found: list[tuple[float, float, float, Run]] = []
    for far, axis, fixed, lo_all, hi_all, nrm, wall in sides:
        ts: list[float] = []
        edist: list[float] = []
        t = lo_all
        while t <= hi_all:
            x, y = (fixed, t) if axis == "y" else (t, fixed)
            iy, ix = gr.ij(x, y)
            if gr.inside(iy, ix) and int(m.lab[iy, ix]) == comp:
                ts.append(t)
                edist.append(float(m.edist[iy, ix]))
            t += gr.step
        if ts:
            outside = _faces_outside(pl, axis, wall, min(ts), max(ts), nrm)
            found.append(
                (sum(edist) / len(edist), outside, far, Run(axis, fixed, min(ts), max(ts)))
            )
    if not found:
        return None
    tol = pl.p.num("ac_facade_tol_mm")
    nearest = min(f[0] for f in found)
    tied = [f for f in found if f[0] <= nearest + tol]
    need = pl.p.num("ac_facade_outside_share")
    outer = [f for f in tied if f[1] >= need]
    return max(outer or tied, key=lambda f: f[2])[3]


def _unit_points(pl: Planner, niche: Niche, count: int, label: str) -> list[Pt]:
    """Места блоков вдоль фасадной стены: шаг ac_unit_spacing_mm, не меньше ac_unit_spacing_min_mm.

    Центры блоков на линии: n блоков занимают (n - 1) шагов. Не помещаются — шаг сжимается, но не
    меньше минимального; блоки, которым места всё равно нет, не ставятся (замечание
    ac_niche_crowded, квартиры без блока — в run).
    """
    run = niche.run
    if run is None:
        return []
    normal = pl.p.num("ac_unit_spacing_mm")
    spacing = normal
    floor = min(pl.p.num("ac_unit_spacing_min_mm"), normal)
    length = max(run.hi - run.lo, 0.0)
    if count > 1 and (count - 1) * spacing > length:
        spacing = max(length / (count - 1), floor)
    fit = min(count, int(length / spacing + 1e-6) + 1)
    if fit < count:
        pl.issue(
            "ac_niche_crowded",
            f"фреон: в «{label}» блоков {count}, длина фасадной стены {length / 1000:.1f} м — "
            f"при шаге не меньше {floor / 1000:.1f} м помещается {fit}; остальным блокам места нет",
        )
    elif spacing < normal - 1e-6:
        pl.issue(
            "ac_niche_crowded",
            f"фреон: в «{label}» блоков {count}, длина фасадной стены {length / 1000:.1f} м — "
            f"шаг сжат до {spacing / 1000:.2f} м (норма {normal / 1000:.1f} м)",
        )
    first = (run.lo + run.hi) / 2 - (fit - 1) * spacing / 2
    return [run.pt(first + i * spacing) for i in range(fit)]


# ---------- сетка: помощники
class Grid2:
    """Вторая сетка и массивы по её узлам."""

    def __init__(self, pl: Planner, niches: set[int]) -> None:
        self.rg = _second_grid(pl, niches)
        ys, xs = np.nonzero(self.rg.pas)
        comp = self.rg.comp_of[ys, xs]
        self.comp = comp
        niche_n = np.isin(comp, list(niches))
        self.real_mop: NDArray[np.bool_] = self.rg.mop[ys, xs] & ~niche_n
        apt_comps = list(pl.apt_of_comp)
        bad = np.isin(comp, apt_comps)
        self.block: dict[int, float] = dict.fromkeys(np.nonzero(bad)[0].tolist(), INF)

    def xy(self, node: int) -> Pt:
        return (float(self.rg.xy[node][0]), float(self.rg.xy[node][1]))

    def node_at(self, xy: Pt, r_mm: float, **kw: object) -> int | None:
        only_mop = bool(kw.get("only_mop", False))
        comp = kw.get("comp")
        return self.rg.node(
            xy[0], xy[1], r_mm=r_mm, only_mop=only_mop, comp=comp if isinstance(comp, int) else None
        )


def _niche_root(pl: Planner, g: Grid2, comp: int, door: Door, sign: int) -> int | None:
    nx, ny = door.normal()
    off = pl.p.num("water_entry_mm")
    x, y = door.mid[0] + sign * nx * off, door.mid[1] + sign * ny * off
    return g.node_at((x, y), pl.p.num("door_side_radius_mm"), comp=comp)


# ---------- фреон
def _free_side(g: Grid2, a: int, b: int, shift: float, span: float) -> bool:
    """Полоса со смещением слева от ребра a→b (с шириной пучка) проходима, а не в стене."""
    rg = g.rg
    (xa, ya), (xb, yb) = g.xy(a), g.xy(b)
    n = math.hypot(xb - xa, yb - ya) or 1.0
    nx, ny = -(yb - ya) / n, (xb - xa) / n
    for k in (0.5, 1.0):
        d = (shift + span) * k
        for t in (0.0, 0.5, 1.0):
            x, y = xa + (xb - xa) * t + nx * d, ya + (yb - ya) * t + ny * d
            iy, ix = int(y // rg.step), int(x // rg.step)
            if not (0 <= iy < rg.pas.shape[0] and 0 <= ix < rg.pas.shape[1]) or not rg.pas[iy, ix]:
                return False
    return True


def _lane(lay: Layout, i: int) -> list[Pt]:
    """Полоса пути без веера у корня: начинается на своём смещении у двери ниши, кончается на
    своей полосе (блок ставится там, где кончается полоса, — без перегиба на центр узла)."""
    return lay.polyline(lay.paths[i], lay.offs[i][0])[0]


def _first_dir(lay: Layout, i: int) -> Pt:
    d = lay.dirs[i][0] if lay.dirs[i] else (0, 0)
    return (float(d[0]), float(d[1]))


def _link(pu: Pt, du: Pt, pa: Pt, da: Pt) -> list[Pt]:
    """Стык полосы блока (pu, ход от двери du) и полосы квартиры (pa, da) без косых отрезков.

    Ходы соосны — точки на одной поперечной линии двери (смещение одно): стык прямой. Ходы под
    прямым углом — излом в точке пересечения продолжений обеих полос.
    """
    if math.dist(pu, pa) < 1.0:
        return [pu]
    cross = du[0] * da[1] - du[1] * da[0]
    if abs(cross) > 0.5:  # перпендикулярно: pu + t·du = pa + s·da
        t = ((pa[0] - pu[0]) * da[1] - (pa[1] - pu[1]) * da[0]) / cross
        return [pu, (pu[0] + t * du[0], pu[1] + t * du[1]), pa]
    if abs(du[0]) >= abs(du[1]):  # соосно по X: поперечный перескок по Y на середине
        mx = (pu[0] + pa[0]) / 2
        return [pu, (mx, pu[1]), (mx, pa[1]), pa]
    my = (pu[1] + pa[1]) / 2
    return [pu, (pu[0], my), (pa[0], my), pa]


def _shift_bundle(g: Grid2, lay: Layout, shift: float, span: float, approach: float) -> None:
    """Смещение пучка квартир в МОП (layer_offset_mm M-KV-FR) — общими участками пучка.

    Пучок режется на участки между ветвлениями и поворотами: на участке один и тот же набор трасс
    и одно направление. Участок смещается целиком и сразу для всех своих трасс, только если на
    всём его протяжении это МОП и сторона пучка свободна, а ни одна трасса не подходит по нему к
    своей двери (последний прямой участок не длиннее ac_approach_max_mm). Смещение не включается
    посреди прямой отдельно для одной трассы — трассы пучка не пересекаются.
    """
    rg = g.rg
    users: dict[tuple[int, int], set[int]] = {}
    for j, cells in enumerate(lay.paths):
        for a, b in pairwise(cells):
            users.setdefault((a, b), set()).add(j)
    near_door: set[tuple[int, int]] = set()
    for cells, dirs in zip(lay.paths, lay.dirs, strict=True):
        edges = len(cells) - 1
        s = edges - 1
        while s > 0 and dirs[s - 1] == dirs[s]:
            s -= 1
        if s > 0 and (edges - s) * rg.step <= approach:
            near_door.update(pairwise(cells[s:]))
    ok = {
        e: e not in near_door
        and bool(g.real_mop[e[0]])
        and bool(g.real_mop[e[1]])
        and _free_side(g, e[0], e[1], shift, span)
        for e in users
    }
    for j, cells in enumerate(lay.paths):
        for k, e in enumerate(pairwise(cells)):
            if ok[e]:
                lay.offs[j][0][k] += shift


def _pick_shift(pl: Planner, g: Grid2, lay: Layout, n: int, span: float) -> None:
    """Смещение пучка в МОП (v16.2): меньше всего ложится на короба вентиляции и ДП.

    Раньше — постоянное layer_offset_mm M-KV-FR (0, по оси коридора, где идут короба): фреон
    оказывался внутри короба. Кандидаты — смещение слоя и плотный ряд vent_lane_sweep_mm;
    оценка — площадь в плане, где полосы пучка (с изоляцией и ac_duct_gap_mm) ложатся на короба
    той же высоты; при равенстве — ближе к смещению слоя. Остаток решают утки под коробом.
    """
    p = pl.p
    base = pl.offsets.get(FR, 0.0)
    approach = p.num("ac_approach_max_mm")
    z = pl.levels.slab_bottom_mm - p.num("ac_axis_below_slab_mm")
    dn = pl.design.nums("cooling", "pipes_mm") if pl.design is not None else None
    probe = Line3D(FR, [], None, "route", dn_mm=round(max(dn[0])) if dn else None)
    r = half_extent(probe, p)[0] + p.num("ac_duct_gap_mm")
    boxes = [b for b, lo, hi in ductlanes.duct_boxes(pl) if lo < z + r and hi > z - r]
    start = copy.deepcopy(lay.offs)
    if not boxes:
        _shift_bundle(g, lay, base, span, approach)
        return
    tree = STRtree(boxes)
    sweep, sstep = p.num("vent_lane_sweep_mm"), p.num("vent_lane_sweep_step_mm")
    count = math.floor(sweep / sstep)
    shifts = [base] + [k * sstep for k in range(-count, count + 1)]
    detour = p.num("ac_shift_detour_weight")
    best: tuple[int, float, float] | None = None
    plain: float | None = None
    for sh in shifts:
        lay.offs = copy.deepcopy(start)
        _shift_bundle(g, lay, sh, span, approach)
        area = length = 0.0
        for j in range(n):
            lane = _lane(lay, j)
            if len(lane) < 2:
                continue
            body = LineString(lane).buffer(r, cap_style="flat")
            length += float(LineString(lane).length)
            for k in tree.query(body):
                area += float(body.intersection(boxes[int(k)]).area)
        if plain is None:
            plain = length  # первый кандидат — смещение слоя
        # частично смещённый пучок даёт петли-отростки: лишняя длина — как наложение полосой
        # шириной трубы с весом ac_shift_detour_weight
        bad = area + max(length - plain, 0.0) * 2 * r * detour
        key = (round(bad / 2500.0), abs(sh - base), sh)
        if best is None or key < best:
            best = key
    lay.offs = copy.deepcopy(start)
    _shift_bundle(g, lay, best[2] if best is not None else base, span, approach)


def _fr_lines(
    pl: Planner, g: Grid2, niche: Niche, apts: list[tuple[Apartment, int]], units: list[int]
) -> list[Line3D]:
    """Линии фреона: полоса блока в нише и полоса квартиры встречаются у двери ниши на одном
    смещении — каждая трасса своей линией, без сведения пучка в точку (342: «каждая трасса —
    своя линия, трассы в пучке не пересекаются»). Пары (блок, квартира) — по порядку полос
    поперёк двери, затем обмен пар, если он убирает пересечения."""
    p = pl.p
    rg = g.rg
    step = p.num("ac_lane_step_mm")
    snap = p.num("topo_terminal_radius_mm") - 5
    to_units = Bundle(rg, niche.root, p)  # блоки и квартиры — отдельные деревья от двери ниши
    unit_paths: dict[int, list[int]] = {}  # номер блока -> путь от двери ниши
    for k, u in enumerate(units):
        path = to_units.reach(u, (), g.block)
        if len(path) >= 2:
            unit_paths[k] = path
    to_apts = Bundle(rg, niche.root, p)
    reached: dict[int, list[int]] = {}
    for t in far_to_near(rg, niche.root, sorted({tg for _, tg in apts})):
        path = to_apts.reach(t, (), g.block)
        if len(path) >= 2:
            reached[t] = path
    items = [(ap, tg) for ap, tg in apts if tg in reached]
    for ap, tg in apts:
        if tg not in reached:
            pl.issue(
                "ac_no_path", f"{ap.number}: фреон — путь от «{niche.label}» до ввода не найден", ap
            )
    free = sorted(unit_paths)
    n = min(len(items), len(free))
    if n == 0:
        return []
    free, items = free[:n], items[:n]
    lay_u = Layout(rg, [unit_paths[u] for u in free], [1] * n, step, snap)
    lay_a = Layout(rg, [reached[tg] for _, tg in items], [1] * n, step, snap)
    span = n * step / 2
    _pick_shift(pl, g, lay_a, n, span)
    lanes_u = [_lane(lay_u, j) for j in range(n)]
    lanes_a = [_lane(lay_a, j) for j in range(n)]
    root = g.xy(niche.root)
    door_dir = (niche.door.b[0] - niche.door.a[0], niche.door.b[1] - niche.door.a[1])

    def lateral(pt: Pt) -> float:
        return (pt[0] - root[0]) * door_dir[0] + (pt[1] - root[1]) * door_dir[1]

    def joined(ju: int, ja: int) -> list[Pt]:
        lu, la = lanes_u[ju], lanes_a[ja]
        mid = _link(lu[0], _first_dir(lay_u, ju), la[0], _first_dir(lay_a, ja))
        xy = lu[::-1][:-1] + mid + la[1:]
        return [q for i, q in enumerate(xy) if i == 0 or math.dist(q, xy[i - 1]) > 1e-6]

    by_lat_u = sorted(range(n), key=lambda j: (lateral(lanes_u[j][0]), j))
    by_lat_a = sorted(range(n), key=lambda j: (lateral(lanes_a[j][0]), j))
    starts = [
        list(zip(by_lat_u, by_lat_a, strict=True)),
        list(zip(by_lat_u, by_lat_a[::-1], strict=True)),
    ]

    def cost(pairing: list[tuple[int, int]]) -> tuple[int, float]:
        lines = [joined(ju, ja) for ju, ja in pairing]
        jogs = sum(abs(lateral(lanes_u[ju][0]) - lateral(lanes_a[ja][0])) for ju, ja in pairing)
        return _crossings(lines, root), jogs

    best = min(starts, key=cost)
    best_cost = cost(best)
    improved = best_cost[0] > 0
    while improved:
        improved = False
        for i in range(n):
            for k in range(i + 1, n):
                trial = list(best)
                trial[i] = (best[i][0], best[k][1])
                trial[k] = (best[k][0], best[i][1])
                c = cost(trial)
                if c < best_cost:
                    best, best_cost, improved = trial, c, True
    plan = [joined(ju, ja) for ju, ja in best]
    cut = [_cut_uturns(q, p.num("ac_uturn_max_mm")) for q in plan]
    if _crossings(cut, root) <= _crossings(plan, root):
        plan = cut
    z_axis = pl.levels.slab_bottom_mm - p.num("ac_axis_below_slab_mm")
    z_over = pl.zf + p.num("ac_door_top_mm") + p.num("ac_over_door_gap_mm")
    z_door = z_over
    if z_axis <= z_over:
        z_door = z_axis
        pl.issue(
            "ac_door_clearance",
            "справка: ось фреона не выше верха двери с зазором — ввод над дверью идёт на отметке "
            f"оси ({z_axis - pl.zf:.0f} мм от пола) вместо {z_over - pl.zf:.0f} мм",
        )
    z_conn = pl.zf + p.num("ac_unit_conn_mm")
    stub = p.num("ac_apt_stub_mm")
    out: list[Line3D] = []
    for (_ju, ja), xy in zip(best, plan, strict=True):
        ap = items[ja][0]
        ux, uy = xy[0]
        pts: list[Pt3] = [(ux, uy, z_conn)] + [(x, y, z_axis) for x, y in xy]
        door = ap.entry_door
        if door is not None:
            lx, ly = xy[-1]
            nx, ny = door.normal()
            ax, ay = pl.entry[ap.idx][1]
            sgn = 1.0 if (ax - lx) * nx + (ay - ly) * ny >= 0 else -1.0
            end = (door.mid[0] + sgn * nx * stub, door.mid[1] + sgn * ny * stub)
            if abs(end[0] - lx) > 1.0 and abs(end[1] - ly) > 1.0:
                # отвод к вводу без косого отрезка: излом на оси, последний участок — по нормали
                cx, cy = (end[0], ly) if abs(ny) >= abs(nx) else (lx, end[1])
                pts.append((cx, cy, z_axis))
                lx, ly = cx, cy
            if z_door < z_axis:
                pts.append((lx, ly, z_door))
            pts.append((end[0], end[1], z_door))
            pl.res.nodes.append(
                NodeMark("M-NODE", "ac_inlet", end, z_door, ap.idx, "cooling", label="ввод фреона")
            )
        # Ø — только из проекта (cad_design.v1 cooling.pipes_mm): пара показана одной трубой по
        # наибольшей (газовой) линии; нет данных — Ø по умолчанию слоя и замечание ac_size_unknown
        pipes = pl.design.nums("cooling", "pipes_mm") if pl.design is not None else None
        dn = round(max(pipes[0])) if pipes else None
        out.append(Line3D(FR, pts, ap.idx, "route", dn_mm=dn))
        if pipes:
            pl.apt_info(ap)["ac_pipes"] = "+".join(f"{d:g}".replace(".", ",") for d in pipes[0])
            pl.apt_info(ap)["ac_pipes_source"] = pipes[1]
        pl.res.nodes.append(
            NodeMark("M-NODE", "unit", (ux, uy), z_conn, ap.idx, "cooling", niche.label)
        )
    return out


def _cut_uturns(pts: list[Pt], h_max: float) -> list[Pt]:
    """Срезка возвратов «П» в ортогональной ломаной (v16.2): A→B→C→D, где CD назад вдоль AB, а
    поперечный BC не длиннее h_max, — короткий из AB и CD срезается, излом переносится.

    Так у пучка фреона пропадает отросток до двери ниши и обратно, когда дверь ниши (корень
    пучка) лежит в стороне от пути: полоса блока и полоса квартиры встречаются там, где пути
    расходятся. Концы ломаной не меняются.
    """
    out = list(pts)
    i = 0
    while i + 3 < len(out):
        a, b, c, d = out[i], out[i + 1], out[i + 2], out[i + 3]
        lab, lbc, lcd = math.dist(a, b), math.dist(b, c), math.dist(c, d)
        if min(lab, lbc, lcd) < 1e-6 or lbc > h_max:
            i += 1
            continue
        u = ((b[0] - a[0]) / lab, (b[1] - a[1]) / lab)
        w = ((d[0] - c[0]) / lcd, (d[1] - c[1]) / lcd)
        if u[0] * w[0] + u[1] * w[1] > -0.999:
            i += 1
            continue
        if lcd <= lab:  # конец «П» короче: излом на AB напротив D
            mid = (b[0] - u[0] * lcd, b[1] - u[1] * lcd)
        else:  # начало короче: поперечный ход сразу из A
            mid = (a[0] + c[0] - b[0], a[1] + c[1] - b[1])
        out[i + 1 : i + 3] = [mid]
        out = [q for k, q in enumerate(out) if k == 0 or math.dist(q, out[k - 1]) > 1e-6]
        i = max(i - 2, 0)
    return out


def _crossings(lines: list[list[Pt]], root: Pt) -> int:
    """Число пар линий, пересекающихся не в узле двери ниши (там все полосы сходятся)."""
    geoms = [LineString(q) for q in lines]
    count = 0
    for i, a in enumerate(geoms):
        for b in geoms[i + 1 :]:
            inter = a.intersection(b)
            pts = [inter] if isinstance(inter, Point) else list(getattr(inter, "geoms", []))
            count += any(isinstance(q, Point) and q.distance(Point(root)) > 1.0 for q in pts)
    return count


def _mop_length_mm(pl: Planner, lines: list[Line3D]) -> float:
    """Длина линий в плане, прошедшая по МОП (участок в коробе EI)."""
    m = pl.m
    gr = m.gr
    total = 0.0
    for ln in lines:
        for a, b in pairwise(ln.pts):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg < 1e-6:
                continue
            n = max(1, math.ceil(seg / gr.step))
            for i in range(n):
                t = (i + 0.5) / n
                iy, ix = gr.ij(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                if gr.inside(iy, ix):
                    c = m.comps.get(int(m.lab[iy, ix]))
                    if c is not None and c.kind == "mop":
                        total += seg / n
    return total


# ---------- дренаж
def _is_k4_drain(pl: Planner, slot: tuple[str, str], layer: str, rx: re.Pattern[str]) -> bool:
    """Стояк К4 реестра с «дренаж» в марке или примечании — дренаж техбалкона/ниши."""
    tag = pl.slot_tag.get(slot)
    return layer == K4 and tag is not None and rx.search(f"{tag.mark} {tag.note or ''}") is not None


def _niche_dist_mm(pl: Planner, niche: Niche, xy: Pt) -> float:
    """Расстояние от точки до контура ниши, мм; внутри ниши — 0."""
    gr = pl.m.gr
    ys, xs = np.nonzero(pl.m.lab == niche.comp)
    if len(xs) == 0:
        return math.inf
    d = np.hypot((xs + 0.5) * gr.step - xy[0], (ys + 0.5) * gr.step - xy[1]) - gr.step / 2
    return max(float(d.min()), 0.0)


def _registry_stack(pl: Planner, g: Grid2, niche: Niche) -> tuple[int, Shaft, str, int] | None:
    """Ближайший по пути стояк дренажа реестра: (узел второй сетки, шахта, место, узел основной).

    Стояк дренажа — запись DRK (слой M-KV-DR) или К4, у которой в марке или примечании «дренаж»
    (дренаж техбалкона/ниши): отдельный «ДК (допущ.)» при таком стояке не создаётся. К4 принимается,
    только если он в нише или не дальше ac_drain_k4_max_dist_mm от её контура; дальше — не
    принимается (замечание ac_drain_registry_far), дренаж идёт к «ДК (допущ.)». DRK — как прежде.
    """
    by_id = {s.id: s for s in pl.m.shafts}
    cands: dict[int, tuple[Shaft, str, int]] = {}
    k4_rx = re.compile(pl.p.text("ac_drain_k4_regex"), re.IGNORECASE)
    max_dist = pl.p.num("ac_drain_k4_max_dist_mm")
    for (sid, key), lay in sorted(pl.slot_layer.items()):
        if sid not in by_id or not (lay == DR or _is_k4_drain(pl, (sid, key), lay, k4_rx)):
            continue
        if lay != DR:
            dist = _niche_dist_mm(pl, niche, by_id[sid].centroid)
            if dist > max_dist:
                tag = pl.slot_tag[(sid, key)]
                pl.issue(
                    "ac_drain_registry_far",
                    f"справка: стояк {tag.mark} (К4, шахта {sid}) с «дренаж» в реестре в "
                    f"{dist / 1000:.1f} м от «{niche.label}» (допустимо до "
                    f"{max_dist / 1000:.1f} м) — не принят как стояк дренажа ниши, дренаж идёт "
                    "к «ДК (допущ.)»; уточнить по ИОС",
                )
                continue
        n_pl = pl.shaft_node(by_id[sid])
        if n_pl is None:
            continue
        n2 = g.node_at(pl.node_xy(n_pl), pl.rg.step, only_mop=True)
        if n2 is not None:
            cands.setdefault(n2, (by_id[sid], key, n_pl))
    if not cands:
        return None
    tree = spt(g.rg, [niche.root], list(cands), False, None, g.block)
    reach = [n for n in cands if math.isfinite(tree[n])]
    if not reach:
        return None
    best = min(reach, key=lambda n: (tree[n], n))
    sh, key, n_pl = cands[best]
    return best, sh, key, n_pl


def _drain(pl: Planner, g: Grid2, niche: Niche, unit_nodes: list[int]) -> list[Line3D]:
    p, rg, res = pl.p, g.rg, pl.res
    slope = p.num("ac_drain_slope")
    dn = p.count("ac_drain_dn_mm")
    reg = _registry_stack(pl, g, niche)
    own_xy: Pt | None = None
    if reg is not None:
        stack_node = reg[0]
    else:
        run = niche.run
        own = g.node_at(run.pt(run.hi), p.num("ac_unit_snap_mm"), comp=niche.comp) if run else None
        if own is None:
            pl.issue("ac_no_path", f"дренаж: в «{niche.label}» не найден узел под стояк")
            return []
        stack_node = own
        own_xy = (float(rg.xy[own][0]), float(rg.xy[own][1]))
        pl.issue(
            "ac_drain_riser_assumed",
            f"справка: дренажного стояка (DRK) в реестре нет — принят стояк «ДК (допущ.)» "
            f"в «{niche.label}» у фасадной стены, уточнить по ИОС",
        )
    tree = spt(rg, [stack_node], unit_nodes, False, None, g.block)
    paths = [node_path(tree, u) for u in unit_nodes]
    paths = [q for q in paths if len(q) >= 1]
    if not paths:
        pl.issue("ac_no_path", f"дренаж: путь от блоков «{niche.label}» до стояка не найден")
        return []
    dist: dict[tuple[int, int], float] = {}
    for q in paths:
        for i, c in enumerate(q):
            dist[(round(float(rg.xy[c][0])), round(float(rg.xy[c][1])))] = i * rg.step
    d_far = max(len(q) - 1 for q in paths) * rg.step
    z_start = pl.zf + p.num("ac_drain_start_above_floor_mm")
    z_stack = z_start - slope * d_far
    lv = pl.levels
    if lv.floor_finish_mm is not None and z_stack < pl.zf - lv.floor_finish_mm:
        pl.issue(
            "ac_drain_too_deep",
            f"справка: дренаж «{niche.label}» у стояка ниже конструкции пола "
            f"({z_stack - pl.zf:.0f} мм от пола) — уклон {slope:.3f} на {d_far / 1000:.1f} м",
        )
    out: list[Line3D] = []
    if reg is not None:
        _, sh, key, n_pl = reg
        pl.leadin(sh, DR, z_stack, n_pl, key)
        pl.res.lines[-1].dn_mm = dn
    elif own_xy is not None:
        x, y = own_xy
        res.lines.append(Line3D(DR, [(x, y, pl.zf), (x, y, pl.zf + pl.h)], None, "riser", dn))
        res.nodes.append(
            NodeMark("M-RISER", "riser", (x, y), pl.zf, None, "drain", label="ДК (допущ.)")
        )
    for q in paths:
        x, y = float(rg.xy[q[-1]][0]), float(rg.xy[q[-1]][1])
        z_end = z_stack + slope * dist[(round(x), round(y))]
        res.nodes.append(
            NodeMark("M-NODE", "ac_drain", (x, y), z_end, None, "drain", label="слив конденсата")
        )
    for ch in tree_chains(rg, paths, pl.simplify):
        pts3: list[Pt3] = [
            (x, y, z_stack + slope * dist.get((round(x), round(y)), 0.0)) for x, y in ch
        ]
        out.append(Line3D(DR, pts3, None, "route", dn, slope=slope))
    return out


# ---------- вход
def run(pl: Planner) -> None:
    """Фреон и дренаж по технической нише плана; нет ниши — замечание, линий нет."""
    p, m = pl.p, pl.m
    if not pl.L.ac_sources:
        pl.issue(
            "ac_source_not_found",
            "фреон: на плане нет подписи технической ниши (места наружных блоков) — "
            "фреонопровод и дренаж не строятся",
        )
        return
    found = _find_niches(pl)
    if not found:
        return
    g = Grid2(pl, {c for c, _, _, _ in found})
    niches: list[Niche] = []
    for comp, label, door, sign in found:
        root = _niche_root(pl, g, comp, door, sign)
        if root is None:
            pl.issue(
                "ac_source_not_found",
                f"фреон: у двери «{label}» нет проходимой точки со стороны ниши",
            )
            continue
        run_ = _run(pl, comp, door)
        if run_ is None:
            pl.issue("ac_source_not_found", f"фреон: у «{label}» не найдена фасадная стена")
            continue
        niches.append(Niche(comp, label, root, door, run_))
    if not niches:
        return
    targets: dict[int, int] = {}
    for ap in m.apts.values():
        if ap.idx not in pl.entry:
            pl.issue("ac_no_entry_door", f"{ap.number}: фреон — нет входной двери", ap)
            continue
        n = g.node_at(pl.node_xy(pl.entry[ap.idx][2]), pl.rg.step, only_mop=True)
        if n is None:
            pl.issue("ac_no_path", f"{ap.number}: фреон — ввод вне проходимой области", ap)
            continue
        targets[ap.idx] = n
    by_root = {nc.root: nc for nc in niches}
    forest = spt(g.rg, list(by_root), set(targets.values()), False, None, g.block)
    per_niche: dict[int, list[int]] = {nc.comp: [] for nc in niches}
    for ai, node in sorted(targets.items()):
        path = node_path(forest, node)
        if path and path[0] in by_root:
            per_niche[by_root[path[0]].comp].append(ai)
        else:
            pl.issue(
                "ac_no_path", f"{m.apts[ai].number}: фреон — путь от ниши не найден", m.apts[ai]
            )
    per_unit = max(p.count("ac_units_per_apartment"), 1)
    fr_all: list[Line3D] = []
    for nc in niches:
        apt_ids = per_niche[nc.comp]
        if not apt_ids:
            continue
        apt_ids.sort(key=lambda a: -forest[targets[a]])
        pts = _unit_points(pl, nc, len(apt_ids) * per_unit, nc.label)
        nodes: list[int] = []
        for xy in pts:
            n = g.node_at(xy, p.num("ac_unit_snap_mm"), comp=nc.comp)
            if n is None:
                pl.issue("ac_no_path", f"фреон: для блока в «{nc.label}» нет узла сетки")
                continue
            nodes.append(n)
        if len(nodes) != len(pts):
            continue
        items = [(m.apts[a], targets[a]) for a in apt_ids for _ in range(per_unit)]
        for ap, _ in items[len(nodes) :]:  # блоков меньше, чем квартир: места на стене нет
            pl.issue(
                "ac_no_path",
                f"{ap.number}: фреон — в «{nc.label}» не хватило места для наружного блока",
                ap,
            )
        lines = _fr_lines(pl, g, nc, items, nodes)
        pl.res.lines += lines
        fr_all += lines
        pl.res.lines += _drain(pl, g, nc, sorted(set(nodes)))
    if fr_all:
        if pl.design is None or pl.design.nums("cooling", "pipes_mm") is None:
            pl.issue(
                "ac_size_unknown",
                "фреон: Ø пары труб в проектных данных (cooling.pipes_mm из ИОС4.3) не заданы — "
                "линии идут с Ø по умолчанию слоя, вопрос к проекту",
            )
        mop_m = _mop_length_mm(pl, fr_all) / 1000
        pl.issue(
            "ac_ei_box",
            f"справка: фреон по МОП (коридор, лифтовой холл) {mop_m:.1f} м в плане — "
            "участок в глухом коробе EI (СП 60, п. 8.18)",
        )


def under_ducts(pl: Planner) -> None:
    """Утки фреона под коробами (v16.2) — после finalize_risers: подводки коробов от стояков
    к тому времени уже на местах стояков и без косых отрезков."""
    lines = [ln for ln in pl.res.lines if ln.layer == FR and ln.kind != "riser"]
    gap = pl.p.num("ac_duct_gap_mm")  # 50 мм, как gap_vertical_mm (решение владельца 2026-11-16)
    dips = ductlanes.pipes_under_ducts(pl, lines, gap)
    if dips:
        pl.issue(
            "ac_duct_dip",
            f"справка: фреон пересекает короба вентиляции и ДП в {dips} местах — проходит "
            f"под коробом «уткой» с зазором {gap:.0f} мм (уточнить в РД)",
        )
