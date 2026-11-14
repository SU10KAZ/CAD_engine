"""Трассировка по сетке: кратчайшие пути Дейкстры (heapq) со стоимостью «к оси / прочь от стен»."""

from __future__ import annotations

import heapq
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString

from cad_mep.dxfin import Door
from cad_mep.params import Params
from cad_mep.raster import (
    BoolArr,
    FloatArr,
    dist_to_background,
    lookup_mask,
    nearest_true,
    raster_polys,
)
from cad_mep.rooms import Model

IdxArr = NDArray[np.int64]
# направления (dy, dx): E, N, W, S
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))


@dataclass
class RouteGrid:
    step: float
    pas: BoolArr
    d: FloatArr  # расстояние до непроходимого, мм (не больше предела расчёта)
    idx: IdxArr  # номер узла или -1
    xy: FloatArr  # (N, 2) центры узлов, мм
    comp_of: NDArray[np.int32]  # номер помещения в клетке (0 — проём/нет)
    mop: BoolArr  # клетка МОП
    nbr: list[list[int]]  # nbr[k][узел] — сосед в направлении k или -1
    weight: list[float]  # вес узла
    turn: float

    def node(
        self,
        x: float,
        y: float,
        r_mm: float = 600.0,
        only_mop: bool = False,
        comp: int | None = None,
    ) -> int | None:
        """Ближайший узел в радиусе; only_mop — только в МОП, comp — только в этом помещении."""
        iy, ix = int(y // self.step), int(x // self.step)
        r = int(r_mm // self.step)
        y0, y1 = max(iy - r, 0), min(iy + r + 1, self.pas.shape[0])
        x0, x1 = max(ix - r, 0), min(ix + r + 1, self.pas.shape[1])
        sub = self.idx[y0:y1, x0:x1]
        ok = sub >= 0
        if only_mop:
            ok &= self.mop[y0:y1, x0:x1]
        if comp is not None:
            ok &= self.comp_of[y0:y1, x0:x1] == comp
        ys, xs = np.nonzero(ok)
        if len(ys) == 0:
            return None
        dd = (ys + y0 - iy) ** 2 + (xs + x0 - ix) ** 2
        k = int(np.argmin(dd))
        return int(sub[ys[k], xs[k]])


def build_grid(m: Model, doors: list[Door], params: Params) -> RouteGrid:
    step = params.num("grid_route_mm")
    fine = m.gr.step
    ratio = round(step / fine)
    allowed = [c.id for c in m.comps.values() if c.kind == "mop" or c.apt]
    pas_f = lookup_mask(m.lab, allowed)
    rooms_f = pas_f.copy()
    zone = raster_polys(m.gr, [d.barrier(0.0, params.num("door_zone_half_t_mm")) for d in doors])
    pas_f |= zone & m.foot
    m.virtual_openings = _virtual_openings(m, params, pas_f)
    if m.lift_mask is not None:  # v16.2: шахта лифта, слитая с холлом, — не трасса
        pas_f &= ~m.lift_mask
        rooms_f &= ~m.lift_mask
    ny, nx = (pas_f.shape[0] // ratio) * ratio, (pas_f.shape[1] // ratio) * ratio

    def coarse(fine_mask: BoolArr) -> BoolArr:
        p = fine_mask[:ny, :nx]
        out = np.ones((ny // ratio, nx // ratio), dtype=np.bool_)
        for oy in range(ratio):
            for ox in range(ratio):
                out &= p[oy::ratio, ox::ratio]
        return out

    pas = coarse(pas_f)
    # клетки, проходимые только благодаря проёму двери: для оси коридора они — стена (иначе
    # трасса «ныряет» в каждую дверную нишу, где до стен дальше); в самом проёме вес как раньше
    doorway = pas & ~coarse(rooms_f)
    lab = m.lab[:ny, :nx][0::ratio, 0::ratio]
    comp_of = np.where(pas, lab, 0).astype(np.int32)
    mop = lookup_mask(comp_of, [c.id for c in m.comps.values() if c.kind == "mop"])
    pull = params.num("axis_pull_mm")
    clear = params.num("wall_clear_mm")
    rmax = math.ceil(max(pull, clear) / step) + 1
    d = dist_to_background(pas, rmax) * step
    if doorway.any():
        d = np.where(doorway, d, dist_to_background(pas & ~doorway, rmax) * step)
    idx = -np.ones(pas.shape, dtype=np.int64)
    ys, xs = np.nonzero(pas)
    idx[ys, xs] = np.arange(len(ys))
    xy = np.c_[(xs + 0.5) * step, (ys + 0.5) * step]
    # вес клетки: штраф за близость к стене (< wall_clear) и притяжение к оси (сильнее в МОП)
    w = (
        1.0
        + params.num("wall_penalty") * np.clip((clear - d) / clear, 0, 1)
        + np.where(mop, params.num("axis_weight_mop"), params.num("axis_weight_other"))
        * np.clip((pull - d) / pull, 0, 1)
    )
    padded = -np.ones((pas.shape[0] + 2, pas.shape[1] + 2), dtype=np.int64)
    padded[1:-1, 1:-1] = idx
    nbr = [padded[ys + 1 + dy, xs + 1 + dx].tolist() for dy, dx in DIRS]
    return RouteGrid(
        step, pas, d, idx, xy, comp_of, mop, nbr, w[ys, xs].tolist(), params.num("turn_penalty_mm")
    )


def _virtual_openings(m: Model, params: Params, pas: BoolArr) -> list[dict[str, object]]:
    """Помещения квартиры без двери к остальным (проём без створа): проход по кратчайшему зазору."""
    out: list[dict[str, object]] = []
    gap_max = params.num("virtual_max_gap_mm")
    half = params.num("virtual_strip_half_mm")
    step = m.gr.step
    r = math.ceil(gap_max / step)
    for ap in m.apts.values():
        for grp in ap.detached:
            a_mask = lookup_mask(m.lab, grp)
            b_mask = lookup_mask(m.lab, [c for c in ap.comps if c not in grp])
            both = np.nonzero(a_mask | b_mask)
            y0, y1 = max(int(both[0].min()) - r - 1, 0), int(both[0].max()) + r + 2
            x0, x1 = max(int(both[1].min()) - r - 1, 0), int(both[1].max()) + r + 2
            near = nearest_true(b_mask[y0:y1, x0:x1], r)
            dd = np.where(a_mask[y0:y1, x0:x1], near.dist, 1e9)
            k = np.unravel_index(int(np.argmin(dd)), dd.shape)
            p0 = m.gr.xy(int(k[0]) + y0, int(k[1]) + x0)
            p1 = m.gr.xy(int(near.iy[k]) + y0, int(near.ix[k]) + x0)
            gap = float(dd[k]) * step
            if gap <= gap_max:
                strip = raster_polys(m.gr, [LineString([p0, p1]).buffer(half, cap_style="flat")])
                pas |= strip & m.foot
                out.append(
                    {
                        "apt": ap.idx,
                        "from": [round(v) for v in p0],
                        "to": [round(v) for v in p1],
                        "gap_mm": round(gap),
                    }
                )
    return out


class Tree:
    """Дерево кратчайших путей из одной или нескольких клеток (расстояния и предшественники)."""

    def __init__(self, dist4: list[float], pred: list[int], sources: list[int]) -> None:
        self.dist4 = dist4
        self.pred = pred
        self.sources = sources

    def __getitem__(self, i: int) -> float:
        return min(self.dist4[4 * i : 4 * i + 4])


def spt(
    rg: RouteGrid,
    sources: Sequence[int],
    targets: Collection[int] | None = None,
    first: bool = False,
    init: Mapping[int, float] | None = None,
    extra: Mapping[int, float] | None = None,
) -> Tree:
    """Дейкстра по состояниям (клетка, направление): ход вперёд и поворот на 90° со штрафом.

    Несколько источников — одно «лесное» дерево: путь к цели идёт от ближайшего источника.
    Обход прекращается, когда достигнуты все targets (значения в остальных клетках не итоговые);
    first — уже на первой достигнутой цели, то есть на ближайшей к источникам.
    init — стартовая цена источника (по умолчанию 0); extra — добавка к цене входа в клетку
    (штраф занятости; inf закрывает клетку). Без init и extra поведение прежнее.
    """
    n = len(rg.weight)
    inf = math.inf
    dist = [inf] * (4 * n)
    pred = [-1] * (4 * n)
    heap: list[tuple[float, int]] = []
    for src in sources:
        c0 = init.get(src, 0.0) if init is not None else 0.0
        for k in range(4):
            dist[src * 4 + k] = c0
            heap.append((c0, src * 4 + k))
    heapq.heapify(heap)
    remaining = set(targets) if targets else None
    nbr, wgt, turn = rg.nbr, rg.weight, rg.turn
    pop, push = heapq.heappop, heapq.heappush
    half = rg.step * 0.5
    ex_get = extra.get if extra else None
    while heap:
        d, s = pop(heap)
        if d > dist[s]:
            continue
        c, k = s >> 2, s & 3
        if remaining is not None and c in remaining:
            remaining.discard(c)
            if first or not remaining:
                break
        nb = nbr[k][c]
        if nb >= 0:
            nd = d + half * (wgt[c] + wgt[nb])
            if ex_get is not None:
                nd += ex_get(nb, 0.0)
            t = nb * 4 + k
            if nd < dist[t]:
                dist[t] = nd
                pred[t] = s
                push(heap, (nd, t))
        nd = d + turn
        t = c * 4 + ((k + 1) & 3)
        if nd < dist[t]:
            dist[t] = nd
            pred[t] = s
            push(heap, (nd, t))
        t = c * 4 + ((k + 3) & 3)
        if nd < dist[t]:
            dist[t] = nd
            pred[t] = s
            push(heap, (nd, t))
    return Tree(dist, pred, list(sources))


def node_path(tree: Tree, target: int) -> list[int]:
    """Путь от ближайшего источника до target (узлы сетки); пусто, если цель недостижима."""
    if not math.isfinite(tree[target]):
        return []
    four = tree.dist4[4 * target : 4 * target + 4]
    s = int(np.argmin(four)) + 4 * target
    out: list[int] = []
    while s >= 0:
        cell = s // 4
        if not out or out[-1] != cell:
            out.append(cell)
        s = tree.pred[s]
    return out[::-1]


def tree_chains(
    rg: RouteGrid, paths: Sequence[list[int]], tol_mm: float
) -> list[list[tuple[float, float]]]:
    """Объединить пути (без дублей общих участков), разбить на цепочки между ветвлениями."""
    adj: dict[int, set[int]] = {}
    keep: set[int] = set()
    for p in paths:
        if not p:
            continue
        keep.add(p[0])
        keep.add(p[-1])
        for a, b in pairwise(p):
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    special = sorted({n for n, s in adj.items() if len(s) != 2} | keep)
    special_set = set(special)
    seen: set[tuple[int, int]] = set()
    chains: list[list[tuple[float, float]]] = []
    shape: set[tuple[tuple[int, int], ...]] = set()
    for s in special:
        for nb in sorted(adj.get(s, ())):
            if (s, nb) in seen:
                continue
            chain = [s, nb]
            seen.add((s, nb))
            while chain[-1] not in special_set:
                nxt = sorted(q for q in adj[chain[-1]] if q != chain[-2])
                if not nxt:
                    break
                chain.append(nxt[0])
            seen.add((chain[-1], chain[-2]))
            pts = [(float(rg.xy[n][0]), float(rg.xy[n][1])) for n in chain]
            out = ortho_simplify(pts, tol_mm) if tol_mm and len(pts) > 2 else pts
            key = tuple((round(x), round(y)) for x, y in out)
            if key in shape or key[::-1] in shape:
                continue  # параллельные пути с одинаковой формой — одна цепочка
            shape.add(key)
            chains.append(out)
    return chains


def _collinear(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Без повторов и без промежуточных вершин на прямой (ход не разворачивается)."""
    out: list[tuple[float, float]] = []
    for p in pts:
        if out and math.dist(p, out[-1]) < 1e-6:
            continue
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            cross = (b[0] - a[0]) * (p[1] - b[1]) - (b[1] - a[1]) * (p[0] - b[0])
            dot = (b[0] - a[0]) * (p[0] - b[0]) + (b[1] - a[1]) * (p[1] - b[1])
            if abs(cross) < 1e-6 and dot > 0:
                out[-1] = p
                continue
        out.append(p)
    return out


def _unit(a: tuple[float, float], b: tuple[float, float]) -> tuple[int, int]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    return ((dx > 1e-6) - (dx < -1e-6), (dy > 1e-6) - (dy < -1e-6))


def _trim_stubs(out: list[tuple[float, float]], tol_mm: float) -> list[tuple[float, float]]:
    """Короткий (≤ tol_mm) первый или последний участок снимается: соседний участок сдвигается к
    концу цепочки, конец остаётся на месте. Иначе такой «хвостик» в одну клетку вдоль родителя
    смещение дерева (treeoff) склеивает с родителем внахлёст."""
    if len(out) >= 4 and math.dist(out[0], out[1]) <= tol_mm:
        sx, sy = out[1][0] - out[0][0], out[1][1] - out[0][1]
        moved = (out[2][0] - sx, out[2][1] - sy)
        if _unit(moved, out[3]) in ((0, 0), _unit(out[2], out[3])):
            out = _collinear([out[0], moved, *out[3:]])
    if len(out) >= 4 and math.dist(out[-1], out[-2]) <= tol_mm:
        sx, sy = out[-2][0] - out[-1][0], out[-2][1] - out[-1][1]
        moved = (out[-3][0] - sx, out[-3][1] - sy)
        if _unit(out[-4], moved) in ((0, 0), _unit(out[-4], out[-3])):
            out = _collinear([*out[:-3], moved, out[-1]])
    return out


def ortho_simplify(pts: list[tuple[float, float]], tol_mm: float) -> list[tuple[float, float]]:
    """Упрощение осевого пути сетки без косых отрезков (v16; вместо Дугласа — Пекера).

    Соосные отрезки сливаются. «Ступенька» A-B-C-D (AB и CD в одну сторону, BC поперёк не
    длиннее tol_mm) снимается: соседний участок CD (или AB, если CD последний) сдвигается на BC,
    концы цепочки (тройники и цели) остаются на месте. Путь остаётся ортогональным.
    """
    out = _trim_stubs(_collinear(pts), tol_mm)
    changed = True
    while changed and len(out) >= 4:
        changed = False
        for i in range(1, len(out) - 2):
            a, b, c, d = out[i - 1], out[i], out[i + 1], out[i + 2]
            if math.dist(b, c) > tol_mm or _unit(a, b) != _unit(c, d):
                continue
            sx, sy = c[0] - b[0], c[1] - b[1]
            d2, a2 = (d[0] - sx, d[1] - sy), (a[0] + sx, a[1] + sy)
            if i + 2 < len(out) - 1 and _unit(d2, out[i + 3]) in ((0, 0), _unit(d, out[i + 3])):
                out[i + 2] = d2  # двигаем CD назад на BC: D' остаётся на линии DE
                del out[i : i + 2]
            elif i - 1 > 0 and _unit(out[i - 2], a2) in ((0, 0), _unit(out[i - 2], a)):
                out[i - 1] = a2  # иначе двигаем AB вперёд на BC
                del out[i : i + 2]
            else:
                continue
            out = _collinear(out)
            changed = True
            break
    return out
