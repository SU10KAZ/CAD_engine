"""А4: канализация К1 внутри квартиры — от приборов до стояка с уклоном (дерево от стояка)."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING

from cad_mep import fixtures
from cad_mep.result import Line3D, Pt, Pt3
from cad_mep.route import node_path, spt, tree_chains

if TYPE_CHECKING:
    from cad_mep.rooms import Apartment
    from cad_mep.systems import Planner

LAYER = "M-VK-K1"
WC = "wc"


def _key(p: Pt) -> tuple[int, int]:
    return (round(p[0]), round(p[1]))


def _risers(pl: Planner) -> list[tuple[Pt, str]]:
    """Стояки К1 после finalize_risers: позиция вертикали и шахта ВК (ближайшая по центру)."""
    shafts = [s for s in pl.m.shafts if "ВК" in s.systems and s.contour_status == "found"]
    out: list[tuple[Pt, str]] = []
    for ln in pl.res.lines:
        if ln.kind != "riser" or ln.layer != LAYER or not shafts:
            continue
        xy = (ln.pts[0][0], ln.pts[0][1])
        sh = min(shafts, key=lambda s: math.hypot(s.centroid[0] - xy[0], s.centroid[1] - xy[1]))
        out.append((xy, sh.id))
    return out


def _riser_node(pl: Planner, ap: Apartment, xy: Pt) -> int | None:
    """Проходимый узел квартиры, ближайший к стояку, в радиусе k1apt_node_radius_mm."""
    best: int | None = None
    best_d = math.inf
    for cid in ap.comps:
        n = pl.rg.node(xy[0], xy[1], r_mm=pl.p.num("k1apt_node_radius_mm"), comp=cid)
        if n is None:
            continue
        d = math.hypot(pl.rg.xy[n][0] - xy[0], pl.rg.xy[n][1] - xy[1])
        if d < best_d:
            best, best_d = n, d
    return best


def route(pl: Planner) -> None:
    rg, p, res = pl.rg, pl.p, pl.res
    risers = _risers(pl)
    outlet = p.num_map("fix_outlet_z_mm")
    dn_wc, dn_other = p.count("k1apt_dn_wc_mm"), p.count("k1apt_dn_other_mm")
    slope = {dn_other: p.num("k1apt_slope_50"), dn_wc: p.num("k1apt_slope_110")}
    z_in = pl.zf + p.num("k1apt_inlet_above_floor_mm")
    max_run = p.num("k1apt_max_run_mm")
    for ap in sorted(pl.m.apts.values(), key=lambda a: a.idx):
        fxs = list(fixtures.of(pl, ap.idx))
        if not fxs:
            continue
        mine = {sh.id for sh in fixtures.k1_shafts(pl, ap)}
        cands = [(xy, _riser_node(pl, ap, xy)) for xy, sid in risers if sid in mine]
        cands_ok = [(xy, n) for xy, n in cands if n is not None]
        if not cands_ok:
            pl.issue(
                "k1_apt_no_riser",
                f"{ap.number}: канализация в квартире — "
                + (
                    "стояк К1 в смежной шахте недостижим из квартиры"
                    if cands
                    else "нет стояка К1 в шахте, смежной с квартирой"
                ),
                ap,
            )
            continue
        goals = {f.node for f in fxs if f.node is not None}
        block = pl.foreign(ap.idx)
        # несколько стояков — ближайший по пути: наименьшая сумма путей до приборов
        best: tuple[Pt, int] | None = None
        best_cost = (math.inf, math.inf)
        for xy, n in cands_ok:
            tr = spt(rg, [n], goals, False, None, block)
            reach = [tr[g] for g in goals if math.isfinite(tr[g])]
            cost = (len(goals) - len(reach), sum(reach))
            if cost < best_cost:
                best, best_cost = (xy, n), cost
        if best is None:
            continue
        r_xy, r_node = best
        tree = spt(rg, [r_node], goals, False, None, block)
        paths: dict[int, list[int]] = {}
        lost = [f for f in fxs if f.node is None]
        for i, f in enumerate(fxs):
            if f.node is None:
                continue
            path = node_path(tree, f.node)
            if path:
                paths[i] = path
            else:
                lost.append(f)
        if lost:
            pl.issue(
                "k1_apt_unreachable",
                f"{ap.number}: канализация в квартире — от приборов "
                f"({', '.join(f.cls for f in lost)}) путь до стояка не найден",
                ap,
            )
        if not paths:
            continue
        # участки, выше по течению которых подключён унитаз, — Ø110
        wc_edges = {e for i, path in paths.items() if fxs[i].cls == WC for e in pairwise(path)}
        z: dict[int, float] = {r_node: z_in}
        for path in paths.values():
            for a, b in pairwise(path):
                if b not in z:
                    dn = dn_wc if (a, b) in wc_edges else dn_other
                    z[b] = z[a] + slope[dn] * rg.step
        has_wc = any(fxs[i].cls == WC for i in paths)
        lead_dn = dn_wc if has_wc else dn_other
        nx, ny = pl.node_xy(r_node)
        if math.hypot(nx - r_xy[0], ny - r_xy[1]) > 1.0:
            res.lines.append(
                Line3D(LAYER, [(r_xy[0], r_xy[1], z_in), (nx, ny, z_in)], ap.idx, "leadin", lead_dn)
            )
        chains = tree_chains(rg, list(paths.values()), 0.0)
        xy_node = {_key(pl.node_xy(n)): n for path in paths.values() for n in path}
        sets = [set(path) for i, path in paths.items() if fxs[i].cls == WC]
        for ch in chains:
            a, b = xy_node[_key(ch[0])], xy_node[_key(ch[-1])]
            dn = dn_wc if any(a in s and b in s for s in sets) else dn_other
            pts3: list[Pt3] = [(x, y, z[xy_node[_key((x, y))]]) for x, y in ch]
            if len(pts3) >= 2:
                res.lines.append(
                    Line3D(LAYER, fixtures.simplify_collinear(pts3), ap.idx, "route", dn)
                )
        for i, path in paths.items():
            f = fxs[i]
            if f.node is None:
                continue
            node_xy = pl.node_xy(f.node)
            z_out = pl.zf + outlet[f.cls]
            z_node = z[f.node]
            pts: list[Pt3] = [(node_xy[0], node_xy[1], z_node), (node_xy[0], node_xy[1], z_out)]
            if math.hypot(f.xy[0] - node_xy[0], f.xy[1] - node_xy[1]) > 1.0:
                pts.append((f.xy[0], f.xy[1], z_out))
            res.lines.append(
                Line3D(LAYER, pts, ap.idx, "route", dn_wc if f.cls == WC else dn_other)
            )
            if z_node > z_out + 0.5:
                pl.issue(
                    "k1_apt_slope_insufficient",
                    f"{ap.number}: К1 — у прибора {f.cls} ({f.room}) отметка трубы по уклону выше "
                    f"выпуска на {round(z_node - z_out)} мм",
                    ap,
                )
            run = pl.path_len_mm(path)
            if run > max_run:
                pl.issue(
                    "k1_apt_long_run",
                    f"справка: {ap.number}: К1 — от {f.cls} ({f.room}) до стояка "
                    f"{round(run)} мм, больше {round(max_run)} мм",
                    ap,
                )
