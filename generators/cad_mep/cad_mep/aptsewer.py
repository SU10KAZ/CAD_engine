"""А4: канализация К1 внутри квартиры — от приборов до стояка с уклоном (дерево от стояка).

Стояки К1 реестра используются как есть. Реестр без К1 — place_risers ставит стояки в шахты ВК
квартир, каждый прибор идёт к ближайшей по пути шахте своей квартиры.
"""

from __future__ import annotations

import math
import re
import weakref
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from cad_mep import fixtures
from cad_mep.result import Line3D, Pt, Pt3
from cad_mep.risers import RiserEntry
from cad_mep.route import node_path, spt, tree_chains

if TYPE_CHECKING:
    from cad_mep.rooms import Apartment, Shaft
    from cad_mep.systems import Planner

LAYER = "M-VK-K1"
WC = "wc"
FROM_APT_SHAFTS = "k1_risers_from_apt_shafts"
SOURCE_APT_SHAFT = "АР: шахта ВК в квартире"
Cand = tuple[Pt, int, str]  # позиция стояка, узел сетки в квартире, шахта
# планировщик -> квартира (idx) -> прибор (номер в fixtures.of) -> шахта со стояком К1
_ASSIGN: weakref.WeakKeyDictionary[Planner, dict[int, dict[int, str]]] = (
    weakref.WeakKeyDictionary()
)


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


def _assign(
    pl: Planner, ap: Apartment, fxs: list[fixtures.Fixture], cands: list[Cand]
) -> dict[int, int]:
    """Прибор (номер) -> номер стояка в cands: ближайший по пути (цена трассы) среди достижимых."""
    goals = {f.node for f in fxs if f.node is not None}
    block = pl.foreign(ap.idx)
    trees = [spt(pl.rg, [n], goals, False, None, block) for _, n, _ in cands]
    out: dict[int, int] = {}
    for i, f in enumerate(fxs):
        if f.node is None:
            continue
        best: tuple[float, int] | None = None
        for k, tr in enumerate(trees):
            d = tr[f.node]
            if math.isfinite(d) and (best is None or d < best[0]):
                best = (d, k)
        if best is not None:
            out[i] = best[1]
    return out


def place_risers(pl: Planner) -> None:
    """Стояки К1 в шахтах ВК квартир (place = apartment), когда в реестре стояков К1 нет.

    Каждый прибор уходит к ближайшей по пути шахте ВК своей квартиры; шахта без приборов остаётся
    без стояка. Марка автоматическая «Ст К1-<номер квартиры>-<n>». Вызывать до finalize_risers.
    """
    placed = skipped = apts = 0
    for ap in sorted(pl.m.apts.values(), key=lambda a: a.idx):
        fxs = list(fixtures.of(pl, ap.idx))
        shafts = sorted(
            (s for s in fixtures.k1_shafts(pl, ap) if s.place == "apartment"), key=lambda s: s.id
        )
        cands: list[Cand] = []
        owner: list[Shaft] = []
        for sh in shafts:
            node = _riser_node(pl, ap, sh.centroid)
            if node is not None:
                cands.append((sh.centroid, node, sh.id))
                owner.append(sh)
        if not fxs or not cands:
            skipped += len(shafts)
            continue
        got = _assign(pl, ap, fxs, cands)
        used = sorted(set(got.values()))
        number = re.sub(r"\D", "", ap.number) or str(ap.idx)
        for n, k in enumerate(used, 1):
            tag = RiserEntry(
                "K1",
                f"Ст К1-{number}-{n}",
                None,
                "own",
                1,
                owner[k].id,
                SOURCE_APT_SHAFT,
                "автоматически: к ближайшей по пути шахте ВК квартиры; диаметр не задан",
            )
            pl.riser(owner[k], LAYER, tag)
        _ASSIGN.setdefault(pl, {})[ap.idx] = {i: owner[k].id for i, k in got.items()}
        placed += len(used)
        skipped += len(shafts) - len(used)
        apts += 1
    if placed:
        pl.issue(
            FROM_APT_SHAFTS,
            f"справка: в реестре нет стояков К1 — поставлено {placed} в шахтах ВК квартир "
            f"({apts} кв.; марки автоматические «Ст К1-<кв>-<n>»), шахт ВК без приборов "
            f"оставлено без стояка: {skipped}",
        )


@dataclass(frozen=True)
class _Cfg:
    outlet: dict[str, float]
    dn_wc: int
    dn_other: int
    slope: dict[int, float]
    z_in: float
    max_run: float


def route(pl: Planner) -> None:
    p = pl.p
    risers = _risers(pl)
    cfg = _Cfg(
        p.num_map("fix_outlet_z_mm"),
        p.count("k1apt_dn_wc_mm"),
        p.count("k1apt_dn_other_mm"),
        {
            p.count("k1apt_dn_other_mm"): p.num("k1apt_slope_50"),
            p.count("k1apt_dn_wc_mm"): p.num("k1apt_slope_110"),
        },
        pl.zf + p.num("k1apt_inlet_above_floor_mm"),
        p.num("k1apt_max_run_mm"),
    )
    for ap in sorted(pl.m.apts.values(), key=lambda a: a.idx):
        fxs = list(fixtures.of(pl, ap.idx))
        if not fxs:
            continue
        mine = {sh.id for sh in fixtures.k1_shafts(pl, ap)}
        cands = [(xy, _riser_node(pl, ap, xy), sid) for xy, sid in risers if sid in mine]
        cands_ok: list[Cand] = [(xy, n, sid) for xy, n, sid in cands if n is not None]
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
        # каждый прибор — к ближайшему по пути стояку; назначение из place_risers главнее
        got = _assign(pl, ap, fxs, cands_ok)
        by_sid = {sid: k for k, (_, _, sid) in enumerate(cands_ok)}
        for i, sid in _ASSIGN.get(pl, {}).get(ap.idx, {}).items():
            if sid in by_sid and i in got:
                got[i] = by_sid[sid]
        lost = [f for i, f in enumerate(fxs) if i not in got]
        if lost:
            pl.issue(
                "k1_apt_unreachable",
                f"{ap.number}: канализация в квартире — от приборов "
                f"({', '.join(f.cls for f in lost)}) путь до стояка не найден",
                ap,
            )
        for k, (r_xy, r_node, _sid) in enumerate(cands_ok):
            mine_fx = [fxs[i] for i in sorted(got) if got[i] == k]
            if mine_fx:
                _branch(pl, ap, mine_fx, r_xy, r_node, cfg)


def _branch(
    pl: Planner, ap: Apartment, fxs: list[fixtures.Fixture], r_xy: Pt, r_node: int, cfg: _Cfg
) -> None:
    """Дерево отводов от одного стояка К1 до своих приборов (с уклоном от стояка)."""
    rg, res = pl.rg, pl.res
    goals = {f.node for f in fxs if f.node is not None}
    tree = spt(rg, [r_node], goals, False, None, pl.foreign(ap.idx))
    paths: dict[int, list[int]] = {}
    for i, f in enumerate(fxs):
        path = node_path(tree, f.node) if f.node is not None else []
        if path:
            paths[i] = path
    if not paths:
        return
    dn_wc, dn_other, z_in = cfg.dn_wc, cfg.dn_other, cfg.z_in
    # участки, выше по течению которых подключён унитаз, — Ø110
    wc_edges = {e for i, path in paths.items() if fxs[i].cls == WC for e in pairwise(path)}
    z: dict[int, float] = {r_node: z_in}
    for path in paths.values():
        for a, b in pairwise(path):
            if b not in z:
                dn = dn_wc if (a, b) in wc_edges else dn_other
                z[b] = z[a] + cfg.slope[dn] * rg.step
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
        z_out = pl.zf + cfg.outlet[f.cls]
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
        if run > cfg.max_run:
            pl.issue(
                "k1_apt_long_run",
                f"справка: {ap.number}: К1 — от {f.cls} ({f.room}) до стояка "
                f"{round(run)} мм, больше {round(cfg.max_run)} мм",
                ap,
            )
