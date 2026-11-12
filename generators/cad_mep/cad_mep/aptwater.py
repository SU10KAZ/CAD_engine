"""А4: вода В1 и Т3 внутри квартиры — от ввода у двери до приборов (две параллельные полосы)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from cad_mep import fixtures
from cad_mep.result import Line3D, Pt, Pt3
from cad_mep.route import node_path, spt, tree_chains
from cad_mep.treeoff import offset_tree

if TYPE_CHECKING:
    from cad_mep.fixtures import Fixture
    from cad_mep.systems import Planner

# слой воды -> обозначение трубы в параметре fix_water
LAYERS = (("M-VK-V1", "V1"), ("M-VK-T3", "T3"))


def _key(p: Pt) -> tuple[int, int]:
    return (round(p[0]), round(p[1]))


def _stub(node_xy: Pt, jog: float, fx: Fixture, z_from: float, z_to: float) -> list[Pt3]:
    """Отвод к прибору: короткий перескок полосы, подъём/спуск до высоты подводки, выход в точку."""
    x, y = node_xy
    pts: list[Pt3] = [(x, y, z_from), (x + jog, y, z_from), (x + jog, y, z_to)]
    if math.hypot(fx.xy[0] - x, fx.xy[1] - y) > 1.0:
        pts.append((fx.xy[0] + jog, fx.xy[1], z_to))
    return pts


def _collinear(pts: list[Pt]) -> list[Pt]:
    """Вершины на одной прямой убираются (дерево строится без упрощения по узлам сетки)."""
    flat = fixtures.simplify_collinear([(x, y, 0.0) for x, y in pts])
    return [(x, y) for x, y, _ in flat]


def _lead_out(oc: list[Pt], root: Pt, lead: float) -> list[Pt]:
    """Первая вершина после корня сдвинута вдоль хода на lead: стык с корнем идёт наискосок.

    Иначе перескок смещённой полосы ложится вдоль подводящей коридорной линии и ветка начинается
    в её середине (на топологии — пересечение линий слоя).
    """
    seq = list(oc)
    reverse = math.hypot(seq[-1][0] - root[0], seq[-1][1] - root[1]) < 1e-6
    if reverse:
        seq.reverse()
    if len(seq) < 3 or math.hypot(seq[0][0] - root[0], seq[0][1] - root[1]) > 1e-6:
        return oc
    b, c = seq[1], seq[2]
    run = math.hypot(c[0] - b[0], c[1] - b[1])
    if run < 1e-6:
        return oc
    move = min(lead, run / 2)
    seq[1] = (b[0] + (c[0] - b[0]) / run * move, b[1] + (c[1] - b[1]) / run * move)
    return seq[::-1] if reverse else seq


def _fed(pl: Planner, layer: str, xy: Pt) -> bool:
    """Коридорная вода слоя дошла до ввода: линия с концом в точке ввода на отметке счётчика."""
    return any(
        ln.layer == layer
        and ln.apt is None
        and ln.kind == "route"
        and any(p[2] == pl.z_meter and math.hypot(p[0] - xy[0], p[1] - xy[1]) < 1.0 for p in ln.pts)
        for ln in pl.res.lines
    )


def route(pl: Planner) -> None:
    rg, p, res = pl.rg, pl.p, pl.res
    water = fixtures.kv(p.texts("fix_water"))
    conn = p.num_map("fix_conn_z_mm")
    z_apt = pl.zf + p.num("wapt_z_above_floor_mm")
    step = p.num("wapt_lane_step_mm")
    dn_main, dn_branch = p.count("wapt_dn_main_mm"), p.count("wapt_dn_branch_mm")
    for ap in sorted(pl.m.apts.values(), key=lambda a: a.idx):
        fxs = fixtures.of(pl, ap.idx)
        if not fxs or ap.idx not in pl.entry:
            continue
        n_in, in_xy, _ = pl.entry[ap.idx]
        ok = [f for f in fxs if f.node is not None]
        goals = {f.node for f in ok if f.node is not None}
        tree = spt(rg, [n_in], goals, False, None, pl.foreign(ap.idx))
        paths: dict[int, list[int]] = {}
        lost: list[Fixture] = [f for f in fxs if f.node is None]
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
                "water_apt_unreachable",
                f"{ap.number}: вода в квартире — к приборам ({', '.join(f.cls for f in lost)}) "
                "путь от ввода не найден",
                ap,
            )
        for layer, pipe in LAYERS:
            if not _fed(pl, layer, in_xy):
                pl.issue(
                    "water_apt_not_fed",
                    f"справка: {ap.number}: {layer} — коридорная вода до ввода не дошла, "
                    "разводка в квартире не строится",
                    ap,
                )
                continue
            members = [i for i in paths if pipe in water.get(fxs[i].cls, ())]
            if not members:
                continue
            chains = tree_chains(rg, [paths[i] for i in members], 0.0)
            off = step / 2 if pipe == "V1" else -step / 2
            shifted = offset_tree(chains, in_xy, off)
            sets = [set(paths[i]) for i in members]
            xy_node = {_key(pl.node_xy(n)): n for i in members for n in paths[i]}
            for ch, oc0 in zip(chains, shifted, strict=True):
                oc = _lead_out(_collinear(oc0), in_xy, abs(off))
                a, b = xy_node[_key(ch[0])], xy_node[_key(ch[-1])]
                served = sum(1 for s in sets if a in s and b in s)
                dn = dn_branch if served == 1 else dn_main
                pts3: list[Pt3] = [(x, y, z_apt) for x, y in oc]
                res.lines.append(Line3D(layer, pts3, ap.idx, "route", dn))
            res.lines.append(
                Line3D(
                    layer,
                    [(in_xy[0], in_xy[1], pl.z_meter), (in_xy[0], in_xy[1], z_apt)],
                    ap.idx,
                    "route",
                    dn_main,
                )
            )
            for i in members:
                f = fxs[i]
                if f.node is None:
                    continue
                res.lines.append(
                    Line3D(
                        layer,
                        _stub(pl.node_xy(f.node), off, f, z_apt, pl.zf + conn[f.cls]),
                        ap.idx,
                        "route",
                        dn_branch,
                    )
                )
