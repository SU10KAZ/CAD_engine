"""А4: вода В1 и Т3 внутри квартиры — от ввода у двери до приборов (две параллельные полосы)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import numpy as np

from cad_mep import fixtures
from cad_mep.result import Line3D, Pt, Pt3
from cad_mep.route import node_path, spt, tree_chains
from cad_mep.topology import crossing_count
from cad_mep.treeoff import offset_tree

if TYPE_CHECKING:
    from cad_mep.fixtures import Fixture
    from cad_mep.rooms import Apartment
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


def _tree_lines(
    layer: str,
    chains: list[list[Pt]],
    in_xy: Pt,
    apt: int,
    sets: list[set[int]],
    xy_node: dict[tuple[int, int], int],
    z_apt: float,
    dn: tuple[int, int],
    off: float,
) -> list[Line3D]:
    """Линии дерева воды квартиры со смещением off от оси; Ø — по числу обслуживаемых приборов."""
    out: list[Line3D] = []
    for ch, oc0 in zip(chains, offset_tree(chains, in_xy, off), strict=True):
        oc = _lead_out(_collinear(oc0), in_xy, abs(off))
        a, b = xy_node[_key(ch[0])], xy_node[_key(ch[-1])]
        served = sum(1 for s in sets if a in s and b in s)
        pts3: list[Pt3] = [(x, y, z_apt) for x, y in oc]
        out.append(Line3D(layer, pts3, apt, "route", dn[1] if served == 1 else dn[0]))
    return out


def _xy(ln: Line3D) -> list[Pt]:
    return [(x, y) for x, y, _ in ln.pts]


def _fed(pl: Planner, layer: str, xy: Pt) -> bool:
    """Коридорная вода слоя дошла до ввода: линия с концом в точке ввода на отметке счётчика."""
    return any(
        ln.layer == layer
        and ln.apt is None
        and ln.kind == "route"
        and any(p[2] == pl.z_entry and math.hypot(p[0] - xy[0], p[1] - xy[1]) < 1.0 for p in ln.pts)
        for ln in pl.res.lines
    )


def _living_comps(pl: Planner, ap: Apartment) -> set[int]:
    """Помещения квартиры, жилые по названию в экспликации (living_room_regex минус исключения)."""
    live = re.compile(pl.p.text("living_room_regex"))
    skip = re.compile(pl.p.text("living_room_exclude_regex"))
    out: set[int] = set()
    for cid in ap.comps:
        comp = pl.m.comps.get(cid)
        if comp is None:
            continue
        names = [
            row.name.lower()
            for rl in comp.room_labels
            if (row := pl.expl.get(rl.room_id)) is not None
        ]
        if any(live.search(n) and not skip.search(n) for n in names):
            out.add(cid)
    return out


def _avoid_living(pl: Planner, ap: Apartment, living: set[int]) -> dict[int, float]:
    """Добавка к цене клеток: чужие помещения закрыты, жилые комнаты своей квартиры — со штрафом."""
    extra = dict(pl.foreign(ap.idx))
    penalty = pl.p.num("wapt_living_room_penalty")
    if living and penalty > 0:
        for n in np.nonzero(np.isin(pl.node_comp, list(living)))[0].tolist():
            extra.setdefault(int(n), penalty)
    return extra


def _transit_report(pl: Planner, lines: list[tuple[Apartment, Line3D]]) -> None:
    """Справка: участки В1/Т3 в жилых комнатах (СП 30.13330.2020 п. 8.13)."""
    gr, lab = pl.m.gr, pl.m.lab
    step = pl.rg.step
    count, total = 0, 0.0
    apts: dict[str, float] = {}
    living: dict[int, set[int]] = {}
    for ap, ln in lines:
        cids = living.setdefault(ap.idx, _living_comps(pl, ap))
        if not cids:
            continue
        inside = 0.0
        for a, b in zip(ln.pts, ln.pts[1:], strict=False):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            n = math.ceil(length / step)
            for k in range(n):
                t = (k + 0.5) / n
                iy, ix = gr.ij(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                if 0 <= iy < lab.shape[0] and 0 <= ix < lab.shape[1] and int(lab[iy, ix]) in cids:
                    inside += length / n
        if inside > 0:
            count += 1
            total += inside
            apts[ap.number] = apts.get(ap.number, 0.0) + inside
    if count:
        rows = ", ".join(f"{num} {m / 1000:.1f} м" for num, m in sorted(apts.items()))
        pl.issue(
            "water_transit_living_room",
            f"справка: В1/Т3 проходят через жилые комнаты (СП 30.13330.2020 п. 8.13): "
            f"{count} участков, {total / 1000:.1f} м; квартиры: {rows}",
        )


def route(pl: Planner) -> None:
    rg, p, res = pl.rg, pl.p, pl.res
    water = fixtures.kv(p.texts("fix_water"))
    conn = p.num_map("fix_conn_z_mm")
    z_apt = pl.z_wapt
    step = p.num("wapt_lane_step_mm")
    dn_main, dn_branch = p.count("wapt_dn_main_mm"), p.count("wapt_dn_branch_mm")
    water_lines: list[tuple[Apartment, Line3D]] = []
    for ap in sorted(pl.m.apts.values(), key=lambda a: a.idx):
        fxs = fixtures.of(pl, ap.idx)
        if not fxs or ap.idx not in pl.entry:
            continue
        n_in, in_xy, _ = pl.entry[ap.idx]
        ok = [f for f in fxs if f.node is not None]
        goals = {f.node for f in ok if f.node is not None}
        tree = spt(rg, [n_in], goals, False, None, _avoid_living(pl, ap, _living_comps(pl, ap)))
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
            sets = [set(paths[i]) for i in members]
            xy_node = {_key(pl.node_xy(n)): n for i in members for n in paths[i]}
            # сторона полосы: по умолчанию своя у каждой трубы; пересекает коридорную линию слоя
            # (её доворот к вводу лежит с той же стороны) — полоса переходит на другую сторону
            base = step / 2 if pipe == "V1" else -step / 2
            existing = [
                [(x, y) for x, y, _ in ln.pts]
                for ln in res.lines
                if ln.layer == layer and ln.kind == "route"
            ]
            tol = p.num("topo_end_tol_mm")
            crossed0 = crossing_count(existing, tol)
            args = (layer, chains, in_xy, ap.idx, sets, xy_node, z_apt, (dn_main, dn_branch))
            off = base
            built = _tree_lines(*args, off)
            if crossing_count(existing + [_xy(ln) for ln in built], tol) > crossed0:
                off = -base * p.num("wapt_lane_alt_mult")
                built = _tree_lines(*args, off)
            if crossing_count(existing + [_xy(ln) for ln in built], tol) > crossed0:
                off = base
                built = _tree_lines(*args, off)
                pl.issue(
                    "water_apt_lane_crossing",
                    f"{ap.number}: {layer} — полоса в квартире пересекает коридорную линию "
                    "с обеих сторон, оставлена сторона по умолчанию",
                    ap,
                )
            res.lines.extend(built)
            water_lines.extend((ap, ln) for ln in built)
            res.lines.append(
                Line3D(
                    layer,
                    [(in_xy[0], in_xy[1], pl.z_entry), (in_xy[0], in_xy[1], z_apt)],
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
    _transit_report(pl, water_lines)
