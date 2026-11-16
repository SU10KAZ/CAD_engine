"""Дымоудаление и подпор (v12, А4): горизонтали ДУ и ДП от стояков реестра.

ДУ — патрубок клапана в стене шахты на отметке клапана и проверка досягаемости клапана из
коридоров. ДП — короткая горизонталь до обслуживаемого помещения (тамбур, лифтовой холл/ПБЗ).
KDU, TRV и ДП лифтовых шахт горизонталей не получают: только замечание-справка.
"""

from __future__ import annotations

import heapq
import math
import re
from typing import TYPE_CHECKING

import numpy as np

from cad_mep import aup, ductlanes
from cad_mep.aptvent import Slot, active_slots, note_floor_unknown, size_of
from cad_mep.result import Line3D, NodeMark
from cad_mep.route import node_path, spt, tree_chains
from cad_mep.treeoff import offset_tree

if TYPE_CHECKING:
    from cad_mep.systems import Planner

LAYER = {"DU": "M-PD-DU", "DP": "M-PD-DP"}
DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
ORTHO = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _stub(
    pl: Planner, slot: Slot, z: float, node: int, size: str | None, z_valve: float | None = None
) -> None:
    """Подводка от стояка до узла у шахты: горизонталь route на отметке z.

    z_valve — отметка клапана, если она другая: у стояка подводка начинается вертикальным
    участком от клапана до z.
    """
    pl.leadin(slot.shaft, LAYER[slot.entry.system], z, node, slot.key)
    line = pl.res.lines[-1]
    line.kind = "route"
    line.size = size
    if z_valve is not None and z_valve != z:
        x, y, _ = line.pts[0]
        line.pts.insert(0, (x, y, z_valve))


def _walk(pl: Planner, sources: list[int]) -> np.ndarray:
    """Путь пешком от ближайшего из sources до каждого узла коридоров МОП, мм (inf — не дойти).

    8 направлений по сетке трассировки; квартиры закрыты, проёмы дверей открыты.
    """
    rg = pl.rg
    n = len(rg.weight)
    ys, xs = np.nonzero(rg.pas)
    allowed = pl.node_mop | (pl.node_comp == 0)
    height, width = rg.idx.shape
    step = rg.step
    dist = np.full(n, math.inf)
    heap: list[tuple[float, int]] = []
    for s in sources:
        dist[s] = 0.0
        heap.append((0.0, s))
    heapq.heapify(heap)
    yl, xl = ys.tolist(), xs.tolist()
    ok = allowed.tolist()
    idx = rg.idx

    def at(iy: int, ix: int) -> int:
        if 0 <= iy < height and 0 <= ix < width:
            j = int(idx[iy, ix])
            return j if j >= 0 and ok[j] else -1
        return -1

    best = dist.tolist()
    while heap:
        d, c = heapq.heappop(heap)
        if d > best[c]:
            continue
        iy, ix = yl[c], xl[c]
        for dy, dx in ORTHO:
            j = at(iy + dy, ix + dx)
            if j >= 0 and d + step < best[j]:
                best[j] = d + step
                heapq.heappush(heap, (best[j], j))
        for dy, dx in DIAGONAL:
            j = at(iy + dy, ix + dx)
            if j >= 0 and at(iy + dy, ix) >= 0 and at(iy, ix + dx) >= 0:
                nd = d + step * math.sqrt(2.0)
                if nd < best[j]:
                    best[j] = nd
                    heapq.heappush(heap, (nd, j))
    return np.array(best, dtype=np.float64)


def _du(pl: Planner) -> None:
    slots = active_slots(pl, "DU")
    if not slots:
        return
    size = pl.p.text("smoke_du_valve_size")
    z = pl.zf + pl.p.num_map("valve_z_mm")["DU"]
    sources: list[int] = []
    for slot in slots:
        node = pl.shaft_node(slot.shaft)
        if node is None:
            pl.issue(
                "smoke_du_no_exit",
                f"ДУ {slot.entry.mark}: у шахты {slot.shaft.id} нет выхода в МОП — "
                "патрубок клапана не построен",
            )
            continue
        _stub(pl, slot, z, node, size)
        pl.res.nodes.append(NodeMark("M-NODE", "grille", pl.node_xy(node), z, None, "smoke"))
        sources.append(node)
    if not sources:
        return
    limit = pl.p.num("smoke_du_max_reach_mm")
    dist = _walk(pl, sources)
    for region in aup.regions(pl.rg, pl.m, pl.expl, pl.p):
        nodes = pl.rg.idx[region.mask]
        nodes = nodes[nodes >= 0]
        if len(nodes) == 0:
            continue
        far = float(dist[nodes].max())
        names = ", ".join(region.names)
        if not math.isfinite(far):
            pl.issue(
                "smoke_du_reach_exceeded",
                f"ДУ: {names} — клапан ДУ по коридорам не достижим",
            )
        elif far > limit:
            pl.issue(
                "smoke_du_reach_exceeded",
                f"ДУ: {names} — от самой дальней точки до ближайшего клапана ДУ "
                f"{far / 1000:.1f} м, предел {limit / 1000:.0f} м",
            )


def _serves(pl: Planner) -> dict[str, re.Pattern[str]]:
    out: dict[str, re.Pattern[str]] = {}
    for item in pl.p.texts("smoke_dp_serves_regex"):
        key, _, pattern = item.partition("=")
        out[key] = re.compile(pattern)
    return out


def _target_comps(pl: Planner, regex: re.Pattern[str]) -> set[int]:
    return {
        cid
        for cid, comp in pl.m.comps.items()
        if any(
            (row := pl.expl.get(rl.room_id)) is not None and regex.search(row.name.lower())
            for rl in comp.room_labels
        )
    }


def _target_nodes(pl: Planner, regex: re.Pattern[str]) -> list[int]:
    comps = _target_comps(pl, regex)
    if not comps:
        return []
    return np.nonzero(np.isin(pl.node_comp, list(comps)))[0].tolist()


def _dp(pl: Planner) -> None:
    serves = _serves(pl)
    z_valve = pl.zf + pl.p.num_map("valve_z_mm")["DP"]
    z = pl.z_vent  # горизонтали ДП — на оси воздуховодов за потолком (ИОС4.2), как у VZH
    stub = pl.p.num("smoke_dp_max_stub_mm")
    single = pl.p.num("smoke_dp_single_room_max_stub_mm")
    sizeless = False
    long_stubs: list[str] = []
    for slot in active_slots(pl, "DP"):
        e = slot.entry
        regex = serves.get(e.serves or "")
        if regex is None:
            continue
        node = pl.shaft_node(slot.shaft)
        path = _path_to(pl, node, regex)
        # единственное помещение типа на этаже — берётся оно, с большим пределом пути до границы
        limit = single if len(_target_comps(pl, regex)) == 1 else stub
        length = pl.path_len_mm(path) if path else 0.0
        if node is None or not path or length > limit:
            pl.issue(
                "smoke_dp_target_not_found",
                f"ДП {e.mark}: обслуживаемое помещение ({e.serves}) в пределах "
                f"{limit / 1000:.1f} м по пути от шахты {slot.shaft.id} не найдено — "
                "горизонталь не построена",
            )
            continue
        if length > stub:
            long_stubs.append(f"{e.mark} {length / 1000:.1f} м")
        size = size_of(e)
        sizeless = sizeless or size is None
        _stub(pl, slot, z, node, size, z_valve)
        end = path[-1]
        if len(path) > 1:
            chains = tree_chains(pl.rg, [path], pl.simplify)
            root = pl.node_xy(node)
            width = ductlanes.duct_width(pl, _route(chains[0], z, size))
            offs = ductlanes.candidates(pl, 0.0, width)
            off = ductlanes.best_offset(pl, chains, root, width, z, offs, 0.0) or 0.0
            per = ductlanes.refine(pl, chains, root, width, z, off)  # v16.2: ветки со своей полосой
            shifted = offset_tree(chains, root, off, False, per)
            for ch in shifted:
                pl.res.lines.append(_route(ch, z, size))
        pl.res.nodes.append(NodeMark("M-NODE", "grille", pl.node_xy(end), z, None, "smoke"))
    if long_stubs:
        pl.issue(
            "smoke_dp_stub_long",
            f"справка: ДП: путь от шахты до единственного помещения типа длиннее "
            f"{stub / 1000:.1f} м ({', '.join(long_stubs)}) — подпор подводится по коридору, "
            "проверить трассу",
        )
    if sizeless:
        pl.issue(
            "smoke_dp_section_unknown",
            "справка: сечение воздуховодов ДП в реестре не задано — размер не указан",
        )


def _path_to(pl: Planner, node: int | None, regex: re.Pattern[str]) -> list[int]:
    """Путь от узла шахты до ближайшего по стоимости узла обслуживаемого помещения."""
    targets = _target_nodes(pl, regex)
    if node is None or not targets:
        return []
    tree = spt(pl.rg, [node], targets, True)
    reached = [t for t in targets if math.isfinite(tree[t])]
    if not reached:
        return []
    return node_path(tree, min(reached, key=lambda t: (tree[t], t)))


def _route(chain: list[tuple[float, float]], z: float, size: str | None) -> Line3D:
    return Line3D(LAYER["DP"], [(x, y, z) for x, y in chain], None, "route", size=size)


def _vertical_only(pl: Planner) -> None:
    serves = _serves(pl)
    rows: list[str] = []
    for e in pl.registry or []:
        if e.system in ("KDU", "TRV") or (e.system == "DP" and e.serves not in serves):
            rows.append(f"{e.system} {e.mark}")
    if rows:
        pl.issue(
            "smoke_vertical_only",
            f"справка: горизонталей нет, только стояки: {', '.join(rows)}",
        )


def route(pl: Planner) -> None:
    """Горизонтали ДУ и ДП по реестру; без реестра ничего не строится."""
    if pl.registry is None:
        return
    note_floor_unknown(pl, ("DU", "DP"))
    _du(pl)
    _dp(pl)
    _vertical_only(pl)
    ductlanes.dip_crossings(pl)  # v16: утки на пересечениях коробов вентиляции и ДП
    ductlanes.tier_side_by_side(pl)  # v16.4: нижний ярус, где короба легли друг на друга
