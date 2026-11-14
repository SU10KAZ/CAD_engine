"""Вентиляция квартир и МОП (v12, А4): вытяжка VZH, местный отсос MO, вытяжка МОП VMOP.

Стояки ставит riserplan_air по реестру; здесь — горизонтали от активных стояков этажа:
коридорное дерево со смещением слоя, проход через входную дверь, дерево внутри квартиры до решёток.
Ось воздуховода — на vent_axis_below_slab_mm ниже низа плиты. Без реестра стояков горизонталей нет.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from cad_mep import aptpos, ductlanes, fixtures
from cad_mep.bundle import halo
from cad_mep.result import Line3D, NodeMark, Pt
from cad_mep.risers import RiserEntry
from cad_mep.rooms import Apartment, Shaft
from cad_mep.route import node_path, spt, tree_chains
from cad_mep.routes3d import default_duct_w
from cad_mep.topology import crossing_count
from cad_mep.treeoff import offset_tree

if TYPE_CHECKING:
    from cad_mep.systems import Planner

LAYER = {"VZH": "M-OV-VZH", "MO": "M-OV-MO", "VMOP": "M-OV-VMOP"}
FLOOR_UNKNOWN = "vent_floor_unknown"


@dataclass(frozen=True)
class Slot:
    """Стояк реестра, поставленный на этаже: шахта, место в ней и запись реестра."""

    shaft: Shaft
    key: str
    entry: RiserEntry
    order: float


@dataclass(frozen=True)
class Grille:
    room_id: str
    name: str
    node: int


def floor_number(pl: Planner) -> int | None:
    """Номер этажа, если планировщик его знает (атрибут floor_no); иначе None."""
    value = getattr(pl, "floor_no", None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def size_of(e: RiserEntry) -> str | None:
    """Сечение воздуховода из реестра: «AxB» или «ØD»; не задано — None."""
    if e.section_mm is not None:
        return f"{e.section_mm[0]}x{e.section_mm[1]}"
    if e.d_mm is not None:
        return f"Ø{e.d_mm}"
    return None


def active_slots(pl: Planner, system: str) -> list[Slot]:
    """Свои стояки системы, активные на этаже: role own и этаж в floors (не задан — все этажи)."""
    floor_no = floor_number(pl)
    out: list[Slot] = []
    by_id = {s.id: s for s in pl.m.shafts}
    for (sid, key), e in pl.slot_tag.items():
        if e.system != system or e.role != "own" or sid not in by_id:
            continue
        if (
            e.floors is not None
            and floor_no is not None
            and not (e.floors[0] <= floor_no <= e.floors[1])
        ):
            continue
        out.append(Slot(by_id[sid], key, e, pl.riser_x[sid][key]))
    return sorted(out, key=lambda s: (s.shaft.id, s.order))


def note_floor_unknown(pl: Planner, systems: tuple[str, ...]) -> None:
    """Один раз за прогон: у записей own задан floors, а номер этажа планировщику не передан."""
    if floor_number(pl) is not None or any(i.code == FLOOR_UNKNOWN for i in pl.res.issues):
        return
    marks = sorted(
        e.mark
        for e in (pl.registry or [])
        if e.system in systems and e.role == "own" and e.floors is not None
    )
    if marks:
        pl.issue(
            FLOOR_UNKNOWN,
            "справка: номер этажа неизвестен — активными считаются все стояки role=own, "
            f"этажи из реестра не проверены ({', '.join(marks)})",
        )


def _rooms(
    pl: Planner,
    ap: Apartment,
    regex: re.Pattern[str],
    shift_mm: float = 0.0,
    over_hob: bool = False,
) -> list[Grille]:
    """Помещения квартиры по названию из экспликации: узел сетки у центра помещения.

    shift_mm — сдвиг решётки по x от центра (МО в кухне не совпадает с VZH); узел сдвинутой
    точки не найден — решётка остаётся у центра.
    over_hob — решётка над варочной плитой помещения (fixtures считаются до вентиляции): узел у
    центра плиты; плиты или узла нет — как без флага.
    """
    radius = pl.p.num("vent_grille_node_radius_mm")
    pts: dict[str, list[tuple[float, float]]] = {}
    comp_of: dict[str, int] = {}
    for cid in ap.comps:
        for rl in pl.m.comps[cid].room_labels:
            row = pl.expl.get(rl.room_id)
            if row is None or not regex.search(row.name.lower()):
                continue
            pts.setdefault(rl.room_id, []).append(rl.word.c)
            comp_of.setdefault(rl.room_id, cid)
    out: list[Grille] = []
    taken: set[int] = set()
    for rid in sorted(pts):
        cx = sum(p[0] for p in pts[rid]) / len(pts[rid])
        cy = sum(p[1] for p in pts[rid]) / len(pts[rid])
        node = None
        if over_hob:
            hob = next(
                (
                    h
                    for h in fixtures.hobs_of(pl, ap.idx)
                    if h.room_id == rid and h.comp == comp_of[rid]
                ),
                None,
            )
            if hob is not None:
                node = pl.rg.node(hob.xy[0], hob.xy[1], r_mm=radius, comp=comp_of[rid])
        if node is None and shift_mm:
            node = pl.rg.node(cx + shift_mm, cy, r_mm=radius, comp=comp_of[rid])
        if node is None:
            node = pl.rg.node(cx, cy, r_mm=radius, comp=comp_of[rid])
        if node is not None and node not in taken:
            taken.add(node)
            out.append(Grille(rid, pl.expl[rid].name, node))
    return out


def _pick(
    pl: Planner,
    slots: list[Slot],
    targets: dict[int, int],
    allowed: dict[int, list[Slot]] | None = None,
) -> tuple[dict[int, Slot], dict[int, list[int]]]:
    """Квартира -> стояк: ближайшая по пути коридора шахта, внутри шахты — наименее загруженный.

    allowed — квартира -> стояки, названные для неё в реестре (aptpos); квартира вне словаря
    выбирает среди всех стояков. Возвращает выбор и путь от шахты до МОП-стороны двери каждой
    квартиры (узлы сетки).
    """
    nodes: dict[tuple[str, str], int] = {}
    closed = closed_nodes(pl)
    for s in slots:
        n = vent_shaft_node(pl, s.shaft, closed)
        if n is None:
            only_closed = pl.shaft_node(s.shaft) is not None
            pl.issue(
                "vent_no_path",
                f"{s.entry.system} {s.entry.mark}: у шахты {s.shaft.id} нет выхода в МОП"
                + (" (рядом только лестничная клетка)" if only_closed else "")
                + " — горизонталь не построена, вопрос к документации",
            )
            continue
        nodes[(s.shaft.id, s.key)] = n
    groups: dict[tuple[tuple[str, str], ...], tuple[list[Slot], dict[int, int]]] = {}
    for ai, node in targets.items():
        group = [s for s in (allowed or {}).get(ai, slots) if (s.shaft.id, s.key) in nodes]
        key = tuple((s.shaft.id, s.key) for s in group)
        groups.setdefault(key, (group, {}))[1][ai] = node
    load: dict[tuple[str, str], int] = {}
    pick: dict[int, Slot] = {}
    paths: dict[int, list[int]] = {}
    for group, part in groups.values():
        got, way = _pick_among(pl, group, nodes, part, load)
        pick.update(got)
        paths.update(way)
    return pick, paths


def _pick_among(
    pl: Planner,
    slots: list[Slot],
    nodes: dict[tuple[str, str], int],
    targets: dict[int, int],
    load: dict[tuple[str, str], int],
) -> tuple[dict[int, Slot], dict[int, list[int]]]:
    rg = pl.rg
    by_node: dict[int, list[Slot]] = {}
    for s in slots:
        by_node.setdefault(nodes[(s.shaft.id, s.key)], []).append(s)
    if not by_node or not targets:
        return {}, {}
    closed = closed_nodes(pl)  # путь — по коридору, не через квартиры и лестницы
    forest = spt(rg, list(by_node), set(targets.values()), extra=closed)
    pick: dict[int, Slot] = {}
    paths: dict[int, list[int]] = {}
    for ai in sorted(targets):
        path = node_path(forest, targets[ai])
        if not path or path[0] not in by_node:
            continue
        slot = min(by_node[path[0]], key=lambda s: (load.get((s.shaft.id, s.key), 0), s.order))
        load[(slot.shaft.id, slot.key)] = load.get((slot.shaft.id, slot.key), 0) + 1
        pick[ai] = slot
        paths[ai] = path
    return pick, paths


def _lead(pl: Planner, slot: Slot, z: float, node: int) -> None:
    """Подводка от стояка до узла коридора; сечение — только на этом участке."""
    pl.leadin(slot.shaft, LAYER[slot.entry.system], z, node, slot.key)
    pl.res.lines[-1].size = size_of(slot.entry)


def closed_nodes(pl: Planner) -> dict[int, float]:
    """Узлы, закрытые для коридорных деревьев вентиляции: квартиры и лестничные клетки (v16.2).

    Лестничная клетка — помещение МОП, чьё название в экспликации подходит под
    vent_closed_room_regex: коллектор вытяжки квартир через неё не идёт, даже если это
    единственный выход шахты (тогда горизонтали нет и вопрос к документации).
    """
    bad = (pl.node_comp > 0) & ~pl.node_mop
    rx = re.compile(pl.p.text("vent_closed_room_regex"), re.IGNORECASE)
    stairs = [
        c.id
        for c in pl.m.comps.values()
        if any(
            (row := pl.L.expl.get(rl.room_id)) is not None and rx.search(row.name)
            for rl in c.room_labels
        )
    ]
    if stairs:
        bad = bad | np.isin(pl.node_comp, stairs)
    return dict.fromkeys(np.nonzero(bad)[0].tolist(), math.inf)


def vent_shaft_node(pl: Planner, sh: Shaft, closed: dict[int, float]) -> int | None:
    """Узел выхода шахты в МОП, не закрытый для вентиляции: ближайший открытый в радиусе."""
    n = pl.shaft_node(sh)
    if n is None or n not in closed or sh.mop_exit is None:
        return n
    xy = np.asarray(pl.rg.xy)
    d = np.hypot(xy[:, 0] - sh.mop_exit[0], xy[:, 1] - sh.mop_exit[1])
    ok = pl.node_mop & (d <= pl.p.num("shaft_node_radius_mm"))
    if closed:
        ok[np.fromiter(closed, dtype=np.int64)] = False
    if not ok.any():
        return None
    return int(np.argmin(np.where(ok, d, np.inf)))


def grow_tree(pl: Planner, root: int, goals: list[int]) -> list[list[int]]:
    """Пути от корня до целей по коридору (не через квартиры и лестницы); см. grow_paths."""
    width = float(default_duct_w(LAYER["VZH"], pl.p))
    return grow_paths(pl, root, goals, closed_nodes(pl), width)


def grow_paths(
    pl: Planner, root: int, goals: list[int], closed: dict[int, float], width: float
) -> list[list[int]]:
    """Пути от корня до целей; дерево растёт: каждая цель — к ближайшему узлу дерева.

    Раздельные кратчайшие пути от корня к каждой цели идут соседними рядами сетки (параллельные
    линии через один шаг сетки), поэтому следующая цель подключается к уже построенному дереву.
    Цели берутся по возрастанию цены пути от корня и остаются листьями дерева: путь к другой
    цели через дверной узел (решётку) не идёт. v16.3: клетки вдоль дерева ближе width +
    vent_lane_gap_mm (кроме самого дерева) дороже на vent_tree_halo_cost_mm за клетку: новая
    ветка отходит от дерева тройником, а не идёт рядом через 50 мм (такие пары после упрощения
    ложились внахлёст); то же дерево — и внутри квартиры (раньше там был один SPT).
    """
    rg = pl.rg
    first = spt(rg, [root], set(goals), extra=closed)
    parent: dict[int, int | None] = {root: None}
    leaves = set(goals)
    radius = width + pl.p.num("vent_lane_gap_mm")
    cost = pl.p.num("vent_tree_halo_cost_mm")
    out: list[list[int]] = []
    for goal in sorted(set(goals), key=lambda g: (first[g], g)):
        if goal not in parent:
            near = {n: cost for n in halo(rg, parent.keys(), radius) if n not in parent}
            shut = {**near, **closed, **dict.fromkeys(leaves - {goal}, math.inf)}
            src = [n for n in parent if n == root or n not in leaves]
            tail = node_path(spt(rg, src, {goal}, extra=shut), goal)
            if not tail:
                continue
            for a, b in pairwise(tail):
                parent.setdefault(b, a)
        chain: list[int] = []
        cur: int | None = goal
        while cur is not None:
            chain.append(cur)
            cur = parent[cur]
        out.append(chain[::-1])
    return out


def as_tree(paths: list[list[int]]) -> list[list[int]]:
    """Пути от одного корня сводятся к дереву: у каждого узла один родитель.

    Кратчайшие пути по сетке к разным целям могут идти через одни узлы разными рядами
    (лесенка из параллельных цепочек через 50 мм). Новый путь берёт готовый маршрут до последнего
    своего узла, уже лежащего в дереве, и добавляет только хвост. Сначала самые длинные пути:
    магистраль задаёт ряд, короткие ответвления примыкают к ней.
    """
    parent: dict[int, int | None] = {}
    out: list[list[int]] = []
    for path in sorted(paths, key=lambda q: -len(q)):
        if not path:
            continue
        if not parent:
            parent[path[0]] = None
        elif path[0] not in parent:
            out.append(path)  # другой корень — оставляем как есть
            continue
        last = max((i for i, n in enumerate(path) if n in parent), default=0)
        head: list[int] = []
        cur: int | None = path[last]
        while cur is not None:
            head.append(cur)
            cur = parent[cur]
        head.reverse()
        full = [*head, *path[last + 1 :]]
        for a, b in pairwise(full):
            parent.setdefault(b, a)
        out.append(full)
    return out


def _net_of(slot: Slot) -> str:
    return f"{slot.shaft.id}|{slot.key}"


def _lane_offset(
    pl: Planner,
    layer: str,
    chains: list[list[Pt]],
    root: Pt,
    hard: list[list[Pt]],
    z: float,
) -> tuple[float, dict[int, float]]:
    """Смещение полосы коридорного дерева (v16: с учётом ширины короба, ductlanes).

    hard — линии своей сети: новых пересечений с ними быть не должно. Кандидаты — смещение слоя,
    vent_lane_try_mult (кратно ему) и сдвиги на шаг «ширина короба + зазор»; выбирается
    наименьшее наложение коробов на этой отметке и выход полосы в стену. Без новых пересечений со
    своей сетью нет ни одного — остаётся смещение слоя с замечанием.
    """
    base = pl.offsets.get(layer, 0.0)
    tol = pl.p.num("topo_end_tol_mm")
    width = float(default_duct_w(layer, pl.p))
    was_hard = crossing_count(hard, tol)
    offs = ductlanes.candidates(
        pl, base, width, [base * m for m in pl.p.nums("vent_lane_try_mult")]
    )

    def reject(off: float) -> bool:
        return crossing_count(hard + offset_tree(chains, root, off, False), tol) > was_hard

    best = ductlanes.best_offset(pl, chains, root, width, z, offs, base, reject)
    if best is not None:
        chosen = best

        def reject_per(per: dict[int, float]) -> bool:
            moved = offset_tree(chains, root, chosen, False, per)
            return crossing_count(hard + moved, tol) > was_hard

        return best, ductlanes.refine(pl, chains, root, width, z, best, reject_per)
    pl.issue(
        "vent_lane_crossing",
        f"{layer}: полоса коридорного дерева пересекает линии своей сети при всех пробных "
        "смещениях, оставлено смещение слоя",
    )
    return base, {}


def _inner_lane(pl: Planner, chains: list[list[Pt]], ai: int, z: float) -> list[list[Pt]]:
    """Полоса дерева внутри квартиры (v16.2): VZH и МО шли от входной двери к кухне одной линией.

    Дерево от МОП-стороны входной двери смещается целиком (и ветками — ductlanes.refine) туда, где
    оно меньше ложится на уже проложенные трубы вентиляции на этой отметке и не уходит в стену;
    без наложений остаётся на месте. Концы у решёток возвращаются на узлы решёток.
    """
    if not chains:
        return chains
    root = pl.node_xy(pl.entry[ai][2])
    width = pl.p.num("vent_leadin_dn_mm")
    offs = ductlanes.candidates(pl, 0.0, width)
    off = ductlanes.best_offset(pl, chains, root, width, z, offs, 0.0) or 0.0
    per = ductlanes.refine(pl, chains, root, width, z, off)
    return offset_tree(chains, root, off, False, per)


def _apartments(
    pl: Planner,
    system: str,
    z: float,
    conflict: dict[int, set[str]],
    lows: dict[int, float],
) -> None:
    slots = active_slots(pl, system)
    if not slots:
        return
    layer = LAYER[system]
    rg = pl.rg
    regex = re.compile(
        pl.p.text("vent_mo_room_regex" if system == "MO" else "vent_exhaust_room_regex")
    )
    shift = pl.p.num("vent_mo_grille_shift_mm") if system == "MO" else 0.0
    over_hob = system == "MO" and pl.p.count("vent_mo_over_hob") > 0
    # внутри квартиры — дерево от МОП-стороны входной двери до решёток
    inner: dict[int, tuple[list[Grille], list[list[int]]]] = {}
    for ap in pl.m.apts.values():
        grilles = _rooms(pl, ap, regex, shift, over_hob)
        if ap.idx not in pl.entry:
            pl.issue(
                "vent_no_path",
                f"{ap.number}: вентиляция {system} — нет точки входа в квартиру",
                ap,
            )
            continue
        if not grilles:
            pl.issue(
                "vent_no_path",
                f"{ap.number}: вентиляция {system} — помещений под решётки не найдено",
                ap,
            )
            continue
        n_in, _, n_mop = pl.entry[ap.idx]
        door = node_path(spt(rg, [n_mop], [n_in]), n_in)  # проход через входную дверь
        # v16.3: дерево растёт от входа (ветки к решёткам не идут рядом друг с другом)
        grown = grow_paths(
            pl,
            n_in,
            [g.node for g in grilles],
            pl.foreign(ap.idx),
            pl.p.num("vent_leadin_dn_mm"),
        )
        by_goal = {p[-1]: p for p in grown if p}
        reached: list[Grille] = []
        paths: list[list[int]] = []
        for g in grilles:
            path = by_goal.get(g.node, [])
            if path and door:
                reached.append(g)
                paths.append([*door, *path[1:]])
            else:
                pl.issue(
                    "vent_no_path",
                    f"{ap.number}: вентиляция {system} — путь до {g.room_id} {g.name} не найден",
                    ap,
                )
        if paths:
            inner[ap.idx] = (reached, paths)
    allowed, outside = aptpos.allowed_slots(pl, system, slots, [pl.m.apts[a] for a in inner])
    pick, corridor = _pick(pl, slots, {a: pl.entry[a][2] for a in inner}, allowed)
    for ai in outside:
        if ai in pick:
            ap = pl.m.apts[ai]
            pl.issue(
                aptpos.NOT_IN_REGISTRY,
                f"{ap.number}: {system} — квартира не названа в таблице систем реестра, "
                f"назначена ближайшей {pick[ai].entry.mark}, вопрос к документации",
                ap,
            )
    for ai in inner:
        if ai not in pick:
            ap = pl.m.apts[ai]
            pl.issue(
                "vent_no_path",
                f"{ap.number}: вентиляция {system} — путь от шахты по коридору не найден",
                ap,
            )
    by_slot: dict[tuple[str, str], list[int]] = {}
    for ai, slot in pick.items():
        by_slot.setdefault((slot.shaft.id, slot.key), []).append(ai)
    fixed: list[tuple[str | None, list[Pt]]] = [
        (ln.net, [(x, y) for x, y, _ in ln.pts]) for ln in pl.res.lines if ln.layer == layer
    ]
    for ai in sorted(pick):  # линии внутри квартир строятся ниже, но пересекать их нельзя
        net = _net_of(pick[ai])
        fixed += [(net, ch) for ch in tree_chains(rg, inner[ai][1], pl.simplify)]
    for slot in slots:
        apt_ids = sorted(by_slot.get((slot.shaft.id, slot.key), []))
        if not apt_ids:
            continue
        net = _net_of(slot)
        n0 = corridor[apt_ids[0]][0]
        lead_from = len(pl.res.lines)
        _lead(pl, slot, z, n0)
        chains = tree_chains(rg, grow_tree(pl, n0, [corridor[a][-1] for a in apt_ids]), pl.simplify)
        root = pl.node_xy(n0)
        hard = [c for n, c in fixed if n is None or n == net]
        off, per = _lane_offset(pl, layer, chains, root, hard, z)
        base = pl.offsets.get(layer, 0.0)
        pl.offsets[layer] = off  # add_chains берёт смещение слоя из planner
        try:
            first = len(pl.res.lines)
            pl.add_chains(layer, chains, z, None, root, per=per)
        finally:
            pl.offsets[layer] = base
        for ln in pl.res.lines[lead_from:]:
            ln.net = net
        fixed += [(net, [(x, y) for x, y, _ in ln.pts]) for ln in pl.res.lines[first:]]
        if system == "VZH":  # дроссель-клапан у коллектора системы, перед стояком (ИОС4.2:532)
            pl.res.nodes.append(NodeMark("M-NODE", "throttle", root, z, None, "vent"))
    for ai in sorted(pick):
        ap, slot = pl.m.apts[ai], pick[ai]
        reached, paths = inner[ai]
        for ch in _inner_lane(pl, tree_chains(rg, paths, pl.simplify), ai, z):
            pl.res.lines.append(
                Line3D(layer, [(x, y, z) for x, y in ch], ai, "route", net=_net_of(slot))
            )
        for g in reached:
            pl.res.nodes.append(
                NodeMark("M-NODE", "grille", pl.node_xy(g.node), z, ai, "vent", room=g.room_id)
            )
        pl.apt_info(ap)[f"vent_{system.lower()}"] = {
            "mark": slot.entry.mark,
            "shaft": slot.shaft.id,
            "rooms": [g.room_id for g in reached],
        }
        conflict.setdefault(ai, set()).add(slot.entry.mark)
        lows[ai] = min(lows.get(ai, math.inf), z - pl.p.num("vent_duct_h_mm") / 2)
        if system == "VZH":  # КПР над входом в каждую обслуживаемую квартиру (ИОС4.2:532)
            entry_door = ap.entry_door
            if entry_door is not None:
                pl.res.nodes.append(NodeMark("M-NODE", "kpr", entry_door.mid, z, ai, "vent"))
    if system == "VZH" and len(slots) > 1 and allowed is None:
        rows = ", ".join(
            f"{pl.m.apts[a].number} → {pick[a].entry.mark}"
            for a in sorted(pick, key=lambda a: pl.m.apts[a].number)
        )
        pl.issue(
            "vent_assignment_by_distance",
            f"справка: активных стояков VZH {len(slots)}, квартира назначена ближайшему по "
            f"пути коридора: {rows}",
        )
    if system == "MO" and pick:
        pl.issue(
            "vent_mo_path_assumed",
            "справка: путь МО через коридор к кухням — допущение (ИОС4.2 не описывает)",
        )


def _long_run(pl: Planner, slot: Slot, n0: int) -> tuple[int, float]:
    """Самая дальняя по пути точка коридора (того же помещения МОП) от шахты и длина пути, мм."""
    comp = int(pl.node_comp[n0])
    closed = dict.fromkeys(np.nonzero(pl.node_comp != comp)[0].tolist(), math.inf)
    tree = spt(pl.rg, [n0], None, extra=closed)
    cost = np.array(tree.dist4, dtype=np.float64).reshape(-1, 4).min(axis=1)
    cost[pl.node_comp != comp] = -1.0
    cost[~np.isfinite(cost)] = -1.0
    far = int(np.argmax(cost))
    path = node_path(tree, far)
    return far, pl.path_len_mm(path) if path else 0.0


def _mop(pl: Planner, z: float) -> None:
    """VMOP: решётка у шахты; если дальняя точка коридора дальше порога — линия до неё."""
    slots = active_slots(pl, "VMOP")
    limit = pl.p.num("vent_mop_long_run_mm")
    placed = False
    for slot in slots:
        n0 = pl.shaft_node(slot.shaft)
        if n0 is None:
            pl.issue(
                "vent_no_path",
                f"VMOP {slot.entry.mark}: у шахты {slot.shaft.id} нет выхода в МОП — "
                "горизонталь не построена",
            )
            continue
        _lead(pl, slot, z, n0)
        end = n0
        far, length = _long_run(pl, slot, n0)
        if length > limit and far != n0:
            path = node_path(spt(pl.rg, [n0], [far]), far)
            if path:
                pl.add_chains(
                    LAYER["VMOP"], tree_chains(pl.rg, [path], pl.simplify), z, None, pl.node_xy(n0)
                )
                end = far
        pl.res.nodes.append(NodeMark("M-NODE", "grille", pl.node_xy(end), z, None, "vent"))
        placed = True
    if placed:
        pl.issue(
            "vent_mop_grilles_assumed",
            "справка: решётки вытяжки МОП — допущение: у шахты, а при пути больше "
            f"{limit / 1000:.0f} м до дальней точки коридора — на конце линии до неё",
        )


def route(pl: Planner) -> None:
    """Горизонтали VZH, MO и VMOP по реестру стояков; без реестра ничего не строится."""
    if pl.registry is None:
        return
    systems = tuple(LAYER)
    note_floor_unknown(pl, (*systems, "DU", "DP"))
    z = pl.levels.slab_bottom_mm - pl.p.num("vent_axis_below_slab_mm")
    conflict: dict[int, set[str]] = {}
    lows: dict[int, float] = {}
    for system in ("VZH", "MO"):
        _apartments(pl, system, z, conflict, lows)
    _mop(pl, z)
    for system in systems:
        slots = active_slots(pl, system)
        if slots and any(size_of(s.entry) is None for s in slots):
            pl.issue(
                "vent_section_unknown",
                f"справка: сечение воздуховодов {system} в реестре не задано — размер "
                "у стояка не указан",
            )
    need = pl.zf + pl.p.num("vent_door_top_mm") + pl.p.num("vent_over_door_gap_mm")
    for ai in sorted(conflict, key=lambda a: pl.m.apts[a].number):
        low = lows[ai]
        if low < need:
            ap = pl.m.apts[ai]
            pl.issue(
                "vent_over_door_conflict",
                f"{ap.number}: воздуховод ({', '.join(sorted(conflict[ai]))}) над входной дверью — "
                f"низ короба {low - pl.zf:.0f} мм от пола, нужно не ниже {need - pl.zf:.0f} мм "
                f"(верх двери {pl.p.num('vent_door_top_mm'):.0f} мм + зазор "
                f"{pl.p.num('vent_over_door_gap_mm'):.0f} мм)",
                ap,
            )
