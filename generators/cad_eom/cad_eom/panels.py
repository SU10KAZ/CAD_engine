"""Щиты: вводы квартир, ЩЭ в нишах шахт ЭО (по одному на квартирный стояк), квартиры — по ближайшей
нише и поровну между её щитами, ЩМк в прихожей у входной двери, шкаф СС рядом со щитами ниши."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise

from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from cad_eom import geo
from cad_eom.model import FloorPanel, Niche, Pt, Result
from cad_eom.params import EomParams
from cad_eom.riser_room import riser_marks, riser_walls, use_wall
from cad_eom.site import Site
from cad_eom.walls import Spot, clash, clear_wall
from cad_mep.dxfin import Door
from cad_mep.errors import EXIT_NO_ROUTES, MepError
from cad_mep.rooms import Apartment, Shaft
from cad_mep.route import node_path

# щит напротив шахты и ряд посередине ниши сдвигаются вдоль стены не дальше 1 м
ROW_SHIFTS_MM = sorted((100.0 * i for i in range(-10, 11)), key=lambda v: (abs(v), v))
SETTLE_LIMIT = 20_000  # проб при расстановке рядов соседних ниш
RISER_EDGE_MM = 60.0  # стояк не ближе этого к стенке шахты, если подпись стоит вне её


@dataclass
class Entry:
    """Вход в квартиру: дверь, направления, узлы сетки по обе стороны проёма."""

    apt: Apartment
    door: Door
    mid: Pt
    u: Pt  # вдоль проёма: от петли к ручке
    n_apt: Pt  # нормаль проёма в квартиру
    mop_comp: int
    apt_comp: int
    n_mop: int  # узел МОП у двери
    n_in: int  # узел квартиры у двери


@dataclass
class ShellPanel:
    """ЩМк: точка на лицевой грани стены, нормаль в помещение, узел сетки рядом, помещение."""

    face: Pt
    normal: Pt
    node: int
    comp: int
    how: str


def entries(s: Site, res: Result) -> dict[int, Entry]:
    m, rg, p = s.m, s.rg, s.p
    out: dict[int, Entry] = {}
    side = p.num("door_side_mm")
    r = p.num("door_side_radius_mm")
    for ap in m.apts.values():
        d = ap.entry_door
        if d is None or ap.entry_apt_comp is None or ap.entry_mop_comp is None:
            res.issue("apt_no_entry", f"{ap.number}: входная дверь из МОП не найдена", ap.number)
            continue
        nrm = d.normal()
        mid = d.mid
        n_apt = nrm
        for k in range(100, 1100, 50):
            a = geo.comp_at(m, geo.add(mid, nrm, k))
            b = geo.comp_at(m, geo.add(mid, nrm, -k))
            if a == ap.entry_apt_comp or b == ap.entry_mop_comp:
                break
            if b == ap.entry_apt_comp or a == ap.entry_mop_comp:
                n_apt = (-nrm[0], -nrm[1])
                break
        u = geo.unit(geo.sub(d.b, d.a))
        p_mop, p_in = geo.add(mid, n_apt, -side), geo.add(mid, n_apt, side)
        n_mop = rg.node(*p_mop, r_mm=r, only_mop=True)
        n_in = rg.node(*p_in, r_mm=r, comp=ap.entry_apt_comp) or rg.node(*p_in, r_mm=r)
        if n_mop is None or n_in is None:
            res.issue(
                "apt_entry_outside",
                f"{ap.number}: у входной двери нет проходимых клеток сетки (МОП или квартира)",
                ap.number,
            )
            continue
        out[ap.idx] = Entry(ap, d, mid, u, n_apt, ap.entry_mop_comp, ap.entry_apt_comp, n_mop, n_in)
    return out


# ---------- ниша ЭО
def _clusters(shafts: list[Shaft], gap: float) -> list[list[Shaft]]:
    parent = list(range(len(shafts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(shafts)):
        for j in range(i + 1, len(shafts)):
            if geo.dist(shafts[i].centroid, shafts[j].centroid) <= gap:
                parent[find(j)] = find(i)
    groups: dict[int, list[Shaft]] = {}
    for i, sh in enumerate(shafts):
        groups.setdefault(find(i), []).append(sh)
    out = [sorted(g, key=lambda q: (q.centroid[0], q.centroid[1])) for g in groups.values()]
    return sorted(out, key=lambda g: (round(g[0].centroid[0]), round(g[0].centroid[1])))


def shaft_face(s: Site, sh: Shaft) -> tuple[Pt, Pt, int] | None:
    """Лицевая грань ниши шахты со стороны МОП напротив центра шахты: точка, нормаль в МОП,
    помещение МОП. Нормаль — от ближайшей к выходу в МОП точки контура шахты."""
    if sh.id in s.riser_rooms:  # стояки в помещении МОП: грань — стена за ними
        return s.riser_rooms[sh.id]
    if sh.mop_exit is None:
        return None
    ex = sh.mop_exit
    comp = geo.comp_at(s.m, ex)
    q = sh.centroid
    if sh.contour is not None and not sh.contour.is_empty:
        near = sh.contour.exterior.interpolate(sh.contour.exterior.project(Point(ex)))
        q = (float(near.x), float(near.y))
    v = geo.sub(ex, q)
    n = geo.axis_snap(v if math.hypot(*v) > 1.0 else geo.sub(ex, sh.centroid))
    step = s.m.gr.step / 2
    k = 0.0
    while k <= 2500.0:
        if geo.comp_at(s.m, geo.add(sh.centroid, n, k)) == comp:
            return (geo.add(sh.centroid, n, k - step / 2), n, comp)
        k += step
    face = geo.face_along(s.m, comp, geo.add(ex, n, 150.0), (-n[0], -n[1]), 600.0)
    return (face or ex, n, comp)


# ---------- сколько щитов и чьи квартиры
def panel_quota(loads: Sequence[int], count: int | None, cap: int) -> list[int]:
    """Щитов в каждой нише. Не задано — минимум, по cap квартир на щит; задано — по одному на нишу,
    остальные туда, где на щит приходится больше квартир (count не меньше числа ниш)."""
    if count is None:
        return [max(1, math.ceil(n / cap)) for n in loads]
    out = [1] * len(loads)
    for _ in range(count - len(loads)):
        out[max(range(len(loads)), key=lambda i: (loads[i] / out[i], -i))] += 1
    return out


def _orders(sizes: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """Разные расстановки размеров, от больших к меньшим; повторы не перебираются."""
    if not sizes:
        yield ()
    for first in sorted(set(sizes), reverse=True):
        rest = list(sizes)
        rest.remove(first)
        for tail in _orders(rest):
            yield (first, *tail)


def door_groups(
    far: Mapping[tuple[int, int], float],
    doors: Sequence[int],
    k: int,
    sizes: Sequence[int] | None = None,
) -> list[list[int]]:
    """Квартиры ниши — на k групп поровну (разница не больше одной), соседние двери вместе.

    far — расстояние по коридору между дверями. Двери выстраиваются вдоль коридора — по разности
    расстояний до двух самых далёких друг от друга, — группы берутся подряд; кому достаётся лишняя
    квартира, решает сумма расстояний внутри групп.
    sizes — размеры групп, заданные человеком (k чисел, в сумме все двери): тогда не поровну, а
    какой группе какой размер, решает та же сумма.
    """
    order = sorted(doors)
    if len(order) > 1:
        a, b = max(combinations(order, 2), key=lambda q: far[q])
        order.sort(key=lambda d: (far[d, a] - far[d, b], d))
    small, extra = divmod(len(order), k)
    variants: Iterable[tuple[int, ...]] = (
        (tuple(small + (g in big) for g in range(k)) for big in combinations(range(k), extra))
        if sizes is None
        else _orders(sizes)
    )
    best: tuple[float, list[list[int]]] | None = None
    for variant in variants:
        groups: list[list[int]] = []
        i = 0
        for size in variant:
            groups.append(order[i : i + size])
            i += size
        cost = sum(far[q] for g in groups for q in combinations(g, 2))
        if best is None or cost < best[0] - 1e-6:
            best = (cost, groups)
    return best[1] if best is not None else [[] for _ in range(k)]


def mark_offsets(marks: Sequence[float], k: int, room_mm: float) -> list[list[float]]:
    """Места k щитов у меток стояков вдоль стены с шагом не меньше room_mm, самый тесный набор —
    первым. Метка ближе ширины щита к соседней — не место щита (стояк СПЗ)."""
    picks = [
        list(q)
        for q in combinations(sorted(set(marks)), k)
        if all(b - a >= room_mm for a, b in pairwise(q))
    ]
    return sorted(picks, key=lambda q: (round(q[-1] - q[0], 3), q))


def drawn_width(p: EomParams, width_mm: int | None) -> int:
    """Ширина щита на чертеже: не определена — наибольшая из таблицы."""
    if width_mm is not None:
        return width_mm
    return round(max(p.num_map("panel_floor_width_by_apts").values()))


# ---------- ниши и щиты
def floor_panels(
    s: Site,
    ents: dict[int, Entry],
    res: Result,
    count: int | None = None,
    width_mm: int | None = None,
    apts: Sequence[int] | None = None,
) -> list[Niche]:
    """Ниши шахт ЭО и щиты в них. count — щитов на этаже (столько, сколько квартирных стояков
    приходит на этаж по схеме ВРУ), width_mm — ширина корпуса, apts — квартир на каждом щите по
    нагрузке стояков; всё задаёт человек. apts действует, когда ниша с квартирами одна и числа
    сходятся с её щитами и квартирами, иначе деление поровну с замечанием."""
    p = s.p
    niches = _niches(s, res)
    _nearest(s, ents, niches)
    busy = [nc for nc in niches if nc.apts]
    if busy:
        for nc in niches:
            if not nc.apts:
                res.issue(
                    "niche_without_apartments",
                    f"ниша ЭО у шахты {nc.shaft_id}: ближайших квартир нет, щит не ставится",
                )
        niches = busy
    if count is not None and count < len(niches):
        # стояков меньше, чем ниш: щиты там, где ближе больше квартир
        ranked = sorted(range(len(niches)), key=lambda i: (-len(niches[i].apts), i))[:count]
        niches = [niches[i] for i in sorted(ranked)]
        _nearest(s, ents, niches)
    for nc in niches:
        if nc.shaft_id in s.riser_rooms:
            name = s.comp_name(s.riser_rooms[nc.shaft_id][2]) or "без названия"
            res.issue(
                "riser_in_mop_room",
                f"стояки ЭО стоят в помещении МОП «{name}», своей шахты у них нет: щиты поставлены "
                "у стены этого помещения — место проверить",
            )
    served = {a for nc in niches for a in nc.apts}
    for ai, e in sorted(ents.items()):
        if ai not in served:
            res.issue(
                "apt_no_panel_path", f"{e.apt.number}: путь от ЩЭ по МОП не найден", e.apt.number
            )
    cap = p.count("panel_floor_max_apts")
    quota = panel_quota([len(nc.apts) for nc in niches], count, cap)
    name = p.text("panel_floor_name")
    sizes = None
    if apts is not None:
        loaded = [(nc, n) for nc, n in zip(niches, quota, strict=True) if nc.apts]
        if len(loaded) == 1 and (len(apts), sum(apts)) == (loaded[0][1], len(loaded[0][0].apts)):
            sizes = apts
        else:
            fact = (
                f"в нише {len(loaded[0][0].apts)} квартир и {loaded[0][1]} щитов"
                if len(loaded) == 1
                else f"ниш с квартирами {len(loaded)}, а нужна одна"
            )
            res.issue(
                "panel_split_not_applied",
                f"деление квартир не применено: задано {'+'.join(map(str, apts))}, {fact}; "
                "квартиры поделены поровну",
            )
    rows: list[_Row] = []
    for nc, n in zip(niches, quota, strict=True):
        groups = door_groups(_door_far(s, ents, nc.apts), nc.apts, n, sizes) if n > 1 else [nc.apts]
        rows.append(_row(s, nc, groups, width_mm))
    k = 0
    for row, place in zip(rows, _settle(s, rows, res), strict=True):
        row.nc.panels = _stand(s, ents, row, place, "operator" if width_mm is not None else "table")
        for fp in row.nc.panels:
            k += 1
            fp.name = f"{name}-{k}"
            if not fp.apts:
                res.issue("panel_floor_no_apartments", f"{fp.name}: квартир нет, щит проверить")
            if len(fp.apts) > cap:
                res.issue(
                    "panel_over_capacity",
                    f"{fp.name}: {len(fp.apts)} кв. — на щит не больше {cap} (ГОСТ 32395-2020)",
                )
            if fp.apts and fp.width_mm is None:
                res.issue(
                    "panel_floor_size_unknown",
                    f"{fp.name}: {len(fp.apts)} кв. — ширина щита не задана и в таблице "
                    "(4, 5–6 кв.) её нет",
                )
    known = [fp for nc in niches for fp in nc.panels if fp.width_source == "table"]
    if known:
        res.issue(
            "panel_width_assumed",
            "ширина щитов не задана, взята по таблице: "
            + ", ".join(f"{fp.name} — {fp.width_mm} мм" for fp in known)
            + "; сверить с РД или чертежом изготовителя",
        )
    if count is None:
        res.issue(
            "panel_count_assumed",
            f"число щитов на этаже не задано: взято {k}, в каждой нише по {cap} квартир на щит; "
            "сверить со схемой ВРУ (щитов столько, сколько квартирных стояков приходит на этаж)",
        )
    return niches


def _niches(s: Site, res: Result) -> list[Niche]:
    p = s.p
    eo = [
        sh
        for sh in s.m.shafts
        if "ЭО" in sh.systems and sh.place == "mop" and sh.has_contour and sh.mop_exit
    ]
    if not eo:
        rooms, lost = _room_niches(s, res)
        if rooms:
            return rooms
        raise MepError(
            "no_eo_shaft",
            (
                "подписи ЭО стоят в помещении МОП далеко от его стен, шахт ЭО на плане нет"
                if lost
                else "на плане нет шахт ЭО с выходом в МОП"
            )
            + ": ЩЭ поставить некуда",
            EXIT_NO_ROUTES,
        )
    out: list[Niche] = []
    for grp in _clusters(eo, p.num("panel_shaft_cluster_mm")):
        sh = max(grp, key=lambda q: (q.area_m2, -q.centroid[0]))
        hit = shaft_face(s, sh)
        if hit is None:
            continue
        face, n, _comp = hit
        node = s.rg.node(*geo.add(face, n, 100.0), r_mm=600.0, only_mop=True)
        if node is None:
            res.issue("panel_floor_no_corridor", f"ниша ЭО у шахты {sh.id}: нет МОП рядом")
            continue
        out.append(Niche(sh.id, [q.id for q in grp], face, n, node))
    if not out:
        raise MepError("no_floor_panel", "ни одной ниши ЭО с выходом в МОП", EXIT_NO_ROUTES)
    return out


def _room_niches(s: Site, res: Result) -> tuple[list[Niche], int]:
    """Шахты нет, стояки ЭО — в помещениях МОП: щиты у стен этих помещений. Вторым — сколько
    подписей ЭО стоит не у стены и осталось без щита."""
    out: list[Niche] = []
    walls, lost = riser_walls(s, "ЭО")
    for w in walls:
        node = s.rg.node(*geo.add(w.face, w.normal, 100.0), r_mm=600.0, only_mop=True)
        if node is None:
            name = s.comp_name(w.comp) or "без названия"
            res.issue("panel_floor_no_corridor", f"стояки ЭО в помещении «{name}»: нет МОП рядом")
            continue
        use_wall(s, w)
        out.append(Niche(w.labels[0].id, [sh.id for sh in w.labels], w.face, w.normal, node))
    if lost:
        ids = ", ".join(sh.id for sh in lost)
        res.issue(
            "riser_off_wall",
            f"подписей ЭО в помещениях МОП не у стены: {len(lost)} ({ids}) — щиты у них не "
            "ставятся, проверить",
        )
    if out:
        ss, off = riser_walls(s, "СС")
        for w in ss:
            use_wall(s, w)
        if off:
            ids = ", ".join(sh.id for sh in off)
            res.issue(
                "riser_off_wall",
                f"подписей СС в помещениях МОП не у стены: {len(off)} ({ids}) — шкаф СС у них не "
                "ставится, проверить",
            )
    return out, len(lost)


def _nearest(s: Site, ents: dict[int, Entry], niches: list[Niche]) -> None:
    """Квартиры — по ближайшей по пути нише (одно лесное дерево по МОП, квартиры закрыты)."""
    by_node = {nc.node: nc for nc in niches}
    for nc in niches:
        nc.apts = []
    forest = s.tree(s.rg_eo, list(by_node), {e.n_mop for e in ents.values()}, s.mop_only())
    for ai, e in sorted(ents.items()):
        path = node_path(forest, e.n_mop)
        if path:
            by_node[path[0]].apts.append(ai)


def _door_far(s: Site, ents: dict[int, Entry], apts: Sequence[int]) -> dict[tuple[int, int], float]:
    """Длина пути по МОП между дверями квартир, мм (квартиры закрыты)."""
    targets = {ents[a].n_mop for a in apts}
    out: dict[tuple[int, int], float] = {}
    for a in apts:
        tree = s.tree(s.rg_eo, [ents[a].n_mop], targets, s.mop_only())
        for b in apts:
            out[a, b] = max(len(node_path(tree, ents[b].n_mop)) - 1, 0) * s.rg_eo.step
    return {(a, b): (v + out[b, a]) / 2 for (a, b), v in out.items()}


@dataclass
class _Row:
    """Ряд щитов ниши: чьи квартиры, ширины корпусов и места вдоль стены, куда его можно ставить."""

    nc: Niche
    groups: list[list[int]]
    widths: list[int | None]
    drawn: int
    shafts: list[Shaft]
    places: list[tuple[list[float], bool]]  # от середины грани ниши; True — у меток ЭО
    free: list[int]  # места на ровной стене без дверей, лучшее — первым
    in_room: bool = False  # стояки в помещении МОП: место щита — напротив подписи


def _spots(p: EomParams, nc: Niche, offs: Sequence[float], drawn: float) -> list[Spot]:
    t = geo.perp(nc.normal)
    depth = p.num("panel_floor_d_mm")
    return [Spot(geo.add(nc.face, t, o), nc.normal, drawn / 2, depth) for o in offs]


def _row(s: Site, nc: Niche, groups: list[list[int]], width_mm: int | None) -> _Row:
    """Места ряда. Один щит — напротив шахты; несколько — у меток стояков ЭО, а если меток не
    хватает или стена под ними занята — вплотную посередине ниши; не вышло — со сдвигом до 1 м."""
    p, k = s.p, len(groups)
    table = p.num_map("panel_floor_width_by_apts")
    widths = [width_mm if width_mm is not None else _table_width(table, len(g)) for g in groups]
    drawn = max(drawn_width(p, w) for w in widths)
    shafts = [sh for sh in s.m.shafts if sh.id in nc.shaft_ids]
    t = geo.perp(nc.normal)
    marks = [_along(nc, t, x.label_pt) for x in shafts]
    in_room = nc.shaft_id in s.riser_rooms
    places: list[tuple[list[float], bool]]
    if k == 1:
        # в помещении МОП щит — напротив подписи, ближайшей к середине группы
        at = sorted(marks, key=lambda v: (abs(v), v)) if in_room else []
        places = [([v], True) for v in at] + [([d], False) for d in ROW_SHIFTS_MM]
    else:
        step = drawn + p.num("panel_floor_gap_mm")
        places = [(q, True) for q in mark_offsets(marks, k, step)]
        # у стояков без шахты середина ряда — середина подписей
        lo, hi = (min(marks), max(marks)) if in_room else _span(shafts, nc, t)
        middle = [(lo + hi) / 2 + (i - (k - 1) / 2) * step for i in range(k)]
        places += [([o + d for o in middle], False) for d in ROW_SHIFTS_MM]
    comp = geo.comp_at(s.m, geo.add(nc.face, nc.normal, 150.0))
    clear = p.num("panel_floor_door_clear_mm")
    free = [
        i
        for i, (offs, _marks) in enumerate(places)
        if all(clear_wall(s, q, comp, clear) for q in _spots(p, nc, offs, drawn))
    ]
    return _Row(nc, groups, widths, drawn, shafts, places, free, in_room)


def _settle(s: Site, rows: list[_Row], res: Result) -> list[int]:
    """Место каждого ряда: первый по порядку набор, где щиты разных ниш не мешают друг другу."""
    p = s.p
    gap = p.num("panel_floor_gap_mm")
    spots = [[_spots(p, r.nc, offs, r.drawn) for offs, _marks in r.places] for r in rows]
    pick: list[int] = []
    tried = 0

    def fits(i: int, j: int) -> bool:
        return not any(
            clash(a, b, gap) for q, u in enumerate(pick) for a in spots[q][u] for b in spots[i][j]
        )

    def go(i: int) -> bool:
        nonlocal tried
        if i == len(rows):
            return True
        for j in rows[i].free or [0]:
            tried += 1
            if tried > SETTLE_LIMIT:
                return False
            if fits(i, j):
                pick.append(j)
                if go(i + 1):
                    return True
                pick.pop()
        return False

    together = go(0)
    if not together:
        pick.clear()
        for i, r in enumerate(rows):
            pick.append(next((j for j in r.free if fits(i, j)), (r.free or [0])[0]))
    for i, r in enumerate(rows):
        _place_issues(r, pick[i], res)
        near = {
            rows[q].nc.shaft_id
            for q in range(len(rows))
            if q != i
            and any(clash(a, b, gap) for a in spots[q][pick[q]] for b in spots[i][pick[i]])
        }
        if near:
            res.issue(
                "panel_row_clash",
                f"ниша {r.nc.shaft_id}: щиты не помещаются рядом со щитами ниши "
                f"{', '.join(sorted(near))} — место проверить",
            )
    return pick


def _place_issues(r: _Row, place: int, res: Result) -> None:
    k = len(r.groups)
    offs, at_marks = r.places[place]
    if not r.free:
        what = "под щит" if k == 1 else f"под весь ряд из {k} щитов"
        res.issue(
            "panel_row_wall",
            f"ниша {r.nc.shaft_id}, ширина щита {r.drawn} мм: ровной стены без дверей {what} нет — "
            "место проверить",
        )
    if (k > 1 or r.in_room) and not at_marks:
        res.issue(
            "panel_not_at_marks",
            f"ниша {r.nc.shaft_id}: щиты стоят не напротив подписей стояков ЭО (подписей "
            f"{len(r.shafts)}, щитов {k}) — места щитов и их стояков условные",
        )
    if k == 1 and offs[0] and not r.in_room:
        res.issue(
            "panel_shifted",
            f"ниша {r.nc.shaft_id}: щит сдвинут вдоль стены на {abs(offs[0]):.0f} мм от шахты — "
            "напротив неё дверь, выступ стены или другой щит",
        )


def _stand(s: Site, ents: dict[int, Entry], row: _Row, place: int, source: str) -> list[FloorPanel]:
    """Щиты ряда на выбранном месте: узлы сетки, чьи квартиры у какого щита, стояки."""
    nc, groups, k = row.nc, row.groups, len(row.groups)
    t = geo.perp(nc.normal)
    offs, at_marks = row.places[place]
    nc.row_center = geo.add(nc.face, t, (offs[0] + offs[-1]) / 2)
    nc.row_half_mm = (offs[-1] - offs[0]) / 2 + row.drawn / 2
    nodes: list[int] = []
    for o in offs:
        q = s.rg.node(*geo.add(geo.add(nc.face, t, o), nc.normal, 100.0), r_mm=600.0, only_mop=True)
        nodes.append(q if q is not None else nc.node)
    size = dict(zip(map(tuple, groups), row.widths, strict=True))
    if k == 1:
        order = groups
        risers = [next(sh for sh in row.shafts if sh.id == nc.shaft_id).centroid]
    else:
        # группа, которой ближе левый край ряда, — у левого щита: линии соседних щитов не
        # перекрещены
        targets = {ents[a].n_mop for a in nc.apts}
        left = s.tree(s.rg_eo, [nodes[0]], targets, s.mop_only())
        right = s.tree(s.rg_eo, [nodes[-1]], targets, s.mop_only())

        def lean(g: list[int]) -> tuple[bool, float, list[int]]:
            d = [left[ents[a].n_mop] - right[ents[a].n_mop] for a in g]
            d = [v for v in d if math.isfinite(v)]
            return (not g, sum(d) / len(d) if d else 0.0, g)

        order = sorted(groups, key=lean)
        risers = _riser_points(row.shafts, nc, t, offs, at_marks=at_marks)
    if row.in_room:
        risers = _room_risers(row.shafts, nc, t, offs)
        if k == 1:  # подпись щита — главная в нише: стояк СС рядом с ней отодвинет стояк ЭО
            nc.shaft_id = min(row.shafts, key=lambda q: geo.dist(q.label_pt, risers[0])).id
    out: list[FloorPanel] = []
    for o, node, riser, g in zip(offs, nodes, risers, order, strict=True):
        w = size[tuple(g)]
        face = geo.add(nc.face, t, o)
        out.append(
            FloorPanel("", face, node, riser, sorted(g), w, source if w is not None else None)
        )
    return out


def _table_width(table: dict[str, float], n_apts: int) -> int | None:
    w = table.get(str(n_apts))
    return round(w) if w is not None else None


def _along(nc: Niche, t: Pt, q: Pt) -> float:
    """Место точки вдоль стены от середины лицевой грани ниши, мм."""
    return round(geo.dot(geo.sub(q, nc.face), t))


def _span(shafts: list[Shaft], nc: Niche, t: Pt) -> tuple[float, float]:
    """Края ниши вдоль стены: контуры всех её шахт."""
    v = [
        _along(nc, t, (float(c[0]), float(c[1])))
        for sh in shafts
        if sh.contour is not None
        for c in sh.contour.exterior.coords
    ]
    return (min(v), max(v)) if v else (0.0, 0.0)


def _in_shaft(sh: Shaft, q: Pt) -> Pt:
    """Точка q; подпись стоит рядом с шахтой — ближайшая точка внутри неё."""
    if sh.contour is None or sh.contour.contains(Point(q)):
        return q
    inner = sh.contour.buffer(-RISER_EDGE_MM)
    if inner.is_empty:
        return sh.centroid
    near = nearest_points(inner, Point(q))[0]
    return (float(near.x), float(near.y))


def _riser_points(
    shafts: list[Shaft], nc: Niche, t: Pt, offs: Sequence[float], at_marks: bool
) -> list[Pt]:
    """Стояки щитов: метки ЭО, напротив которых стоят щиты, иначе — поровну вдоль самой крупной
    шахты ниши."""
    if at_marks:
        by = {_along(nc, t, sh.label_pt): _in_shaft(sh, sh.label_pt) for sh in shafts}
        return [by[o] for o in offs]
    main = next(sh for sh in shafts if sh.id == nc.shaft_id)
    lo, hi = _span([main], nc, t)
    mid = _along(nc, t, main.centroid)
    out: list[Pt] = []
    for i in range(len(offs)):
        q = geo.add(main.centroid, t, lo + (i + 0.5) * (hi - lo) / len(offs) - mid)
        inside = main.contour is not None and main.contour.contains(Point(q))
        out.append(q if inside else main.centroid)
    return out


def _room_risers(shafts: list[Shaft], nc: Niche, t: Pt, offs: Sequence[float]) -> list[Pt]:
    """Стояки щитов в помещении МОП — у подписей; подписей меньше, чем щитов, — лишним щитам
    стояк напротив них, в том же ряду."""
    own = riser_marks([_along(nc, t, sh.label_pt) for sh in shafts], offs)
    deep = sum(geo.dot(geo.sub(sh.label_pt, nc.face), nc.normal) for sh in shafts) / len(shafts)
    return [
        shafts[i].label_pt if i is not None else geo.add(geo.add(nc.face, t, o), nc.normal, deep)
        for i, o in zip(own, offs, strict=True)
    ]


def place_cabinets(s: Site, niches: list[Niche], res: Result) -> None:
    """Шкаф СС — один на нишу: у шахты СС того же узла ниш, не вплотную к щитам; нет — рядом со
    щитами на той же стене; нет и там места — на месте щитов с замечанием. Щиты и шкафы других
    ниш и двери не закрываются."""
    p, rg = s.p, s.rg
    cab_w, _cab_h, cab_d = p.size("ss_cabinet_size_mm")
    gap = p.num("ss_cabinet_gap_mm")
    far = p.num("ss_cabinet_max_from_panel_mm")
    clear = p.num("panel_floor_door_clear_mm")
    depth = p.num("panel_floor_d_mm")
    busy = [
        Spot(fp.face, nc.normal, drawn_width(p, fp.width_mm) / 2, depth)
        for nc in niches
        for fp in nc.panels
    ]
    by_id = {sh.id: sh for sh in s.m.shafts}
    ss = [
        sh
        for sh in s.m.shafts
        if "СС" in sh.systems and sh.place == "mop" and sh.has_contour and sh.mop_exit
    ]

    def best_shaft(nc: Niche) -> tuple[tuple[bool, float], Spot, str] | None:
        need = nc.row_half_mm + gap + cab_w / 2
        best: tuple[tuple[bool, float], Spot, str] | None = None
        for sh in ss:
            hit = shaft_face(s, sh)
            if hit is None:
                continue
            face, n, comp = hit
            spot = Spot(face, n, cab_w / 2, cab_d)
            dd = geo.dist(face, nc.row_center)
            if dd < need or dd > far or any(clash(spot, q, gap) for q in busy):
                continue
            key = (
                not clear_wall(s, spot, comp, clear),
                dd if sh.id in nc.shaft_ids else dd + far,
            )
            if best is None or key < best[0]:
                best = (key, spot, sh.id)
        return best

    left = list(niches)
    while left:
        # шахта СС — той нише, к которой ближе; места остальных считаются заново
        found = [(best_shaft(nc), i) for i, nc in enumerate(left)]
        near = [(b[0], i) for b, i in found if b is not None]
        i = min(near)[1] if near else 0
        best, nc = found[i][0], left.pop(i)
        shaft_id: str | None
        if best is not None:
            (rough, _dd), spot, shaft_id = best
            if rough:
                res.issue(
                    "ss_cabinet_wall",
                    f"шкаф СС {nc.name} у шахты {shaft_id}: под ним дверь или неровная стена — "
                    "место проверить",
                )
        else:
            shaft_id = next((q for q in nc.shaft_ids if "СС" in by_id[q].systems), None)
            beside = _beside(s, nc, nc.row_half_mm + gap + cab_w / 2, busy)
            # у ряда щитов слаботочные отсеки обращены друг к другу: место СС — посередине ряда
            spot = beside or Spot(nc.row_center, nc.normal, cab_w / 2, cab_d)
            if beside is None:
                place = "на место ЩЭ" if len(nc.panels) == 1 else "посередине ряда щитов"
                res.issue(
                    "ss_cabinet_beside_panel",
                    f"шкаф СС {nc.name}: шахты СС рядом нет и стена у ЩЭ занята — "
                    f"поставлен {place} (проверить)",
                )
        busy.append(spot)
        node = rg.node(*geo.add(spot.face, spot.normal, 100.0), r_mm=600.0, only_mop=True)
        nc.cabinet_face, nc.cabinet_normal, nc.cabinet_node = spot.face, spot.normal, node
        nc.cabinet_shaft = shaft_id
        if node is None:
            res.issue("ss_cabinet_no_corridor", f"шкаф СС {nc.name}: нет МОП рядом")


def _beside(s: Site, nc: Niche, need: float, busy: Sequence[Spot]) -> Spot | None:
    """Свободная ровная стена МОП рядом со щитами ниши (по обе стороны, сдвиг от need до need + 1 м,
    глубина грани в пределах 0,6 м от грани щитов); нет — None."""
    p = s.p
    t = geo.perp(nc.normal)
    back = (-nc.normal[0], -nc.normal[1])
    comp = geo.comp_at(s.m, geo.add(nc.row_center, nc.normal, 150.0))
    cab_w, _cab_h, cab_d = p.size("ss_cabinet_size_mm")
    gap = p.num("ss_cabinet_gap_mm")
    clear = p.num("panel_floor_door_clear_mm")
    k = 0.0
    while k <= 1000.0:
        for sgn in (1.0, -1.0):
            cand = geo.add(nc.row_center, t, sgn * (need + k))
            f2 = geo.face_along(s.m, comp, geo.add(cand, nc.normal, 900.0), back, 1600.0)
            if f2 is None or abs(geo.dot(geo.sub(f2, nc.row_center), nc.normal)) > 600.0:
                continue
            spot = Spot(f2, nc.normal, cab_w / 2, cab_d)
            if any(clash(spot, q, gap) for q in busy):
                continue
            if clear_wall(s, spot, comp, clear):
                return spot
        k += 100.0
    return None


# ---------- стояки ЭО
def eo_riser_points(nc: Niche, shared: bool, offset_mm: float) -> list[Pt]:
    """Квартирные стояки щитов ниши. Один щит стоит у центра шахты; там же и стояк СС (shared) —
    стояк ЭО отодвинут от центра."""
    if shared and len(nc.panels) == 1:
        return [geo.add(nc.panels[0].riser, geo.perp(nc.normal), -offset_mm)]
    return [fp.riser for fp in nc.panels]


# ---------- ЩМк
def _entry_wall(s: Site, e: Entry, along: float) -> Pt | None:
    """Точка лицевой грани стены входной двери со стороны квартиры в `along` мм от оси проёма."""
    p = s.p
    base = geo.add(e.mid, e.u, along)
    for depth in (700.0, 450.0, 300.0):
        start = geo.add(base, e.n_apt, depth)
        if geo.comp_at(s.m, start) != e.apt_comp:
            continue
        face = geo.face_along(s.m, e.apt_comp, start, (-e.n_apt[0], -e.n_apt[1]), depth + 200)
        if face is None:
            return None
        wall = geo.dot(geo.sub(face, e.mid), e.n_apt)
        if 0 <= wall <= p.num("entry_wall_depth_max_mm"):
            return face
        return None
    return None


def entry_wall_point(s: Site, e: Entry, along: float, half_w: float) -> Pt | None:
    """То же, и стена под прибором ровная (края на той же глубине)."""
    face = _entry_wall(s, e, along)
    if face is None:
        return None
    if not geo.flat_face(s.m, e.apt_comp, face, e.n_apt, half_w, s.p.num("wall_flat_tol_mm")):
        return None
    return face


def over_door(s: Site, e: Entry, half_w: float) -> Pt:
    """Место над входной дверью со стороны квартиры: над дверью стена есть всегда, даже если рядом
    она неровная (откос, шкаф, скос на чертеже)."""
    return entry_wall_point(s, e, 0.0, half_w) or _entry_wall(s, e, 0.0) or e.mid


def shell_panel(s: Site, e: Entry, res: Result) -> ShellPanel | None:
    p, rg, m = s.p, s.rg, s.m
    w = p.size("panel_shell_size_mm")[0]
    half_door = e.door.width / 2
    tries = (
        (
            -(half_door + p.num("panel_shell_hinge_gap_mm") + w / 2),
            "стена входной двери, со стороны петель",
        ),
        (
            half_door + p.num("panel_shell_handle_gap_mm") + w / 2,
            "стена входной двери, со стороны ручки",
        ),
    )
    for along, how in tries:
        face = entry_wall_point(s, e, along, w / 2)
        if face is not None:
            node = rg.node(*geo.add(face, e.n_apt, 40.0), r_mm=150.0, comp=e.apt_comp)
            if node is not None:
                return ShellPanel(face, e.n_apt, node, e.apt_comp, how)
    # ближайшая ровная стена квартиры у двери, не ближе panel_shell_door_clear_mm к проёму
    reach = p.num("panel_shell_max_from_door_mm")
    clear = p.num("panel_shell_door_clear_mm")
    opening = LineString([e.door.a, e.door.b])
    cands: list[tuple[float, Pt, Pt, int]] = []
    for comp in e.apt.comps:
        x0, y0, x1, y1 = m.comps[comp].bbox
        if (
            math.hypot(
                max(x0 - e.mid[0], 0.0, e.mid[0] - x1), max(y0 - e.mid[1], 0.0, e.mid[1] - y1)
            )
            > reach
        ):
            continue
        for ang in range(0, 360, 10):
            for r in range(300, int(reach) + 1, 150):
                q = geo.add(e.mid, (math.cos(math.radians(ang)), math.sin(math.radians(ang))), r)
                if geo.comp_at(m, q) != comp:
                    continue
                hit = geo.wall_near(m, comp, q, 400.0)
                if hit is None:
                    continue
                face, nrm = hit
                dd = geo.dist(face, e.mid)
                if dd > reach or opening.distance(Point(face)) < clear:
                    continue
                if geo.flat_face(m, comp, face, nrm, w / 2, p.num("wall_flat_tol_mm")):
                    cands.append((round(dd, 1), face, nrm, comp))
    for _d, face, nrm, comp in sorted(cands, key=lambda t: (t[0], t[1])):
        node = rg.node(*geo.add(face, nrm, 40.0), r_mm=150.0, comp=comp)
        if node is not None:
            return ShellPanel(face, nrm, node, comp, "ближайшая стена у входной двери")
    res.issue(
        "shell_panel_not_placed",
        f"{e.apt.number}: место ЩМк у входной двери не найдено",
        e.apt.number,
    )
    return None
