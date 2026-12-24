"""ЭОМ «без отделки»: ЩЭ, ЩМк, питающие линии, временное освещение, КУП и уравнивание потенциалов,
освещение МОП, указатели «Выход», стояк ЭО."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from itertools import pairwise

from cad_eom import geo
from cad_eom.model import Carrier, Count, Elem, FloorPanel, Line, Niche, Poly, Pt, Pt3, Result
from cad_eom.panels import Entry, ShellPanel, drawn_width, eo_riser_points, shell_panel
from cad_eom.site import RoomWords, Site, has_word, living_rooms
from cad_mep.route import RouteGrid, node_path, tree_chains

SYS_PANELS = "ЭОМ: щиты"
SYS_DEVICES = "ЭОМ: начинка этажных щитов"
SYS_FEED = "ЭОМ: питающие линии"
SYS_LT = "ЭОМ: временное освещение"
SYS_PE = "ЭОМ: уравнивание потенциалов"
SYS_MOP = "ЭОМ: освещение МОП"
SYS_RISER = "ЭОМ: стояк"

NAME_SHMK = "Щит механизации квартирный ЩМк (навесной)"
NAME_SWITCH = "Выключатель временного освещения накладной"
NAME_LIGHT = "Светильник временный накладной LED 15 Вт IP65 (ДПО-1004-К или аналог)"
NAME_JBOX = "Коробка распаечная"
NAME_KUP = "Коробка уравнивания потенциалов (КУП)"
NAME_MOP_LIGHT = "Светильник МОП светодиодный"
NAME_EXIT = "Указатель «Выход» с автономным питанием"
NAME_RISER = "Стояк ЭО в шахте (трасса на высоту этажа)"
NAME_SHE = "Щит этажный учётно-распределительный"


def she_item(kind: str, n_apts: int, width: int | None) -> str:
    size = f"ширина {width} мм" if width is not None else "ширина не определена"
    return f"{NAME_SHE} {kind} на {n_apts} кв., {size}"


def wall_dev(
    subtype: str,
    layer: str,
    face: Pt,
    normal: Pt,
    z: float,
    size: Sequence[float],
    name: str,
    apt: str | None,
) -> Elem:
    w, h, d = (round(v) for v in size[:3])
    return Elem(
        "device",
        subtype,
        layer,
        (face[0], face[1], z),
        (normal[0], normal[1], 0.0),
        w,
        h,
        d,
        name,
        apt,
    )


def ceil_dev(
    subtype: str,
    layer: str,
    xy: Pt,
    z: float,
    size: Sequence[float],
    name: str,
    apt: str | None,
    typ: str = "device",
) -> Elem:
    w, h, d = (round(v) for v in size[:3])
    return Elem(typ, subtype, layer, (xy[0], xy[1], z), (0.0, 0.0, -1.0), w, h, d, name, apt)


def degrees(paths: Sequence[Sequence[int]]) -> dict[int, int]:
    adj: dict[int, set[int]] = {}
    for pth in paths:
        for a, b in pairwise(pth):
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    return {n: len(v) for n, v in adj.items()}


def junctions(
    rg: RouteGrid, paths: Sequence[Sequence[int]], root: int, terminals: Sequence[int], merge: float
) -> list[int]:
    """Распаечные коробки дерева: узлы ветвления (степень ≥ 3), прибор, через который линия идёт
    дальше, и корень, если линия расходится прямо от него; ближе merge — одна коробка."""
    deg = degrees(paths)
    cand = sorted(n for n, k in deg.items() if k >= 3)
    cand += sorted(n for n in set(terminals) if deg.get(n, 0) >= 2)
    if deg.get(root, 0) >= 2:
        cand.append(root)
    chosen: list[int] = []
    for n in cand:
        if n in chosen:
            continue
        if all(geo.dist(geo.node_xy(rg, n), geo.node_xy(rg, c)) > merge for c in chosen):
            chosen.append(n)
    return chosen


def chains_to_polys(
    rg: RouteGrid,
    paths: Sequence[list[int]],
    tol: float,
    z: float,
    layer: str,
    dn: int,
    item: str,
    apt: str | None,
    tree: str,
) -> tuple[list[Poly], float]:
    chains = tree_chains(rg, list(paths), tol)
    polys = [
        Poly(layer, [(x, y, z) for x, y in ch], "round", dn, None, None, item, apt, tree)
        for ch in chains
    ]
    return polys, sum(geo.plan_len(ch) for ch in chains)


def vertical(xy: Pt, z0: float, z1: float) -> list[Pt3]:
    return [(xy[0], xy[1], z0), (xy[0], xy[1], z1)]


class Eo:
    def __init__(self, s: Site, ents: dict[int, Entry], niches: list[Niche], res: Result) -> None:
        self.s, self.ents, self.niches, self.res = s, ents, niches, res
        p = s.p
        self.tol = p.num("chain_simplify_mm")
        self.k = p.num("cable_reserve")
        self.shmk: dict[int, ShellPanel] = {}
        self.mop_rooms: list[dict[str, object]] = []
        self.she_top = p.num("panel_floor_bottom_mm") + p.num("panel_floor_h_mm")
        sw, sh, _sd = p.size("panel_shell_size_mm")
        self.shmk_z = p.num("panel_shell_z_mm")
        self.shmk_top = self.shmk_z + sh / 2
        self.shmk_bottom = self.shmk_z - sh / 2
        self.no_rooms: list[str] = []  # квартиры, чьи комнаты по названиям определены не все
        self.p16 = p.text("conduit_p16")
        self.p16_od = round(p.num("conduit_p16_od_mm"))

    # ---------- ЩЭ
    def floor_panel_devices(self) -> None:
        p, res = self.s.p, self.res
        h = p.num("panel_floor_h_mm")
        z = p.num("panel_floor_bottom_mm") + h / 2
        kind = p.text("panel_floor_type")
        for nc in self.niches:
            for fp in nc.panels:
                res.elems.append(
                    wall_dev(
                        "panel_floor",
                        "E-EO-DEV",
                        fp.face,
                        nc.normal,
                        z,
                        (drawn_width(p, fp.width_mm), h, p.num("panel_floor_d_mm")),
                        f"{fp.name} на {len(fp.apts)} кв.",
                        None,
                    )
                )
                res.counts.append(
                    Count(SYS_PANELS, she_item(kind, len(fp.apts), fp.width_mm), None)
                )
                for a in fp.apts:
                    for item in (*p.texts("panel_floor_apt_devices"), self._breaker(a)):
                        res.counts.append(Count(SYS_DEVICES, item, self.ents[a].apt.number))
        if self.no_rooms:
            res.issue(
                "apt_rooms_unknown",
                "число комнат по экспликации не определено: "
                + "; ".join(self.no_rooms)
                + " — автомат квартирной линии проверить",
            )

    def _breaker(self, a: int) -> str:
        """Автомат квартирной линии — по числу комнат квартиры."""
        p, ap = self.s.p, self.ents[a].apt
        names = {r.room_id: r.name for c in ap.comps for r in self.s.rooms_of(c)}
        words = RoomWords(
            p.texts("apt_living_words"),
            p.texts("apt_service_words"),
            p.texts("apt_kitchen_words"),
            p.texts("apt_open_kitchen_words"),
        )
        rooms, unknown = living_rooms(names.values(), words)
        if unknown:
            self.no_rooms.append(f"{ap.number} ({', '.join(sorted(set(unknown)))})")
        big = rooms >= p.count("apt_big_rooms")
        return p.text_map("panel_floor_breakers")["big" if big else "small"]

    # ---------- квартиры
    def apartments(self) -> None:
        s = self.s
        corridor = self._corridor_paths()
        for ai in sorted(self.ents):
            e = self.ents[ai]
            sp = shell_panel(s, e, self.res)
            if sp is None:
                continue
            self.shmk[ai] = sp
            self._apartment(e, sp, corridor.get(ai))

    def _corridor_paths(self) -> dict[int, tuple[FloorPanel, list[int]]]:
        """Путь питающей линии по МОП от ЩЭ до двери каждой квартиры (квартиры закрыты)."""
        s = self.s
        out: dict[int, tuple[FloorPanel, list[int]]] = {}
        for fp in (q for nc in self.niches for q in nc.panels):
            targets = {self.ents[a].n_mop for a in fp.apts}
            if not targets:
                continue
            tree = s.tree(s.rg_eo, [fp.node], targets, s.mop_only())
            for a in fp.apts:
                path = node_path(tree, self.ents[a].n_mop)
                if path:
                    out[a] = (fp, path)
        return out

    def _apartment(
        self, e: Entry, sp: ShellPanel, corridor: tuple[FloorPanel, list[int]] | None
    ) -> None:
        s, p, res, rg = self.s, self.s.p, self.res, self.s.rg_eo
        num = e.apt.number
        z = s.z
        res.elems.append(
            wall_dev(
                "panel_shell",
                "E-EO-DEV",
                sp.face,
                sp.normal,
                self.shmk_z,
                p.size("panel_shell_size_mm"),
                "ЩМк",
                num,
            )
        )
        res.counts.append(Count(SYS_PANELS, NAME_SHMK, num))
        info = res.apts.setdefault(e.apt.idx, {"number": num})
        info["panel_shell"] = {"how": sp.how}
        # выключатель временного освещения — под ЩМк
        sw_size = p.size("switch_size_mm")
        sw_z = p.num("switch_z_mm")
        res.elems.append(
            wall_dev(
                "switch_temp",
                "E-EO-DEV",
                sp.face,
                sp.normal,
                sw_z,
                sw_size,
                "Выключатель врем. освещения",
                num,
            )
        )
        res.counts.append(Count(SYS_LT, NAME_SWITCH, num))
        lights = self._light_nodes(e)
        kups = self._kup_places(e)
        root = sp.node
        targets = {n for n, _ in lights} | {n for _f, _n, n, _r in kups} | {e.n_in}
        tree = s.tree(rg, [root], targets, s.own_apt(e.apt.idx))
        # временное освещение — дерево от ЩМк по плите
        gt = geo.GridTree(root)
        for n, room in sorted(lights, key=lambda t: (tree[t[0]], t[0])):
            path = node_path(tree, n)
            if not path or not gt.add(path):
                res.issue(
                    "lt_light_unreached",
                    f"{num}: светильник в «{room}» не подключён — нет пути",
                    num,
                )
                continue
            res.elems.append(
                ceil_dev(
                    "light_temp",
                    "E-EO-DEV",
                    geo.node_xy(rg, n),
                    z.slab_bottom,
                    p.size("light_temp_size_mm"),
                    f"Светильник временный ({room})",
                    num,
                )
            )
            res.counts.append(Count(SYS_LT, NAME_LIGHT, num))
        lt_paths = gt.tails
        lit = sum(1 for n, _ in lights if n in gt.parent)
        lt_item = f"{p.text('lt_cable')} в {self.p16}"
        root_xy = geo.node_xy(rg, root)
        polys, line = chains_to_polys(
            rg, lt_paths, self.tol, z.z_cond_apt, "E-EO-LT", self.p16_od, lt_item, num, f"lt:{num}"
        )
        rise = z.z_cond_apt - self.shmk_top
        drop = self.shmk_bottom - (sw_z + sw_size[1] / 2)
        if lit:
            res.polys.append(
                Poly(
                    "E-EO-LT",
                    vertical(root_xy, self.shmk_top, z.z_cond_apt),
                    "round",
                    self.p16_od,
                    None,
                    None,
                    lt_item,
                    num,
                    f"lt:{num}",
                )
            )
            res.polys.extend(polys)
        res.polys.append(
            Poly(
                "E-EO-LT",
                vertical(root_xy, self.shmk_bottom, sw_z + sw_size[1] / 2),
                "round",
                self.p16_od,
                None,
                None,
                lt_item,
                num,
            )
        )
        res.lines.append(Line(SYS_LT, p.text("lt_cable"), num, rise if lit else 0.0, line, drop))
        boxes = junctions(rg, lt_paths, root, [n for n, _ in lights], p.num("jbox_merge_mm"))
        for b in boxes:
            res.elems.append(
                ceil_dev(
                    "junction_box",
                    "E-EO-DEV",
                    geo.node_xy(rg, b),
                    z.slab_bottom,
                    p.size("jbox_size_mm"),
                    NAME_JBOX,
                    num,
                    "box",
                )
            )
            res.counts.append(Count(SYS_LT, NAME_JBOX, num))
        res.trees[f"lt:{num}"] = ("E-EO-LT", root_xy, [geo.node_xy(rg, n) for n, _ in lights])
        info.update(
            lights=lit,
            junction_boxes=len(boxes),
            lt_route_m=round((rise + line + drop) / 1000, 2),
        )
        # КУП и проводник уравнивания потенциалов ЩМк -> КУП (каждому свой)
        kz = p.num("kup_z_mm")
        ksize = p.size("kup_size_mm")
        pe_item = f"{p.text('pe_cable')} в {self.p16}"
        pe_total = 0.0
        for face, nrm, n, room in kups:
            res.elems.append(
                wall_dev("bonding_box", "E-EO-DEV", face, nrm, kz, ksize, f"КУП ({room})", num)
            )
            res.counts.append(Count(SYS_PE, NAME_KUP, num))
            path = node_path(tree, n)
            if not path:
                res.issue("pe_unreached", f"{num}: КУП в «{room}» — нет пути от ЩМк", num)
                continue
            pts2 = geo.path_pts(rg, path, self.tol)
            pts: list[Pt3] = [(root_xy[0], root_xy[1], self.shmk_top)]
            pts += [(x, y, z.z_cond_apt) for x, y in pts2]
            pts.append((pts2[-1][0], pts2[-1][1], kz + ksize[1] / 2))
            res.polys.append(Poly("E-EO-PE", pts, "round", self.p16_od, None, None, pe_item, num))
            ln = Line(
                SYS_PE,
                p.text("pe_cable"),
                num,
                z.z_cond_apt - self.shmk_top,
                geo.plan_len(pts2),
                z.z_cond_apt - kz - ksize[1] / 2,
                termination=False,
            )
            res.lines.append(ln)
            pe_total += ln.route_mm
        info.update(kup=len(kups), pe_route_m=round(pe_total / 1000, 2))
        # питающая линия ЩЭ -> ЩМк: по МОП за потолком, над дверью в квартиру, по плите, опуск к щиту
        if corridor is None:
            res.issue("feeder_not_built", f"{num}: питающая линия — нет пути от ЩЭ до двери", num)
            return
        fp, cpath = corridor
        apath = node_path(tree, e.n_in)
        if not apath:
            res.issue("feeder_not_built", f"{num}: питающая линия — нет пути от двери до ЩМк", num)
            return
        c2 = geo.path_pts(rg, cpath, self.tol)
        a2 = geo.path_pts(rg, apath[::-1], self.tol)
        start = c2[0]
        pts = [(start[0], start[1], self.she_top), *((x, y, z.z_eo) for x, y in c2)]
        pts += [(a2[0][0], a2[0][1], z.z_eo), *((x, y, z.z_feed_apt) for x, y in a2)]
        pts.append((a2[-1][0], a2[-1][1], self.shmk_top))
        item = f"{p.text('feeder_cable')} в трубе ПВХ Ø{p.num('feeder_pipe_od_mm'):.0f}"
        res.polys.append(
            Poly(
                "E-EO-FEED", pts, "round", round(p.num("feeder_pipe_od_mm")), None, None, item, num
            )
        )
        line = geo.plan_len(c2) + geo.dist(c2[-1], a2[0]) + geo.plan_len(a2)
        rise = z.z_eo - self.she_top
        drop = abs(z.z_feed_apt - z.z_eo) + (z.z_feed_apt - self.shmk_top)
        res.lines.append(Line(SYS_FEED, p.text("feeder_cable"), num, rise, line, drop))
        info.update(floor_panel=fp.name, feeder_route_m=round((rise + line + drop) / 1000, 2))

    def _light_nodes(self, e: Entry) -> list[tuple[int, str]]:
        """Временные светильники: по одному на комнату, кроме мокрых, кладовых < 2 м² и лоджий;
        прихожая (помещение входа) — всегда."""
        s, p, rg, res = self.s, self.s.p, self.s.rg_eo, self.res
        out: list[tuple[int, str]] = []
        used: set[int] = set()
        skipped: list[str] = []
        for cid in e.apt.comps:
            c = s.m.comps[cid]
            refs = s.rooms_of(cid)
            spots: list[tuple[Pt, str]] = []
            if not refs:
                if c.area_m2 >= p.num("lt_unnamed_min_m2") or cid == e.apt_comp:
                    spots.append((c.centroid, f"помещение без марки {c.area_m2:.1f} м²"))
                else:
                    skipped.append(f"#{cid} {c.area_m2:.1f} м²")
            for r in refs:
                nm = r.name or r.room_id
                if has_word(nm, p.texts("wet_room_words")) or has_word(
                    nm, p.texts("outdoor_room_words")
                ):
                    continue
                area = s.lab.expl[r.room_id].area_m2 if r.room_id in s.lab.expl else c.area_m2
                if has_word(nm, p.texts("storage_room_words")) and area < p.num(
                    "lt_storage_min_m2"
                ):
                    continue
                spots.append((r.xy if len(refs) > 1 else c.centroid, nm))
            if cid == e.apt_comp and not spots:
                spots.append((c.centroid, s.comp_name(cid) or "прихожая"))
            for xy, nm in spots:
                n = rg.node(*xy, r_mm=1500.0, comp=cid) or rg.node(*xy, r_mm=4000.0, comp=cid)
                if n is None or n in used:
                    continue
                used.add(n)
                out.append((n, nm))
        if skipped:
            res.issue(
                "lt_unnamed_skipped",
                f"{e.apt.number}: малые помещения без марки без светильника: {', '.join(skipped)}",
                e.apt.number,
            )
        return out

    def _kup_places(self, e: Entry) -> list[tuple[Pt, Pt, int, str]]:
        """КУП: по одному на мокрую комнату, у стены шахты ВК этой квартиры, если она рядом."""
        s, p, rg, m = self.s, self.s.p, self.s.rg_eo, self.s.m
        vk = [
            sh
            for sh in m.shafts
            if "ВК" in sh.systems and sh.place == "apartment" and sh.apt == e.apt.idx
        ]
        snap = p.num("kup_riser_snap_mm")
        out: list[tuple[Pt, Pt, int, str]] = []
        for cid in e.apt.comps:
            c = m.comps[cid]
            for r in s.rooms_of(cid):
                nm = r.name or r.room_id
                if not has_word(nm, p.texts("wet_room_words")):
                    continue
                anchor = r.xy
                near = [sh for sh in vk if _bbox_dist(c.bbox, sh.centroid) <= snap]
                if near:
                    anchor = min(near, key=lambda q: _bbox_dist(c.bbox, q.centroid)).centroid
                hit = _wall_spot(s, cid, anchor)
                if hit is None:
                    self.res.issue(
                        "kup_not_placed",
                        f"{e.apt.number}: КУП в «{nm}» — стена не найдена",
                        e.apt.number,
                    )
                    continue
                face, nrm = hit
                n = rg.node(*geo.add(face, nrm, 40.0), r_mm=200.0, comp=cid)
                if n is None:
                    continue
                out.append((face, nrm, n, nm + (" у стояка ВК" if near else "")))
        return out

    # ---------- МОП
    def mop(self) -> None:
        s, p, res = self.s, self.s.p, self.res
        lights: list[tuple[int, int]] = []  # (узел, помещение)
        for cid in sorted(c.id for c in s.m.comps.values() if c.kind == "mop"):
            cls = s.mop_classes(cid)
            nodes = self._mop_light_nodes(cid) if "corridor" in cls else []
            lights += [(n, cid) for n in nodes]
            self.mop_rooms.append(
                {
                    "comp": cid,
                    "name": s.comp_name(cid),
                    "classes": sorted(cls),
                    "area_m2": round(s.m.comps[cid].area_m2, 2),
                    "lights": len(nodes),
                }
            )
        self._exit_signs()
        if not lights:
            res.issue(
                "mop_no_lights", "в МОП не найдено коридоров и холлов по названиям экспликации"
            )
            return
        by_node = {nc.node: nc for nc in self.niches}
        targets = {n for n, _ in lights}
        rg = s.rg_eo
        forest = s.tree(rg, list(by_node), targets, s.mop_only())
        groups: dict[str, list[tuple[float, int, list[int]]]] = {}
        size = p.size("mop_light_size_mm")
        for n, cid in lights:
            res.elems.append(
                ceil_dev(
                    "light_mop",
                    "E-EO-DEV",
                    geo.node_xy(rg, n),
                    s.z.ceiling,
                    size,
                    f"Светильник МОП ({s.comp_name(cid)})",
                    None,
                )
            )
            res.counts.append(Count(SYS_MOP, NAME_MOP_LIGHT, None))
            path = node_path(forest, n)
            if not path:
                res.issue(
                    "mop_light_unreached",
                    f"светильник МОП в «{s.comp_name(cid)}» не подключён к ЩЭ",
                )
                continue
            groups.setdefault(by_node[path[0]].name, []).append((forest[n], n, path))
        item = f"{p.text('lt_cable')} в {self.p16}"
        for nc in self.niches:
            group = sorted(groups.get(nc.name, []))
            if not group:
                continue
            gt = geo.GridTree(nc.node)
            for _c, _n, path in group:
                gt.add(path)
            paths = gt.tails
            tree = f"mop:{nc.name}"
            polys, line = chains_to_polys(
                rg, paths, self.tol, s.z.z_eo, "E-EO-MOP", self.p16_od, item, None, tree
            )
            root = geo.node_xy(rg, nc.node)
            res.polys.append(
                Poly(
                    "E-EO-MOP",
                    vertical(root, self.she_top, s.z.z_eo),
                    "round",
                    self.p16_od,
                    None,
                    None,
                    item,
                    None,
                    tree,
                )
            )
            res.polys.extend(polys)
            ends = [n for _c, n, _p in group]
            for n in ends:
                res.polys.append(
                    Poly(
                        "E-EO-MOP",
                        vertical(geo.node_xy(rg, n), s.z.z_eo, s.z.ceiling),
                        "round",
                        self.p16_od,
                        None,
                        None,
                        item,
                        None,
                    )
                )
            drop = (s.z.z_eo - s.z.ceiling) * len(ends)
            res.lines.append(
                Line(SYS_MOP, p.text("lt_cable"), None, s.z.z_eo - self.she_top, line, drop)
            )
            for b in junctions(rg, paths, nc.node, ends, p.num("jbox_merge_mm")):
                res.elems.append(
                    ceil_dev(
                        "junction_box",
                        "E-EO-DEV",
                        geo.node_xy(rg, b),
                        s.z.z_eo,
                        p.size("jbox_size_mm"),
                        NAME_JBOX,
                        None,
                        "box",
                    )
                )
                res.counts.append(Count(SYS_MOP, NAME_JBOX, None))
            res.trees[tree] = ("E-EO-MOP", root, [geo.node_xy(rg, n) for n in ends])

    def _mop_light_nodes(self, cid: int) -> list[int]:
        """Светильники по оси коридора/холла с шагом не более mop_light_step_mm.

        Ось — самый длинный путь по помещению (веса cad_mep тянут к оси) и ветви к далёким от неё
        точкам; на каждой ветви — равный шаг.
        """
        s, p = self.s, self.s.p
        rg = s.rg
        nodes = [int(i) for i in (s.node_comp == cid).nonzero()[0]]
        if not nodes:
            return []
        allowed = set(nodes)
        c = s.m.comps[cid]
        c0 = rg.node(*c.centroid, r_mm=3000.0, comp=cid) or nodes[0]
        d0, _ = _dijkstra(rg, allowed, [c0])
        a = max(d0, key=lambda k: (d0[k], -k))
        da, pa = _dijkstra(rg, allowed, [a])
        b = max(da, key=lambda k: (da[k], -k))
        branches = [_unwind(pa, b)]
        covered = set(branches[0])
        cover = p.num("mop_spine_cover_mm")
        for _ in range(8):
            ds, ps = _dijkstra(rg, allowed, sorted(covered))
            far = max(ds, key=lambda k: (ds[k], -k))
            if ds[far] <= cover:
                break
            br = _unwind(ps, far)
            branches.append(br)
            covered |= set(br)
        step = p.num("mop_light_step_mm")
        out: list[int] = []
        for i, br in enumerate(branches):
            pts = [geo.node_xy(rg, n) for n in br]
            length = geo.plan_len(pts)
            if i == 0:
                k = max(1, math.ceil(length / step))
                marks = [(j + 0.5) * length / k for j in range(k)]
            else:
                if length <= step / 2:
                    continue
                k = max(1, math.ceil((length - step / 2) / step))
                marks = [length - (j + 0.5) * (length - step / 2) / k for j in range(k)]
            for sm in marks:
                q = _at(pts, sm)
                n = rg.node(*q, r_mm=300.0, comp=cid)
                if n is not None and n not in out:
                    out.append(n)
        return out

    def _exit_signs(self) -> None:
        s, p, res = self.s, self.s.p, self.res
        size = p.size("exit_sign_size_mm")
        zz = p.num("exit_sign_z_mm")
        for lk in s.m.door_links:
            if lk.a is None or lk.b is None or lk.a == lk.b:
                continue
            ca, cb = s.m.comps.get(lk.a), s.m.comps.get(lk.b)
            if ca is None or cb is None or ca.kind != "mop" or cb.kind != "mop":
                continue
            ra, rb = _exit_rank(s.mop_classes(lk.a)), _exit_rank(s.mop_classes(lk.b))
            if ra is None or rb is None or ra == rb or max(ra, rb) < 1:
                continue
            inner = lk.a if ra < rb else lk.b  # указатель — со стороны, откуда выходят
            d = lk.door
            nrm = d.normal()
            if geo.comp_at(s.m, geo.add(d.mid, nrm, 600.0)) != inner:
                nrm = (-nrm[0], -nrm[1])
            face = geo.face_along(s.m, inner, geo.add(d.mid, nrm, 600.0), (-nrm[0], -nrm[1]), 900.0)
            if face is None:
                continue
            other = lk.b if inner == lk.a else lk.a
            res.elems.append(
                wall_dev(
                    "exit_sign",
                    "E-EO-DEV",
                    face,
                    nrm,
                    zz,
                    size,
                    f"«Выход» к «{s.comp_name(other)}»",
                    None,
                )
            )
            res.counts.append(Count(SYS_MOP, NAME_EXIT, None))

    # ---------- стояк ЭО
    def risers(self, ss_shafts: dict[str, str | None]) -> None:
        """Квартирный стояк — у каждого щита свой."""
        s, p, res = self.s, self.s.p, self.res
        off = p.num("riser_pair_offset_mm")
        for nc in self.niches:
            for xy in eo_riser_points(nc, ss_shafts.get(nc.name) == nc.shaft_id, off):
                res.polys.append(
                    Poly(
                        "E-EO-RISER",
                        vertical(xy, 0.0, s.z.floor_height),
                        "round",
                        None,
                        None,
                        None,
                        NAME_RISER,
                        None,
                    )
                )
                res.carriers.append(Carrier(SYS_RISER, NAME_RISER, None, s.z.floor_height))


def _exit_rank(cls: set[str]) -> int | None:
    """Путь эвакуации: коридор/холл (0) -> тамбур (1) -> лестница (2); указатель «Выход» — над
    дверью к помещению с большим рангом, на стороне меньшего."""
    if "stair" in cls:
        return 2
    if "airlock" in cls:
        return 1
    if "corridor" in cls:
        return 0
    return None


def _bbox_dist(b: tuple[float, float, float, float], q: Pt) -> float:
    dx = max(b[0] - q[0], 0.0, q[0] - b[2])
    dy = max(b[1] - q[1], 0.0, q[1] - b[3])
    return math.hypot(dx, dy)


def _wall_spot(s: Site, comp: int, anchor: Pt) -> tuple[Pt, Pt] | None:
    """Точка лицевой грани стены помещения, ближайшая к anchor (шаг 100 мм по помещению)."""
    m = s.m
    c = m.comps[comp]
    x0, y0, x1, y1 = c.bbox
    best: tuple[float, Pt, Pt] | None = None
    y = y0 + 50.0
    while y < y1:
        x = x0 + 50.0
        while x < x1:
            q = (x, y)
            if geo.comp_at(m, q) == comp:
                hit = geo.wall_near(m, comp, q, 160.0)
                if hit is not None:
                    dd = geo.dist(hit[0], anchor)
                    if best is None or dd < best[0] - 1e-6:
                        best = (dd, hit[0], hit[1])
            x += 100.0
        y += 100.0
    return (best[1], best[2]) if best is not None else None


def _dijkstra(
    rg: RouteGrid, allowed: set[int], sources: Sequence[int]
) -> tuple[dict[int, float], dict[int, int]]:
    """Кратчайшие пути по узлам помещения (4 соседа, веса клеток cad_mep)."""
    dist: dict[int, float] = dict.fromkeys(sources, 0.0)
    pred: dict[int, int] = {}
    heap = [(0.0, n) for n in sources]
    heapq.heapify(heap)
    half = rg.step * 0.5
    w = rg.weight
    while heap:
        d, n = heapq.heappop(heap)
        if d > dist.get(n, math.inf):
            continue
        for k in range(4):
            nb = rg.nbr[k][n]
            if nb < 0 or nb not in allowed:
                continue
            nd = d + half * (w[n] + w[nb])
            if nd < dist.get(nb, math.inf):
                dist[nb] = nd
                pred[nb] = n
                heapq.heappush(heap, (nd, nb))
    return dist, pred


def _unwind(pred: dict[int, int], end: int) -> list[int]:
    out = [end]
    while out[-1] in pred:
        out.append(pred[out[-1]])
    return out[::-1]


def _at(pts: Sequence[Pt], s: float) -> Pt:
    acc = 0.0
    for a, b in pairwise(pts):
        seg = geo.dist(a, b)
        if acc + seg >= s and seg > 0:
            t = (s - acc) / seg
            return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        acc += seg
    return pts[-1]
