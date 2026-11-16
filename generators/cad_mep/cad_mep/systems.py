"""Планировщик трасс: общие узлы и помощники, водоснабжение, канализация, стояки и их 3D.

Отопление — heating.py, пожаротушение — fire.py (шаги 4–5 ТЗ прототипа).
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry

from cad_mep import (
    aircond,
    aptsewer,
    aptvent,
    aptwater,
    facade,
    fire,
    fixtures,
    heating,
    heatsrc,
    layering,
    levels,
    riserplan,
    riserplan_air,
    shaftlayout,
    smoke,
)
from cad_mep.design import Design
from cad_mep.dxfin import Door
from cad_mep.errors import MepError
from cad_mep.issues import Issue
from cad_mep.labels import Labels
from cad_mep.layers import SYSTEM_OF_LAYER
from cad_mep.params import Params
from cad_mep.result import Line3D, NodeMark, Pt, Pt3, Result
from cad_mep.risers import RiserEntry
from cad_mep.rooms import Apartment, Model, Shaft
from cad_mep.route import RouteGrid, Tree, node_path, spt, tree_chains
from cad_mep.treeoff import offset_tree

WAPT_PLACES = ("ceiling", "screed", "wall")
METER_PLACES = ("corridor_ceiling", "apartment_wall")
METER_LABEL = {"M-VK-V1": "В1", "M-VK-T3": "Т3"}


class Planner:
    def __init__(
        self,
        m: Model,
        labels: Labels,
        doors: list[Door],
        rg: RouteGrid,
        params: Params,
        floor_mm: float,
        height_mm: float,
        prof: facade.Profile,
        registry: list[RiserEntry] | None = None,
        slab_thickness_mm: float | None = None,
        clear_height_mm: float | None = None,
        ceiling_height_mm: float | None = None,
    ) -> None:
        self.m, self.L, self.doors, self.rg, self.p = m, labels, doors, rg, params
        self.prof = prof
        self.registry = registry  # None — реестра стояков нет: стояки по подписям шахт АР
        # проектные данные cad_design.v1 для подбора Ø (ставит pipeline); None — данных нет
        self.design: Design | None = None
        self.res = Result()
        self.floor_no: int | None = None  # номер этажа по заголовку плана (pipeline); нет — None
        self.riser_x: dict[str, dict[str, float]] = {}  # шахта -> место стояка -> порядок
        # место стояка по умолчанию называется слоем; в реестре — слой и номер записи
        self.slot_layer: dict[tuple[str, str], str] = {}
        self.slot_tag: dict[tuple[str, str], RiserEntry] = {}
        # клапан у стояка: (шахта, место) -> (вид отметки, ключ высоты в valve_z_mm; у НО — «NO»)
        self.slot_valve: dict[tuple[str, str], tuple[str, str]] = {}
        self._leadins: list[tuple[Line3D, str, str]] = []
        self.cabinet_shaft: dict[str, Shaft] = {}  # секция -> шахта ВК этажного шкафа
        self.expl = labels.expl
        self.zf = floor_mm
        self.h = height_mm
        self.z_heat = floor_mm + params.num("z_heat_mm")
        # отметки под потолком — от низа плиты, два яруса (levels.py); None — толщина по умолчанию
        self.levels = levels.compute(
            params, floor_mm, height_mm, slab_thickness_mm, clear_height_mm, ceiling_height_mm
        )
        # ось воздуховодов за потолком: низ плиты минус vent_axis_below_slab_mm (VZH, MO, VMOP, ДП)
        self.z_vent = self.levels.slab_bottom_mm - params.num("vent_axis_below_slab_mm")
        self.z_tier1 = self.levels.tier1_mm  # ярус 1: В1, Т3, Т4 (вода над пожаркой, 2026-11-16)
        self.z_tier2 = self.levels.tier2_mm  # ярус 2: АУП, ВПВ, ПК
        self.z_meter = floor_mm + params.num("z_meter_mm")
        self.meter_place = params.text("meter_place")
        if self.meter_place not in METER_PLACES:
            raise MepError(
                "params_invalid",
                f"параметр meter_place: ожидалось одно из {', '.join(METER_PLACES)}",
            )
        self.wapt_place = params.text("wapt_place")
        if self.wapt_place not in WAPT_PLACES:
            raise MepError(
                "params_invalid",
                f"параметр wapt_place: ожидалось одно из {', '.join(WAPT_PLACES)}",
            )
        # ось горизонталей воды в квартире: в стяжке или по стенам над полом
        if self.wapt_place == "ceiling":
            self.z_wapt = self.levels.slab_bottom_mm - params.num("wapt_z_below_slab_mm")
        else:
            self.z_wapt = floor_mm + params.num(
                "wapt_z_screed_mm" if self.wapt_place == "screed" else "wapt_z_above_floor_mm"
            )
        # отметка вертикали у ввода в квартиру: начало спуска к квартирной разводке
        self.z_entry = self.z_meter if self.meter_place == "apartment_wall" else self.z_tier1
        self.offsets = params.num_map("layer_offset_mm")
        self.simplify = params.num("chain_simplify_mm")
        self.heat_targets: set[int] = set()
        self.water_targets: set[int] = set()
        self.fire_targets: set[int] = set()
        self.vk_mop: list[Shaft] = []
        self.ov_mop: list[Shaft] = []
        self.coll: dict[int, tuple[int, Pt]] = {}
        self.coll_room: dict[int, str | None] = {}
        ys, xs = np.nonzero(rg.pas)  # порядок совпадает с нумерацией узлов rg.idx
        self.node_comp = rg.comp_of[ys, xs]
        self.node_d = rg.d[ys, xs]
        self.node_mop = rg.mop[ys, xs]
        self.apt_of_comp = {c.id: c.apt for c in m.comps.values() if c.apt is not None}
        self._foreign: dict[int, dict[int, float]] = {}
        self.entry: dict[int, tuple[int, Pt, int]] = {}
        self.pk_nodes: list[int] = []
        self.aup_summary: dict[str, object] = {}  # оросители и Ø ветки АУП (fire._sprinklers)

    # ---------- общие помощники
    def issue(self, code: str, message: str, apt: Apartment | None = None) -> None:
        self.res.issues.append(Issue(code, message, apt.number if apt else None))

    def shaft_node(self, sh: Shaft) -> int | None:
        if not sh.mop_exit:
            return None
        return self.rg.node(*sh.mop_exit, r_mm=self.p.num("shaft_node_radius_mm"), only_mop=True)

    def riser(
        self, sh: Shaft, layer: str, tag: RiserEntry | None = None, slot: str | None = None
    ) -> Pt:
        """Точка стояка слоя в шахте; смещение применяется в finalize_risers.

        slot — отдельное место стояка (по реестру на слое бывает несколько стояков); без него
        место стояка — слой.
        """
        key = slot or layer
        d = self.riser_x.setdefault(sh.id, {})
        if key not in d:
            d[key] = float(len(d))
            self.slot_layer[(sh.id, key)] = layer
            if tag is not None:
                self.slot_tag[(sh.id, key)] = tag
        return (sh.centroid[0], sh.centroid[1])

    def door_sides(self, door: Door) -> tuple[Pt, Pt]:
        """(точка со стороны МОП, точка со стороны квартиры) на water_entry_mm от центра проёма."""
        nx, ny = door.normal()
        mx, my = door.mid
        off = self.p.num("water_entry_mm")
        r = self.p.num("door_side_radius_mm")
        out = [(mx + s * nx * off, my + s * ny * off) for s in (1, -1)]
        dist: list[float] = []
        for pt in out:
            n = self.rg.node(*pt, r_mm=r, only_mop=True)
            dist.append(float(np.hypot(*(self.rg.xy[n] - np.array(pt)))) if n is not None else 1e9)
        return (out[0], out[1]) if dist[0] <= dist[1] else (out[1], out[0])

    def add_chains(
        self,
        layer: str,
        chains: list[list[Pt]],
        z: float,
        apt: int | None,
        root: Pt,
        drops: dict[tuple[int, int], float] | None = None,
        tips: bool = False,
        per: dict[int, float] | None = None,
    ) -> None:
        """Цепочки дерева слоя со смещением слоя; стыки на тройниках и концы — без разрывов.

        per — своё смещение отдельных цепочек (номер цепочки -> смещение), v16.2.
        """
        off = self.offsets.get(layer, 0.0)
        for ch, oc in zip(chains, offset_tree(chains, root, off, tips, per), strict=True):
            pts3: list[Pt3] = [(x, y, z) for x, y in oc]
            if drops:
                for end in (0, -1):
                    key = (round(ch[end][0]), round(ch[end][1]))
                    if key in drops:
                        x, y, _ = pts3[end]
                        z2 = drops[key]
                        pts3 = [(x, y, z2), *pts3] if end == 0 else [*pts3, (x, y, z2)]
            self.res.lines.append(Line3D(layer, pts3, apt, "route"))

    def meter_drops(self, apt_ids: list[int]) -> dict[tuple[int, int], float]:
        """Спуски концов коридорных цепочек у вводов: только при узле учёта в квартире."""
        if self.meter_place != "apartment_wall":
            return {}
        return {
            (round(self.entry[a][1][0]), round(self.entry[a][1][1])): self.z_meter for a in apt_ids
        }

    def place_meters(self, apt_ids: list[int], layers: tuple[str, ...]) -> None:
        """Узлы учёта: один на квартиру в квартире либо по одному на слой у ввода со стороны МОП."""
        for a in apt_ids:
            if self.meter_place == "apartment_wall":
                self.res.nodes.append(
                    NodeMark("M-NODE", "meter", self.entry[a][1], self.z_meter, a, "water")
                )
                continue
            door_mop = self.node_xy(self.entry[a][2])
            for lay in layers:
                self.res.nodes.append(
                    NodeMark(
                        "M-NODE",
                        "meter",
                        self._on_layer(lay, door_mop),
                        self.z_tier1,
                        a,
                        "water",
                        label=METER_LABEL.get(lay),
                    )
                )

    def _on_layer(self, layer: str, xy: Pt) -> Pt:
        """Ближайшая к xy точка коридорных линий слоя (полоса слоя со смещением); нет линий — xy."""
        best: tuple[float, Pt] | None = None
        target = Point(xy)
        for ln in self.res.lines:
            if ln.layer != layer or ln.apt is not None or ln.kind != "route" or len(ln.pts) < 2:
                continue
            geom = LineString([(x, y) for x, y, _ in ln.pts])
            d = float(geom.distance(target))
            if best is None or d < best[0]:
                q = geom.interpolate(geom.project(target))
                best = (d, (float(q.x), float(q.y)))
        return best[1] if best is not None else xy

    def node_xy(self, node: int) -> Pt:
        return (float(self.rg.xy[node][0]), float(self.rg.xy[node][1]))

    def foreign(self, apt: int) -> dict[int, float]:
        """Узлы, закрытые для путей квартиры: МОП и чужие квартиры (inf)."""
        if apt not in self._foreign:
            owner = np.array([self.apt_of_comp.get(int(c), -1) for c in self.node_comp])
            bad = self.node_mop | ((self.node_comp > 0) & (owner != apt))
            self._foreign[apt] = dict.fromkeys(np.nonzero(bad)[0].tolist(), float("inf"))
        return self._foreign[apt]

    def leadin(self, sh: Shaft, layer: str, z: float, node: int, slot: str | None = None) -> None:
        xy = self.riser(sh, layer, slot=slot)
        tgt = (float(self.rg.xy[node][0]), float(self.rg.xy[node][1]))
        line = Line3D(layer, [(xy[0], xy[1], z), (tgt[0], tgt[1], z)], None, "leadin")
        self.res.lines.append(line)
        self._leadins.append((line, sh.id, slot or layer))

    def apt_info(self, ap: Apartment) -> dict[str, object]:
        return self.res.per_apt.setdefault(ap.idx, {"number": ap.number})

    def path_len_mm(self, nodes: list[int]) -> float:
        if len(nodes) < 2:
            return 0.0
        ls = LineString([(float(self.rg.xy[n][0]), float(self.rg.xy[n][1])) for n in nodes])
        return float(ls.simplify(self.p.num("path_simplify_mm")).length)

    def assign(
        self, shafts: list[Shaft], targets: dict[int, int]
    ) -> tuple[dict[int, Shaft], Tree, dict[int, Shaft]]:
        """Квартира -> ближайшая по пути шахта.

        Одно лесное дерево от узлов всех шахт: путь к цели идёт от ближайшего источника, так что
        «ближайшая шахта» и её путь получаются за один обход сетки.
        """
        by_node: dict[int, Shaft] = {}
        for sh in shafts:
            n = self.shaft_node(sh)
            if n is not None:
                by_node.setdefault(n, sh)
        tree = spt(self.rg, list(by_node), set(targets.values()))
        pick: dict[int, Shaft] = {}
        for ai, node in targets.items():
            path = node_path(tree, node)
            if path and path[0] in by_node:
                pick[ai] = by_node[path[0]]
        return pick, tree, by_node

    def path_from(self, tree: Tree, source: int, target: int) -> list[int]:
        """Путь от конкретной шахты: из леса, а если там ближе другая шахта — отдельным обходом."""
        path = node_path(tree, target)
        if path and path[0] == source:
            return path
        return node_path(spt(self.rg, [source], [target]), target)

    # ---------- подготовка узлов (чтобы деревья путей считались один раз с общим набором целей)
    def _prepare(self) -> None:
        m, rg = self.m, self.rg
        if m.lifts:
            names = ", ".join(f"{lf.label} ({lf.area_m2:.1f} м²)" for lf in m.lifts)
            self.issue(
                "lift_shaft_closed",
                f"справка: шахты лифтов, слитые на плане с холлом, закрыты для трасс: {names}",
            )
        for miss in m.lift_misses:
            self.issue(
                "lift_shaft_not_separated",
                f"лифт {miss.label}: {miss.reason} — трассы могут пройти через шахту, "
                "проверить по плану",
            )
        self.ov_mop = [
            s for s in m.shafts if "ОВ" in s.systems and s.place == "mop" and s.has_contour
        ]
        self.vk_mop = [
            s for s in m.shafts if "ВК" in s.systems and s.place == "mop" and s.has_contour
        ]
        for ap in m.apts.values():
            if ap.entry_door is None:
                self.issue(
                    "water_no_entry_door", f"{ap.number}: водоснабжение — нет входной двери", ap
                )
                continue
            p_mop, p_apt = self.door_sides(ap.entry_door)
            n_in = rg.node(*p_apt, r_mm=self.p.num("entry_node_radius_mm"))
            n_mop = rg.node(*p_mop, r_mm=self.p.num("door_side_radius_mm"), only_mop=True)
            if n_in is None or n_mop is None:
                self.issue(
                    "water_entry_outside",
                    f"{ap.number}: водоснабжение — точка ввода/МОП у двери вне проходимой области",
                    ap,
                )
                continue
            self.entry[ap.idx] = (n_in, (float(rg.xy[n_in][0]), float(rg.xy[n_in][1])), n_mop)
        # приборы нужны выбору комнаты коллектора (ванна, поддон); от отопления не зависят
        fixtures.place(self)
        for ap in m.apts.values():
            col = heatsrc.find_collector(self, ap)
            if col is None:
                self.issue(
                    "heat_no_collector",
                    f"{ap.number}: отопление — не найден коллектор у входной двери",
                    ap,
                )
            else:
                self.coll[ap.idx] = (col.node, col.xy)
                self.coll_room[ap.idx] = col.room_id
        for s in (s for s in m.shafts if "ПК" in s.systems):
            n = rg.node(
                *(s.mop_exit or s.label_pt), r_mm=self.p.num("pk_node_radius_mm"), only_mop=True
            )
            if n is not None:
                self.pk_nodes.append(n)
            else:
                self.issue("fire_pk_no_corridor", f"ПК {s.id}: нет МОП рядом — ВПВ не подведена")
        self.heat_targets = {v[0] for v in self.coll.values()}
        self.water_targets = {v[0] for v in self.entry.values()} | {
            v[2] for v in self.entry.values()
        }
        self.fire_targets = set(self.pk_nodes)

    # ---------- водоснабжение
    def water(self) -> None:
        m, rg, res = self.m, self.rg, self.res
        shafts = self.vk_mop
        entry = self.entry
        pick, forest, node_of = self.assign(shafts, {a: v[0] for a, v in entry.items()})
        shaft_node = {sh.id: n for n, sh in node_of.items()}
        for ai in entry:
            if ai not in pick:
                self.issue(
                    "water_no_path",
                    f"{m.apts[ai].number}: водоснабжение — путь от шахты ВК не найден",
                    m.apts[ai],
                )
        by_shaft: dict[str, list[int]] = {}
        for ai, sh in pick.items():
            by_shaft.setdefault(sh.id, []).append(ai)
        for sid in sorted(by_shaft):
            apt_ids = by_shaft[sid]
            sh = next(s for s in shafts if s.id == sid)
            n0 = shaft_node[sid]
            paths = {a: node_path(forest, entry[a][0]) for a in apt_ids}
            drops = self.meter_drops(apt_ids)
            chains = tree_chains(rg, list(paths.values()), self.simplify)
            for lay in ("M-VK-V1", "M-VK-T3"):
                self.riser(sh, lay)
                self.leadin(sh, lay, self.z_tier1, n0)
                self.add_chains(lay, chains, self.z_tier1, None, self.node_xy(n0), drops)
            # Т4 — по коридору до последней квартиры ветки (с каждой стороны от шахты), без вводов
            sx = sh.centroid[0]
            p4s: list[list[int]] = []
            for side in (-1, 1):
                grp = [a for a in apt_ids if (entry[a][1][0] - sx) * side > 0]
                if not grp:
                    continue
                last = max(grp, key=lambda a: forest[entry[a][2]])
                p4 = self.path_from(forest, n0, entry[last][2])
                if p4:
                    p4s.append(p4)
                    res.nodes.append(
                        NodeMark(
                            "M-NODE", "t4_end", self.node_xy(p4[-1]), self.z_tier1, last, "water"
                        )
                    )
                    self.apt_info(m.apts[last])["t4_last_of_branch"] = True
            if p4s:
                self.riser(sh, "M-VK-T4")
                self.leadin(sh, "M-VK-T4", self.z_tier1, n0)
                self.add_chains(
                    "M-VK-T4",
                    tree_chains(rg, p4s, self.simplify),
                    self.z_tier1,
                    None,
                    self.node_xy(n0),
                )
            for a in apt_ids:
                ap = m.apts[a]
                info = self.apt_info(ap)
                info["water_shaft"] = sh.id
                info["water_path_m"] = round(self.path_len_mm(paths[a]) / 1000, 2)
            self.place_meters(apt_ids, ("M-VK-V1", "M-VK-T3"))

    # ---------- канализация
    def sewer(self) -> None:
        for sh in self.m.shafts:
            if "ВК" in sh.systems and sh.place == "apartment" and sh.has_contour:
                self.riser(sh, "M-VK-K1")

    # ---------- стояки (вертикали на весь этаж) с разносом
    def riser_outer_mm(self, layer: str, tag: RiserEntry | None) -> float:
        """Наружный габарит стояка: размер реестра + 2 изоляции; нет размера — умолчание."""
        size: float | None = None
        if tag is not None:
            if tag.dn_mm is not None:
                size = float(tag.dn_mm)
            elif tag.d_mm is not None:
                size = float(tag.d_mm)
            elif tag.section_mm is not None:
                size = float(max(tag.section_mm))
        if size is None:
            return self.p.num("riser_default_d_mm")
        return size + 2 * self.p.num_map("riser_insulation_mm").get(layer, 0.0)

    def _riser_points(self, sh: Shaft, keys: list[str]) -> list[Pt]:
        """Центры стояков шахты: ряд по длинной стороне контура; не помещаются — прежний шаг."""
        n = len(keys)
        cx, cy = sh.centroid
        if n == 1:
            return [(cx, cy)]
        sizes = [
            self.riser_outer_mm(self.slot_layer[(sh.id, key)], self.slot_tag.get((sh.id, key)))
            for key in keys
        ]
        gap = self.p.num("riser_gap_mm")
        if sh.contour is not None:
            pts = shaftlayout.layout(sh.contour, sizes, gap)
            if pts is not None:
                return pts
            fr = shaftlayout.frame_of(sh.contour)
            size_txt = f"{fr.length:.0f}×{fr.width:.0f} мм" if fr else "не определён"
            self.issue(
                "riser_shaft_overfill",
                f"справка: шахта {sh.id}: {n} стояков, сумма габаритов с зазорами "
                f"{shaftlayout.total_mm(sizes, gap):.0f} мм, контур {size_txt} — не помещаются, "
                f"оставлен прежний шаг {self.p.num('riser_step_mm'):.0f} мм по центру шахты",
            )
        step = self.p.num("riser_step_mm")
        return [(cx + (k - (n - 1) / 2) * step, cy) for k in range(n)]

    def finalize_risers(self) -> None:
        by_id = {s.id: s for s in self.m.shafts}
        for sid in sorted(self.riser_x):
            d = self.riser_x[sid]
            sh = by_id[sid]
            used: list[dict[str, object]] = []
            for (key, _k), (x, y) in zip(d.items(), self._riser_points(sh, list(d)), strict=True):
                lay = self.slot_layer[(sid, key)]
                tag = self.slot_tag.get((sid, key))
                # стояк отопления начинается на оси подводки (в стяжке), чтобы вертикаль и
                # горизонталь стыковались; остальные — от чистого пола
                z_low = self.z_heat if SYSTEM_OF_LAYER.get(lay) == "heating" else self.zf
                self.res.lines.append(
                    Line3D(
                        lay,
                        [(x, y, z_low), (x, y, self.zf + self.h)],
                        None,
                        "riser",
                        stack_dn_mm=tag.dn_mm if tag else None,
                        stack_size=aptvent.size_of(tag) if tag else None,
                        mark=tag.mark if tag else None,
                    )
                )
                self.res.nodes.append(
                    NodeMark(
                        "M-RISER",
                        "riser",
                        (x, y),
                        z_low,
                        None,
                        SYSTEM_OF_LAYER.get(lay),
                        label=tag.label() if tag else None,
                    )
                )
                valve = self.slot_valve.get((sid, key))
                if valve is not None:
                    kind, z_key = valve
                    # НО — на оси сборного воздуховода; НЗ — по valve_z_mm от чистого пола
                    z_mm = (
                        self.z_vent
                        if kind == "valve_no"
                        else self.zf + self.p.num_map("valve_z_mm")[z_key]
                    )
                    self.res.nodes.append(
                        NodeMark("M-NODE", kind, (x, y), z_mm, None, SYSTEM_OF_LAYER.get(lay))
                    )
                for ln, lead_sid, lead_key in self._leadins:
                    if lead_sid == sid and lead_key == key:
                        x0, y0, z0 = ln.pts[0]
                        ln.pts[0] = (x, y, z0)
                        if len(ln.pts) > 2 and ln.pts[1][:2] == (x0, y0):  # вертикаль у стояка
                            ln.pts[1] = (x, y, ln.pts[1][2])
                        _square_leadin(ln, self.res.lines)
                used.append(
                    {
                        "layer": lay,
                        "system": tag.system if tag else None,
                        "mark": tag.mark if tag else None,
                        "role": tag.role if tag else None,
                        "dn_mm": tag.dn_mm if tag else None,
                    }
                )
            self.res.shaft_use[sid] = [self.slot_layer[(sid, key)] for key in d]
            self.res.shaft_risers[sid] = used

    def run(self) -> Result:
        self._prepare()
        heating.route(self)
        if self.registry is None:
            self.water()
            fire.route(self)
            self.issue(
                "risers_registry_missing",
                "справка: реестр стояков не задан — стояки по подписям шахт АР",
            )
        else:
            self.registry = riserplan_air.resolve_roles(self, self.registry)
            riserplan.place_water(self, self.registry)
            riserplan.place_fire(self, self.registry)
            riserplan_air.place_extra(self, self.registry)
        # v12: разводки по квартирам и помещениям (А4, этап Б) — вызовы модулей ниже
        aptwater.route(self)
        aptvent.route(self)
        smoke.route(self)
        aircond.run(self)
        # К1 из реестра заменяет автоматическую; реестр без К1 — стояки в шахтах ВК квартир
        if self.registry is None:
            self.sewer()
        elif not any(e.system == "K1" for e in self.registry):
            aptsewer.place_risers(self)
        self.finalize_risers()
        aircond.under_ducts(self)  # v16.2: фреон не сквозь короб — по окончательным подводкам
        layering.resolve(self)  # v16.6: сети МОП по приоритету слоёв, ниже по списку — уткой под
        aptsewer.route(self)  # К1 в квартирах: позиции стояков известны после finalize_risers
        return self.res


def _square_leadin(ln: Line3D, others: list[Line3D]) -> None:
    """Подводка от стояка без косого отрезка (v16).

    Горизонталь от стояка до узла коридора шла прямой из точки стояка в шахте — под случайным
    углом. Теперь излом: сначала по преобладающему направлению (выход из шахты поперёк её стены),
    затем вдоль стены к узлу; если такой излом пересекает линии своего слоя — другой порядок; оба
    пересекают — подводка остаётся прямой.
    """
    if len(ln.pts) < 2:
        return
    (ax, ay, az), (bx, by, bz) = ln.pts[-2], ln.pts[-1]
    if abs(bx - ax) <= 1.0 or abs(by - ay) <= 1.0 or abs(az - bz) > 1e-6:
        return
    first, second = (bx, ay), (ax, by)
    if abs(bx - ax) < abs(by - ay):
        first, second = second, first
    mine = [
        LineString([(x, y) for x, y, _ in o.pts])
        for o in others
        if o is not ln and o.layer == ln.layer and o.kind != "riser" and len(o.pts) >= 2
    ]
    end, start = Point(bx, by), Point(ax, ay)
    for cx, cy in (first, second):
        path = LineString([(ax, ay), (cx, cy), (bx, by)])
        if not any(_clashes(path.intersection(g), start, end) for g in mine):
            ln.pts.insert(len(ln.pts) - 1, (cx, cy, az))
            return


def _clashes(hit: BaseGeometry, start: Point, end: Point) -> bool:
    """Пересечение не только в концах подводки: общий участок или точка вдали от концов."""
    parts = list(getattr(hit, "geoms", [hit])) if not hit.is_empty else []
    for g in parts:
        if g.geom_type != "Point":
            if g.length > 1.0:
                return True
            continue
        if g.distance(start) > 1.0 and g.distance(end) > 1.0:
            return True
    return False
