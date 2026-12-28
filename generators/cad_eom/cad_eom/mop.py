"""Освещение мест общего пользования: рабочее и аварийное — две независимые сети от своих стояков,
по группам помещений; указатели на пути к лестнице, датчики и выключатели.

Число светильников — по освещённости помещения и площади. Светильник условный: тип и мощность
задаёт дизайн-проект, до него в ведомости остаётся расчётное число.
"""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count, pairwise

import numpy as np
from shapely.geometry import LineString, Point

from cad_eom import geo
from cad_eom.eo import (
    NAME_JBOX,
    ceil_dev,
    chains_to_polys,
    junctions,
    vertical,
    wall_dev,
)
from cad_eom.model import Carrier, Count, Line, Niche, Poly, Pt, Pt3, Result
from cad_eom.riser_room import near_groups
from cad_eom.site import Site
from cad_mep.dxfin import Door
from cad_mep.raster import dist_to_background, label
from cad_mep.rooms import Model
from cad_mep.route import RouteGrid, node_path

SYS_MOP = "ЭОМ: освещение МОП"
SYS_EM = "ЭОМ: аварийное освещение МОП"
LAYER_MOP = "E-EO-MOP"
LAYER_EM = "E-EO-EM"

NAME_LAMP = "Светильник МОП светодиодный, рабочее освещение"
NAME_LAMP_EM = "Светильник МОП светодиодный, аварийное освещение"
NAME_JBOX_EM = "Коробка распаечная огнестойкая"
NAME_EXIT = "Указатель «Выход» с автономным питанием"
NAME_ZONE = "Указатель «Зона безопасности МГН»"
NAME_ARROW = "Указатель направления эвакуации со стрелкой, с автономным питанием"
NAME_HYDRANT = "Указатель «Пожарный кран»"
NAME_SENSOR = "Датчик движения и присутствия"
NAME_SWITCH = "Выключатель освещения технического помещения"
NAME_STAIR = "Стояк освещения лестничной клетки (трасса на высоту этажа)"

STEP_FACTOR = 0.9  # шаг светильников уменьшается, пока не наберётся расчётное число
STEP_MIN_MM = 900.0
FREE_STANDING_MM = 300.0  # предмет внутри клетки не толще этого — ограждение, стойка, а не стена
FLIGHT_SHARE = 0.85  # полоса маршей: ряды клеток не короче этой доли самого длинного
OFF_TRAY_MM = 500.0
ROOT_EDGE_MM = 100.0  # начало рабочей сети у края ряда щитов
ROOT_NEAR_MM = 2000.0  # шкаф и стояк дальше этого от ряда щитов началу сети не мешают
ROOT_CLEAR_MM = 300.0  # от него вдоль стены до шкафа СС и до стояка аварийной сети
AXIS_PULL = 4.0  # ось идёт посередине: клетка у стены дороже клетки вдали от стен на столько
TURN_ARM_MM = 1000.0  # направление оси — по отрезку не короче этого
BRANCH_SLACK_MM = 500.0  # ветвь, не вышедшая дальше угла помещения, — не ответвление
AREA_ROUNDS = 30
SIGNS = "указатели"
ESCAPE = ("corridor", "hall", "airlock")  # по ним выходят: указатели «Выход», датчики движения


@dataclass
class Lamp:
    node: int
    em: bool = False


@dataclass
class Room:
    comp: int
    kind: str  # corridor | hall | airlock | stair | tech | other
    name: str
    lamps: list[Lamp] = field(default_factory=list)
    exit_mm: int | None = None  # от двери на пути к выходу до ближнего аварийного, наибольшее


@dataclass(frozen=True)
class Net:
    """Сеть одного вида освещения: своя марка, полоса в коридоре, высота и корни."""

    system: str
    layer: str
    cable: str
    jbox: str
    rg: RouteGrid
    z: float
    roots: dict[int, str]  # узел у стояка -> имя ниши
    em: bool


@dataclass(frozen=True)
class Stop:
    """Прибор на линии: узел трассы, точка и высота прибора."""

    node: int
    xy: Pt
    z: float
    group: str


@dataclass(frozen=True)
class Axis:
    """Ось помещения: ветви от стены до стены, места поворотов и ответвлений, запас до стен."""

    comp: int
    branches: list[list[Pt]]
    turns: list[Pt]
    clear: dict[int, float]  # узел помещения -> до ближайшей стены, мм


@dataclass(frozen=True)
class Way:
    """Проём между помещениями: одна дверь или створки двустворчатой."""

    mid: Pt
    width: float
    normal: Pt


def _links(s: Site) -> list[tuple[int, int, Way]]:
    """Проёмы между помещениями; створки одной двери — один проём."""
    pairs: dict[tuple[int, int], list[Door]] = {}
    for lk in s.m.door_links:
        if lk.a is not None and lk.b is not None and lk.a != lk.b:
            pairs.setdefault((min(lk.a, lk.b), max(lk.a, lk.b)), []).append(lk.door)
    out: list[tuple[int, int, Way]] = []
    gap = s.p.num("door_leaf_gap_mm")
    for (a, b), left in sorted(pairs.items()):
        while left:
            leaves = [left.pop(0)]
            for d in leaves:  # проём растёт по ходу обхода
                near = [q for q in left if _same_opening(d, q, gap)]
                leaves += near
                left = [q for q in left if q not in near]
            out.append((a, b, _way(leaves)))
    return out


def _same_opening(d: Door, q: Door, gap: float) -> bool:
    apart = min(geo.dist(u, v) for u in (d.a, d.b) for v in (q.a, q.b))
    return apart <= gap and abs(geo.dot(d.normal(), q.normal())) > 0.9


def _way(leaves: Sequence[Door]) -> Way:
    """Проём по крайним точкам створок."""
    n = leaves[0].normal()
    t = geo.perp(n)
    ends = [q for d in leaves for q in (d.a, d.b)]
    mid = _middle(ends)
    along = [geo.dot(geo.sub(q, mid), t) for q in ends]
    lo, hi = min(along), max(along)
    return Way(geo.add(mid, t, (lo + hi) / 2), hi - lo, n)


class Mop:
    def __init__(
        self,
        s: Site,
        niches: list[Niche],
        res: Result,
        hydrants: Sequence[Pt] = (),
        direction_signs: bool = False,
    ) -> None:
        self.s, self.niches, self.res = s, niches, res
        self.hydrants = self._by_room(hydrants)  # места пожарных шкафов (given.py)
        self.direction_signs = direction_signs
        p = s.p
        self.tol = p.num("chain_simplify_mm")
        self.od = round(p.num("conduit_p16_od_mm"))
        self.links = _links(s)
        self.trays = [
            LineString([(x, y) for x, y, _z in q.pts]).buffer((q.w_mm or 0) / 2 + self.od)
            for q in res.polys
            if q.layer == "E-SS-TRAY" and geo.plan_len([(x, y) for x, y, _z in q.pts]) > 1.0
        ]
        mop = sorted(c.id for c in s.m.comps.values() if c.kind == "mop")
        self.kinds = {c: s.mop_kind(c) for c in mop}
        self.blank = set(
            s.m.orphans
        )  # без марки на листе и вне квартир: пройти можно, что это — неясно
        self.exits = [c for c in mop if any(s.is_stair(r.name) for r in s.rooms_of(c))]
        self.to_exit = self._exit_distance(("tech",))
        # отдельные лестницы, до которых есть путь мимо коридоров
        self.past_corridors = {
            c: own
            for c, d in self._exit_distance(("tech", "corridor")).items()
            if (own := {e: k for e, k in d.items() if self.kinds[e] == "stair"})
        }
        self.through = {o for c in self.kinds for _w, o in self._exit_doors(c)}  # на пути к выходу
        self.rooms = self._rooms()
        roots = {self._work_root(nc): nc.name for nc in niches}
        self.work = Net(
            SYS_MOP, LAYER_MOP, p.text("lt_cable"), NAME_JBOX, s.rg_eo, s.z.z_eo, roots, False
        )
        self.em = Net(
            SYS_EM,
            LAYER_EM,
            p.text("mop_em_cable"),
            NAME_JBOX_EM,
            s.rg_em,
            s.z.z_em,
            self._em_roots(),
            True,
        )

    def _by_room(self, hydrants: Sequence[Pt]) -> dict[int, list[Pt]]:
        """Пожарные шкафы по помещениям МОП, откуда к ним подходят; далеко от МОП — замечание."""
        s = self.s
        out: dict[int, list[Pt]] = {}
        far = 0
        for q in hydrants:
            n = s.rg.node(*q, r_mm=s.p.num("hydrant_reach_mm"), only_mop=True)
            if n is None:
                far += 1
            else:
                out.setdefault(int(s.node_comp[n]), []).append(q)
        if far:
            self.res.issue(
                "mop_hydrant_far",
                f"пожарных шкафов дальше {s.p.num('hydrant_reach_mm') / 1000:g} м от МОП: {far} — "
                "место проверить",
            )
        return out

    def run(self) -> list[dict[str, object]]:
        """Строит обе сети; возвращает помещения МОП с числом светильников для проверок."""
        stops: dict[bool, list[Stop]] = {False: [], True: []}
        for room in self.rooms.values():
            if room.kind == "stair":
                self._stair(room)
            else:
                self._room_lamps(room, stops)
        stops[True] += self._signs()
        for net in (self.work, self.em):
            self._route(net, stops[net.em])
        if not any(r.lamps for r in self.rooms.values()):
            self.res.issue("mop_no_lights", "в МОП нет помещений, узнанных по экспликации")
        return [
            {
                "comp": r.comp,
                "name": r.name,
                "kind": r.kind,
                "area_m2": round(self._area(r.comp), 2),
                "lights": sum(not q.em for q in r.lamps),
                "emergency": sum(q.em for q in r.lamps),
                "exit_to_emergency_mm": r.exit_mm,
            }
            for r in self.rooms.values()
        ]

    # ---------- помещения
    def _rooms(self) -> dict[int, Room]:
        """Помещения с освещением: узнанные по названию, кроме шахт и лифтов."""
        s = self.s
        out: dict[int, Room] = {}
        unknown: list[str] = []
        for cid, kind in self.kinds.items():
            area = s.m.comps[cid].area_m2
            if kind is None:
                if cid not in self.through and area >= s.p.num("mop_unnamed_min_m2"):
                    unknown.append(f"{area:.1f} м²")
            elif kind != "unlit":
                out[cid] = Room(cid, kind, s.comp_name(cid))
        for cid in sorted(self.through):
            if self.kinds.get(cid) is None:
                unknown.append(f"{s.m.comps[cid].area_m2:.1f} м² на пути к лестнице")
        if unknown:
            self.res.issue(
                "mop_room_unnamed",
                f"помещения МОП без названия в экспликации, освещение не поставлено: "
                f"{', '.join(unknown)}",
            )
        for cid in self.exits:
            rest = [r.name for r in s.rooms_of(cid) if r.name and not s.is_stair(r.name)]
            if rest or self.kinds[cid] != "stair":
                stair = self.kinds[cid] == "stair"
                left = "остальная часть контура" if stair else "площадки и стояк лестницы"
                self.res.issue(
                    "mop_stair_merged",
                    f"лестничная клетка в одном контуре с другим помещением, {left} без "
                    f"освещения: «{s.comp_name(cid)}»",
                )
        return out

    def _exit_distance(self, closed: Collection[str]) -> dict[int, dict[int, int]]:
        """Помещение -> лестница -> дверей до неё. Путь не идёт через другую лестницу, лифт, шахту и
        помещения видов closed; контур, слитый с лестницей, — и выход, и проход к остальным."""
        out: dict[int, dict[int, int]] = {e: {e: 0} for e in self.exits}
        for e in self.exits:
            front = [e]
            for k in count(1):
                around = {o for c in front for _w, o in self._doors(c)}
                front = [
                    c
                    for c in sorted(around)
                    if (c in self.blank or self.kinds.get(c, "unlit") not in ("unlit", "stair"))
                    and e not in out.get(c, {})
                ]
                for c in front:
                    out.setdefault(c, {})[e] = k
                front = [c for c in front if self.kinds.get(c) not in closed]
                if not front:
                    break
        return out

    def _way_out(self, comp: int) -> int:
        """Дверей до ближайшей лестницы, не считая слитой с этим же контуром; пути нет — 0."""
        return min((k for k in self.to_exit.get(comp, {}).values() if k), default=0)

    def _doors(self, comp: int) -> list[tuple[Way, int]]:
        """Двери помещения и помещения за ними."""
        return [(w, b if a == comp else a) for a, b, w in self.links if comp in (a, b)]

    def _exit_doors(self, comp: int) -> list[tuple[Way, int]]:
        """Двери помещения на пути к лестницам и помещения за ними. Из коридора — ко всем
        лестницам. Из холла и тамбура — к отдельным лестницам мимо коридоров, а если таких нет —
        через коридор; из тамбура — только к ближайшей."""
        kind = self.kinds.get(comp)
        far = self.to_exit
        if kind != "corridor" and comp in self.past_corridors:
            far = self.past_corridors
        goals = {e: k for e, k in far.get(comp, {}).items() if k}
        if kind == "stair" or not goals:
            return []
        if kind == "airlock":
            near = min(goals.values())
            goals = {e: k for e, k in goals.items() if k == near}
        return [
            (w, o)
            for w, o in self._doors(comp)
            if any(far.get(o, {}).get(e) == k - 1 for e, k in goals.items())
        ]

    def _work_root(self, nc: Niche) -> int:
        """Начало рабочей сети — у щитов ниши: посередине ряда, а если там шкаф СС или стояк
        аварийной сети — у края ряда. Середина длинной ниши не годится: опуск проходит сквозь
        лоток шкафа СС."""
        s = self.s
        t = geo.perp(nc.normal)
        comp = int(s.node_comp[nc.node])
        busy = [*s.em_labels, *([nc.cabinet_face] if nc.cabinet_face is not None else [])]
        edge = nc.row_half_mm + ROOT_EDGE_MM
        busy = [q for q in busy if geo.dist(q, nc.row_center) <= edge + ROOT_NEAR_MM]
        places: list[tuple[bool, int, int]] = []
        for k, off in enumerate((0.0, edge, -edge)):
            at = geo.add(nc.row_center, t, off)
            node = s.rg.node(*geo.add(at, nc.normal, 100.0), r_mm=300.0, comp=comp)
            if node is None:
                continue
            along = [abs(geo.dot(geo.sub(q, at), t)) for q in busy]
            places.append((min(along, default=math.inf) < ROOT_CLEAR_MM, k, node))
        return self._spot(min(places)[2] if places else nc.node, comp)

    def _em_roots(self) -> dict[int, str]:
        """Аварийная сеть — от подписанных стояков СПЗ: у каждой ниши от ближнего к ней, а если у
        ниш подписей нет — от любого на листе. Ниша, куда от них нет пути по МОП, — сама себе
        корень; подписей нет совсем — корни у всех ниш ЭО."""
        s, res = self.s, self.res
        reach = s.p.num("em_riser_reach_mm")
        out: dict[int, str] = {}
        bare: list[str] = []
        for nc in self.niches:
            near = [q for q in s.em_labels if geo.dist(q, nc.face) <= reach]
            for at in sorted(near, key=lambda q: geo.dist(q, nc.face)):
                node = self._root(geo.add(at, nc.normal, 300.0))
                if node is not None and self._reaches([node], nc.node):
                    out[node] = nc.name
                    break
            else:
                bare.append(nc.name)
        if not out:
            for grp in near_groups(s.em_labels, OFF_TRAY_MM * 2):
                at = s.em_labels[grp[0]]
                node = self._root(at)
                if node is not None:
                    out[node] = min(self.niches, key=lambda nc: geo.dist(at, nc.face)).name
        own = [nc for nc in self.niches if not self._reaches(list(out), nc.node)]
        fed = [name for name in bare if name not in {nc.name for nc in own}]
        if fed:
            res.issue(
                "em_riser_far",
                f"у щитов {', '.join(fed)} стояк СПЗ не подписан ближе {reach / 1000:g} м: "
                f"аварийное освещение начато от подписанных на листе",
            )
        if own:
            why = "подписан в стороне от МОП" if s.em_labels else "на листе не подписан"
            if out:
                why = "подписан, но пути от него по МОП нет"
            res.issue(
                "em_riser_not_shown",
                f"стояк СПЗ {why}, аварийное освещение начато от ниши ЭО: "
                f"{', '.join(nc.name for nc in own)}",
            )
        return out | {nc.node: nc.name for nc in own}

    def _reaches(self, roots: list[int], node: int) -> bool:
        """Есть путь по МОП: подпись бывает рядом по прямой, но за стеной."""
        s = self.s
        return bool(roots and node_path(s.tree(s.rg_em, roots, {node}, s.mop_only()), node))

    def _root(self, at: Pt) -> int | None:
        s = self.s
        node = s.rg_em.node(*at, r_mm=1200.0, only_mop=True)
        return None if node is None else self._spot(node, int(s.node_comp[node]))

    # ---------- светильники
    def lamps_needed(self, room: Room) -> int:
        """Светильников по освещённости: E · S · Kз / (Ф · η); не меньше одного рабочего и одного
        аварийного."""
        p = self.s.p
        lux = p.num_map("mop_lux").get(room.kind, p.num("mop_lux_other"))
        n = lux * self._area(room.comp) * p.num("mop_lamp_reserve")
        n /= p.num("mop_lamp_lm") * p.num("mop_lamp_utilization")
        return max(2, math.ceil(n - 1e-6))

    def _area(self, comp: int) -> float:
        """Площадь помещения без шахт лифтов, слитых с ним."""
        m = self.s.m
        return m.comps[comp].area_m2 - sum(q.area_m2 for q in m.lifts if q.comp == comp)

    def _room_lamps(self, room: Room, stops: dict[bool, list[Stop]]) -> None:
        s, res = self.s, self.res
        need = least = self.lamps_needed(room)
        doors = [d.mid for d, _o in self._exit_doors(room.comp)]
        axis = self._axis(room.comp)
        while True:  # у каждого выхода — аварийный, и хотя бы один остаётся рабочим
            nodes = self._places(axis, need)
            xy = [geo.node_xy(s.rg, n) for n in nodes]
            em = emergency(
                xy,
                doors,
                axis.turns,
                s.p.num("mop_em_share"),
                self.hydrants.get(room.comp, ()),
                s.p.num("mop_em_reach_mm"),
            )
            if len(em) < len(nodes) or len(nodes) < need:
                break
            need = len(nodes) + 1
        if not nodes:
            res.issue("mop_no_place", f"«{room.name}»: светильники не поставлены, места нет")
            return
        if len(nodes) < least:
            res.issue(
                "mop_lamps_short",
                f"«{room.name}»: по освещённости светильников {least}, места хватило на "
                f"{len(nodes)}",
            )
        if len(em) == len(nodes):  # рабочий нужен и у шкафов: снимается тот, без кого они освещены
            em.remove(_spare(xy, em, self.hydrants.get(room.comp, ()), s.p.num("mop_em_reach_mm")))
        self._dark_hydrants(room, [xy[i] for i in em])
        size = s.p.size("mop_light_size_mm")
        z = s.z.slab_bottom if room.kind == "tech" else s.z.ceiling
        for i, (n, q) in enumerate(zip(nodes, xy, strict=True)):
            a = i in em
            room.lamps.append(Lamp(n, a))
            layer = LAYER_EM if a else "E-EO-DEV"
            name = f"Светильник {'аварийный' if a else 'рабочий'} ({room.name})"
            res.elems.append(
                ceil_dev("light_em" if a else "light_mop", layer, q, z, size, name, None)
            )
            res.counts.append(
                Count(SYS_EM if a else SYS_MOP, NAME_LAMP_EM if a else NAME_LAMP, None)
            )
            stops[a].append(Stop(n, q, z, self._group(room)))
        if doors and em:
            room.exit_mm = round(max(min(geo.dist(d, xy[i]) for i in em) for d in doors))
        if room.kind in ESCAPE:
            self._sensor(room, min(xy, key=lambda q: geo.dist(q, _middle(xy))), size[0])
        elif room.kind == "tech":
            self._tech_switches(room, stops)

    def _dark_hydrants(self, room: Room, em: Sequence[Pt]) -> None:
        reach = self.s.p.num("mop_em_reach_mm")
        far = [
            q for q in self.hydrants.get(room.comp, ()) if all(geo.dist(q, e) > reach for e in em)
        ]
        if far:
            self.res.issue(
                "mop_hydrant_dark",
                f"«{room.name}»: у {len(far)} пожарных шкафов аварийный светильник дальше 2 м — "
                "места ближе нет",
            )

    def _sensor(self, room: Room, lamp: Pt, off: float) -> None:
        """Датчик — рядом со средним светильником, внутри помещения."""
        s, res = self.s, self.res
        beside = (geo.add(lamp, d, off) for d in geo.AXES)
        at = next((q for q in beside if geo.comp_at(s.m, q) == room.comp), lamp)
        size, name = s.p.size("sensor_size_mm"), f"{NAME_SENSOR} ({room.name})"
        res.elems.append(ceil_dev("motion_sensor", "E-EO-DEV", at, s.z.ceiling, size, name, None))
        res.counts.append(Count(SYS_MOP, NAME_SENSOR, None))

    def _group(self, room: Room) -> str:
        """Группа по помещению; тамбур и проходной коридор — в группе коридора, через который к
        ним идёт линия (решается в _route по пути)."""
        return {"hall": "лифтовой холл", "tech": "технические помещения"}.get(
            room.kind, f"коридор {room.comp}"
        )

    def _tech_switches(self, room: Room, stops: dict[bool, list[Stop]]) -> None:
        """Рабочее и аварийное освещение технического помещения — своими выключателями у входа; к
        каждому — линия своей сети."""
        s, res = self.s, self.res
        size, z = s.p.size("switch_size_mm"), s.p.num("switch_z_mm")
        spots = (self._beside(w, room.comp) for w, _o in self._doors(room.comp))
        spot = next((q for q in spots if q is not None), None)
        node = None
        if spot is not None:
            node = s.rg.node(*geo.add(spot[0], spot[1], 150.0), r_mm=500.0, comp=room.comp)
        for a, k in ((False, -60.0), (True, 60.0)):
            res.counts.append(Count(SYS_EM if a else SYS_MOP, NAME_SWITCH, None))
            if spot is None or node is None:
                continue
            face, n = spot
            at = geo.add(face, geo.perp(n), k)
            name = f"{NAME_SWITCH}, {'аварийное' if a else 'рабочее'} ({room.name})"
            res.elems.append(wall_dev("switch_mop", layer_of(a), at, n, z, size, name, None))
            stops[a].append(Stop(node, at, z, self._group(room)))
        if node is None:
            res.issue(
                "mop_switch_no_place",
                f"«{room.name}»: у двери нет места для выключателей — посчитаны без линий",
            )

    def _beside(self, d: Way, comp: int) -> tuple[Pt, Pt] | None:
        """Точка стены рядом с дверью внутри помещения и нормаль в него: на стене с дверью, а где
        дверь во всю ширину — на боковой у входа."""
        n = self._inward(d, comp)
        if n is None:
            return None
        t = geo.perp(n)
        for sign in (1.0, -1.0):
            start = geo.add(geo.add(d.mid, t, sign * (d.width / 2 + 200.0)), n, 400.0)
            face = geo.face_along(self.s.m, comp, start, (-n[0], -n[1]), 700.0)
            if face is not None:
                return face, n
        for sign in (1.0, -1.0):
            start, side = geo.add(d.mid, n, 400.0), (t[0] * sign, t[1] * sign)
            face = geo.face_along(self.s.m, comp, start, side, d.width / 2 + 700.0)
            if face is not None:
                return face, (-side[0], -side[1])
        return None

    def _inward(self, d: Way, comp: int) -> Pt | None:
        n = d.normal
        for q in (n, (-n[0], -n[1])):
            if any(geo.comp_at(self.s.m, geo.add(d.mid, q, k)) == comp for k in (300.0, 600.0)):
                return q
        return None

    def _places(self, axis: Axis, need: int) -> list[int]:
        """Не меньше need мест с шагом не более mop_light_step_mm: в ряд по оси помещения, в
        широком — по площади."""
        step = self.s.p.num("mop_light_step_mm")
        if 2 * max(axis.clear.values(), default=0.0) > self.s.p.num("mop_row_max_width_mm"):
            return self._over_area(
                axis, max(need, math.ceil(self._area(axis.comp) * 1e6 / step**2))
            )
        out = self._along(axis, step)
        while len(out) < need and step > STEP_MIN_MM:
            step *= STEP_FACTOR
            out = self._along(axis, step)
        return out

    def _over_area(self, axis: Axis, need: int) -> list[int]:
        """Места равномерно по площади: каждое — посередине своей доли пола (метод Ллойда, начало —
        самые далёкие друг от друга точки)."""
        rg = self.s.rg
        nodes = np.array(sorted(axis.clear))
        xy = np.array([geo.node_xy(rg, int(n)) for n in nodes])
        seats = [int(np.argmax([axis.clear[int(n)] for n in nodes]))]
        away = np.hypot(*(xy - xy[seats[0]]).T)
        while len(seats) < min(need, len(nodes)):
            seats.append(int(away.argmax()))
            away = np.minimum(away, np.hypot(*(xy - xy[seats[-1]]).T))
        for _ in range(AREA_ROUNDS):
            own = np.array([np.hypot(*(xy - xy[i]).T) for i in seats]).argmin(axis=0)
            for k in range(len(seats)):
                share = np.nonzero(own == k)[0]
                off = np.hypot(*(xy[share] - xy[share].mean(axis=0)).T)
                seats[k] = int(share[off.argmin()])
        spots = [self._spot(int(nodes[i]), axis.comp, axis.clear) for i in seats]
        return list(dict.fromkeys(spots))

    def _axis(self, cid: int) -> Axis:
        """Ось помещения: самый длинный путь посередине между стенами и ветви к местам дальше
        mop_spine_cover_mm от неё. Ветвь в угол широкого помещения — не ответвление пути."""
        rg = self.s.rg
        clear = self._clearance(cid)
        if not clear:
            return Axis(cid, [], [], clear)
        top = max(clear.values())
        cost = {n: 1.0 + AXIS_PULL * (top - d) / top for n, d in clear.items()}
        a = _farthest(_dijkstra(rg, cost, [_farthest(clear)])[0])
        dist, pred = _dijkstra(rg, cost, [a])
        taken = _unwind(pred, _farthest(dist))
        core = _core(rg, taken, clear)
        branches = [self._line(cid, core, True)]
        turns = _bends(rg, core, clear, self.s.p.num("mop_turn_deg"))
        apart = _spread(rg, clear, {}, taken)
        cover = self.s.p.num("mop_spine_cover_mm")
        for _ in range(8):
            far = _farthest(apart)
            if apart[far] <= cover:
                break
            br = _unwind(_dijkstra(rg, cost, sorted(set(taken)))[1], far)
            fork, tip = geo.node_xy(rg, br[0]), geo.node_xy(rg, far)
            if geo.dist(fork, tip) > math.sqrt(2) * clear[br[0]] + BRANCH_SLACK_MM:
                turns.append(fork)
            tail = br[: len(br) - _hook(rg, br[::-1], clear)] or br
            branches.append(self._line(cid, tail, False))
            taken += br
            apart = _spread(rg, clear, apart, br)
        return Axis(cid, branches, turns, clear)

    def _line(self, cid: int, nodes: Sequence[int], both: bool) -> list[Pt]:
        """Ветвь точками, продолженная прямо до торцевой стены; both — с обоих концов."""
        s = self.s
        pts = [geo.node_xy(s.rg, n) for n in nodes]
        reach = s.m.gr.step * max(s.m.gr.nx, s.m.gr.ny)

        def run(q: Pt, d: Pt) -> Pt:
            return geo.face_along(s.m, cid, q, d, reach) or q

        arm = round(TURN_ARM_MM / s.rg.step)
        ends = geo.sub(pts[-1], pts[-1 - min(arm, len(pts) - 1)])
        starts = geo.sub(pts[0], pts[min(arm, len(pts) - 1)])
        if math.hypot(*ends) < TURN_ARM_MM / 2:  # помещение почти квадратное: вдоль длинной стороны
            size = [geo.dist(run(pts[0], d), run(pts[0], (-d[0], -d[1]))) for d in geo.AXES]
            ends = geo.AXES[size.index(max(size))]
            starts = (-ends[0], -ends[1])
        out = [*pts, run(pts[-1], geo.axis_snap(ends))]
        return [run(pts[0], geo.axis_snap(starts)), *out] if both else out

    def _clearance(self, cid: int) -> dict[int, float]:
        """Узлы трассы в помещении и расстояние от каждого до стены, мм."""
        rg = self.s.rg
        ys, xs = np.nonzero(rg.comp_of == cid)
        if len(ys) == 0:
            return {}
        y0, x0 = int(ys.min()) - 1, int(xs.min()) - 1
        mask = np.zeros((int(ys.max()) - y0 + 2, int(xs.max()) - x0 + 2), dtype=np.bool_)
        mask[ys - y0, xs - x0] = True
        d = dist_to_background(mask, (min(mask.shape) + 1) // 2)[ys - y0, xs - x0]
        return dict(zip(rg.idx[ys, xs].tolist(), ((d - 0.5) * rg.step).tolist(), strict=True))

    def _along(self, axis: Axis, step: float) -> list[int]:
        rg = self.s.rg
        out: list[int] = []
        for i, pts in enumerate(axis.branches):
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
                n = rg.node(*_at(pts, sm), r_mm=OFF_TRAY_MM, comp=axis.comp)
                n = self._spot(n, axis.comp, axis.clear) if n is not None else None
                if n is not None and n not in out:
                    out.append(n)
        return out

    def _spot(self, node: int, cid: int, clear: Mapping[int, float] | None = None) -> int:
        """Ближайшее к узлу место, где опуск идёт мимо лотка СС, а светильник не упирается в стену;
        такого нет — самое просторное."""
        rg = self.s.rg
        p = self.s.p
        gap = max(p.size("mop_light_size_mm")[:2]) / 2 + p.num("mop_lamp_wall_gap_mm")

        def fits(n: int) -> bool:
            wide = clear is None or clear.get(n, 0.0) >= gap
            return wide and self._free(geo.node_xy(rg, n))

        if fits(node):
            return node
        q = geo.node_xy(rg, node)
        k = int(OFF_TRAY_MM // rg.step)
        ring = sorted(
            ((i * rg.step, j * rg.step) for i in range(-k, k + 1) for j in range(-k, k + 1)),
            key=lambda d: (math.hypot(*d), d),
        )
        near = [rg.node(*geo.add(q, d), r_mm=rg.step, comp=cid) for d in ring]
        seen = [n for n in near if n is not None]
        if clear is None:
            return next((n for n in seen if fits(n)), node)
        roomy = max(seen, key=lambda n: clear.get(n, 0.0), default=node)
        return next((n for n in seen if fits(n)), roomy)

    def _free(self, at: Pt) -> bool:
        return not any(t.contains(Point(at)) for t in self.trays)

    # ---------- лестница
    def _stair(self, room: Room) -> None:
        """Лестничная клетка: по светильнику рабочего и аварийного освещения на площадке этажа и на
        промежуточной под ней. Стояки — в торце, где нет дверей, у боковых стен; линии идут вдоль
        этих стен к обоим торцам."""
        s, p, res = self.s, self.s.p, self.res
        box = self._stair_box(room)
        if box is None:
            res.issue("mop_no_place", f"«{room.name}»: светильники не поставлены, места нет")
            return
        mid, along, half, wide = box
        near_wall = p.num("stair_riser_wall_mm")
        inset = min(p.num("stair_lamp_end_mm"), half / 2)
        near, far = inset - half, half - inset  # площадка этажа — у дверей, промежуточная
        low = p.num("stair_lamp_mid_z_mm") - s.z.floor_height / 2
        size = p.size("stair_light_size_mm")
        for a in (False, True):
            net = self.em if a else self.work
            sign = -1.0 if a else 1.0
            across = geo.perp(along)
            edge = sign * (wide - near_wall)
            root = geo.add(geo.add(mid, along, half - near_wall), across, edge)
            layer, tree = layer_of(a), f"stair:{room.comp}:{net.layer}"

            def poly(pts: list[Pt3], item: str, name: str | None, layer: str = net.layer) -> None:
                res.polys.append(Poly(layer, pts, "round", self.od, None, None, item, None, name))

            poly(vertical(root, 0.0, s.z.floor_height), NAME_STAIR, None)
            res.carriers.append(Carrier(net.system, NAME_STAIR, None, s.z.floor_height))
            for k, z in ((near, s.z.slab_bottom), (far, low)):
                corner = geo.add(geo.add(mid, along, k), across, edge)
                at = geo.add(geo.add(mid, along, k), across, sign * wide / 3)
                pts = [root, corner, at]
                name = f"{tree}:{round(z)}"
                poly([(x, y, z) for x, y in pts], self._item(net, "лестница"), name)
                res.trees[name] = (net.layer, root, [at])
                line = geo.plan_len(pts)
                res.lines.append(Line(net.system, net.cable, None, 0.0, line, 0.0, False))
                what = f"Светильник {'аварийный' if a else 'рабочий'} ({room.name})"
                sub = "light_em" if a else "light_mop"
                res.elems.append(ceil_dev(sub, layer, at, z, size, what, None))
                res.counts.append(Count(net.system, NAME_LAMP_EM if a else NAME_LAMP, None))
                room.lamps.append(Lamp(-1, a))
                box_name, box_size = f"{net.jbox} ({room.name})", p.size("jbox_size_mm")
                res.elems.append(
                    ceil_dev("junction_box", layer, root, z, box_size, box_name, None, "box")
                )
                res.counts.append(Count(net.system, net.jbox, None))

    def _stair_box(self, room: Room) -> tuple[Pt, Pt, float, float] | None:
        """Середина маршей, направление вдоль них от дверей, половина длины и половина ширины."""
        rect = flights(self.s.m, room.comp)
        if rect is None:
            return None
        x0, y0, x1, y1 = rect
        along: Pt = (1.0, 0.0) if x1 - x0 >= y1 - y0 else (0.0, 1.0)
        mid: Pt = ((x0 + x1) / 2, (y0 + y1) / 2)
        doors = [w.mid for w, _other in self._doors(room.comp)]
        if sum(geo.dot(geo.sub(q, mid), along) for q in doors) > 0:
            along = (-along[0], -along[1])
        half = (max(x1 - x0, y1 - y0) / 2, min(x1 - x0, y1 - y0) / 2)
        return (mid, along, *half) if half[1] > 3 * self.s.p.num("stair_riser_wall_mm") else None

    # ---------- указатели
    def _signs(self) -> list[Stop]:
        """Указатель — над каждой дверью на пути к лестнице, со стороны, откуда выходят; у зоны
        безопасности МГН и у подписанных пожарных кранов — свои."""
        s, res = self.s, self.res
        out: list[Stop] = []
        for room in self.rooms.values():
            way = room.kind in ESCAPE or room.comp in self.through
            if not way and not any(self._zone_names(room.comp)):
                continue
            for door, other in self._exit_doors(room.comp):
                to = f"«Выход» к «{s.comp_name(other) or 'помещению без названия'}»"
                out += self._sign(door, room.comp, NAME_EXIT, to)
        if self.direction_signs:
            out += self._direction(out)
        self._exit_remarks()
        out += self._zones()
        far = 0
        for w in s.lab.pk:
            got = self._hydrant(w.c)
            out += got
            far += not got
        if not s.lab.pk and self.hydrants:
            res.issue(
                "mop_hydrant_signs_apart",
                "пожарные шкафы даны реестром: аварийный свет у них есть, указатели «ПК» не "
                "поставлены — у них своя линия, она считается отдельно",
            )
        elif not s.lab.pk:
            res.issue(
                "mop_hydrants_not_shown",
                "пожарные краны на листе не подписаны: указатели «ПК» не поставлены, число — по "
                "разделу пожаротушения",
            )
        elif far:
            reach = s.p.num("hydrant_reach_mm") / 1000
            res.issue(
                "mop_hydrant_far",
                f"подписи «ПК» дальше {reach:g} м от МОП, указатели у них не поставлены: {far}",
            )
        return out

    def _exit_remarks(self) -> None:
        """Лестницы и помещения, между которыми на листе нет пути через двери."""
        s, res = self.s, self.res
        if not self.rooms:
            return
        if not self.exits:
            res.issue(
                "mop_stairs_not_found",
                "лестничная клетка на листе не найдена: указатели «Выход» не поставлены",
            )
            return
        shut = [
            s.comp_name(e)
            for e in self.exits
            if self.kinds[e] == "stair" and not any(d.get(e) == 1 for d in self.to_exit.values())
        ]
        if shut:
            res.issue(
                "mop_stair_no_door",
                f"дверь к лестнице на листе не найдена, указателей к ней нет: {', '.join(shut)}",
            )
        lost = [
            r.name for r in self.rooms.values() if r.kind in ESCAPE and r.comp not in self.to_exit
        ]
        if lost:
            res.issue(
                "mop_exit_not_found",
                f"пути через двери к лестнице нет, указатели «Выход» не поставлены: "
                f"{', '.join(lost)}",
            )

    def _zone_names(self, comp: int) -> list[bool]:
        """По каждому названию контура: зона безопасности МГН или нет."""
        zone = re.compile(self.s.p.text("mop_zone_regex"), re.IGNORECASE)
        return [bool(zone.search(r.name)) for r in self.s.rooms_of(comp) if r.name]

    def _zones(self) -> list[Stop]:
        """Указатель зоны безопасности МГН — над входом в неё, снаружи."""
        res = self.res
        out: list[Stop] = []
        for room in self.rooms.values():
            zones = self._zone_names(room.comp)
            if not any(zones):
                continue
            into = [
                (w, o)
                for w, o in self._doors(room.comp)
                if o in self.rooms and self.kinds[o] != "stair"
            ]
            if not all(zones) or not into:
                why = "вход в неё с листа не виден" if all(zones) else "слита с другим помещением"
                res.issue(
                    "mop_zone_no_sign",
                    f"зона безопасности МГН {why}, указатель не поставлен: «{room.name}»",
                )
                continue
            # над каждым входом, начиная с самого дальнего от лестницы (v0.6; раньше — над одним)
            for door, outside in sorted(into, key=lambda q: (-self._way_out(q[1]), q[1])):
                out += self._sign(door, outside, NAME_ZONE, NAME_ZONE, 1.0)
        return out

    def _direction(self, have: Sequence[Stop]) -> list[Stop]:
        """Указатель направления эвакуации — один на этаж, у поворота коридора, самого далёкого от
        остальных указателей; поворотов нет — в самой далёкой от них точке коридора."""
        s, p, res = self.s, self.s.p, self.res
        halls = [r for r in self.rooms.values() if r.kind == "corridor"]

        def away(q: Pt) -> float:
            return min((geo.dist(q, h.xy) for h in have), default=0.0)

        places = [q for r in halls for q in self._axis(r.comp).turns]
        if not places and halls:
            comps = {r.comp for r in halls}
            nodes = [n for n in range(len(s.node_comp)) if int(s.node_comp[n]) in comps]
            places = [max((geo.node_xy(s.rg, n) for n in nodes), key=lambda q: (away(q), q))]
        node = None
        if places:
            at = max(places, key=lambda q: (away(q), q))
            node = s.rg_em.node(*at, r_mm=600.0, only_mop=True)
        if node is None:
            res.issue(
                "mop_no_direction_sign", "указатель направления эвакуации: места в коридоре нет"
            )
            return []
        q = geo.node_xy(s.rg_em, node)
        size, z = p.size("exit_sign_size_mm"), p.num("exit_sign_z_mm")
        res.elems.append(ceil_dev("exit_sign", LAYER_EM, q, z, size, NAME_ARROW, None))
        res.counts.append(Count(SYS_EM, NAME_ARROW, None))
        return [Stop(node, q, z, SIGNS)]

    def _sign(self, d: Way, comp: int, item: str, name: str, side: float = 0.0) -> list[Stop]:
        """Указатель над дверью внутри помещения comp; side — сдвиг вдоль стены в ширинах знака."""
        s, p, res = self.s, self.s.p, self.res
        n = self._inward(d, comp)
        if n is None:
            return []
        start = geo.add(d.mid, n, 600.0)
        face = geo.face_along(s.m, comp, start, (-n[0], -n[1]), 900.0)
        if face is None:
            face = geo.add(d.mid, n, 60.0)
        size, z = p.size("exit_sign_size_mm"), p.num("exit_sign_z_mm")
        face = geo.add(face, geo.perp(n), side * size[0] * 1.1)
        moved = (geo.add(face, geo.perp(n), k * OFF_TRAY_MM / 2) for k in (0.0, 1.0, -1.0, 2.0))
        face = next((q for q in moved if self._free(q)), face)  # опуск — мимо лотка СС
        node = s.rg_em.node(*geo.add(face, n, 150.0), r_mm=500.0, comp=comp)
        res.elems.append(wall_dev("exit_sign", LAYER_EM, face, n, z, size, name, None))
        res.counts.append(Count(SYS_EM, item, None))
        if node is None:
            res.issue("mop_sign_unreached", f"{name}: линия не подведена")
            return []
        return [Stop(node, face, z, SIGNS)]

    def _hydrant(self, at: Pt) -> list[Stop]:
        s, p, res = self.s, self.s.p, self.res
        node = s.rg_em.node(*at, r_mm=p.num("hydrant_reach_mm"), only_mop=True)
        if node is None:
            return []
        q = geo.node_xy(s.rg_em, node)
        size, z = p.size("exit_sign_size_mm"), p.num("exit_sign_z_mm")
        res.elems.append(ceil_dev("exit_sign", LAYER_EM, q, z, size, NAME_HYDRANT, None))
        res.counts.append(Count(SYS_EM, NAME_HYDRANT, None))
        return [Stop(node, q, z, SIGNS)]

    # ---------- трассы
    def _item(self, net: Net, group: str) -> str:
        """Изделие с названием группы: «коридор 12» — без номера помещения."""
        return f"{net.cable} в {self.s.p.text('conduit_p16')}, {re.sub(r' [0-9]+$', '', group)}"

    def _route(self, net: Net, stops: Sequence[Stop]) -> None:
        s, res = self.s, self.res
        if not stops:
            return
        forest = s.tree(net.rg, list(net.roots), {q.node for q in stops}, s.mop_only())
        groups: dict[tuple[int, str], list[tuple[float, Stop, list[int]]]] = {}
        lost: list[str] = []
        for q in stops:
            path = node_path(forest, q.node)
            if not path:
                lost.append(s.comp_name(int(s.node_comp[q.node])) or "без названия")
                continue
            group = self._by_path(q.group, path)
            groups.setdefault((path[0], group), []).append((forest[q.node], q, path))
        if lost:
            res.issue(
                "mop_light_unreached",
                f"{net.system.split(': ')[1]}: не подведена линия — {', '.join(sorted(set(lost)))}",
            )
        for (root, group), got in sorted(groups.items()):
            self._group_tree(net, root, group, sorted(got, key=lambda t: (t[0], t[1].node)))

    def _by_path(self, group: str, path: Sequence[int]) -> str:
        """Коридор и тамбур, куда линия идёт через другой коридор, — в группе того коридора."""
        if not group.startswith("коридор"):
            return group
        for n in path:
            room = self.rooms.get(int(self.s.node_comp[n]))
            if room is not None and room.kind == "corridor":
                return f"коридор {room.comp}"
        return group

    def _group_tree(
        self, net: Net, root: int, group: str, got: Sequence[tuple[float, Stop, list[int]]]
    ) -> None:
        p, res = self.s.p, self.res
        gt = geo.GridTree(root)
        for _c, _q, path in got:
            gt.add(path)
        tree = f"{net.layer}:{group}:{root}"
        item = self._item(net, group)
        polys, line = chains_to_polys(
            net.rg, gt.tails, self.tol, net.z, net.layer, self.od, item, None, tree
        )
        at = geo.node_xy(net.rg, root)
        box = min(p.num("mop_box_z_mm"), net.z)

        def poly(pts: list[tuple[float, float, float]], name: str | None = None) -> None:
            res.polys.append(Poly(net.layer, pts, "round", self.od, None, None, item, None, name))

        poly(vertical(at, box, net.z), tree)
        res.polys.extend(polys)
        drop = 0.0
        for _c, q, _path in got:
            end = geo.node_xy(net.rg, q.node)
            side = geo.dist(end, q.xy)
            if side > 1.0:  # прибор на стене: от узла трассы к стене и вниз
                poly([(*end, net.z), (*q.xy, net.z)], tree)
            poly(vertical(q.xy, min(net.z, q.z), max(net.z, q.z)))
            drop += abs(net.z - q.z) + side
        res.lines.append(Line(net.system, net.cable, None, net.z - box, line, drop))
        ends = [q.node for _c, q, _path in got]
        merge = p.num("jbox_merge_mm")
        for b in junctions(net.rg, gt.tails, root, ends, merge):
            res.elems.append(
                ceil_dev(
                    "junction_box",
                    layer_of(net.em),
                    geo.node_xy(net.rg, b),
                    net.z,
                    p.size("jbox_size_mm"),
                    net.jbox,
                    None,
                    "box",
                )
            )
            res.counts.append(Count(net.system, net.jbox, None))
        res.trees[tree] = (net.layer, at, [q.xy for _c, q, _path in got])


def flights(m: Model, comp: int) -> tuple[float, float, float, float] | None:
    """Прямоугольник маршей внутри лестничной клетки: полоса, где помещение длиннее всего. Проход к
    двери в сторону и места за пилястрами в неё не входят."""
    ys, xs = np.nonzero(m.lab == comp)
    if len(ys) == 0:
        return None
    y0, x0 = int(ys.min()), int(xs.min())
    mask = _without_railing(
        m.lab[y0 : int(ys.max()) + 1, x0 : int(xs.max()) + 1] == comp,
        round(FREE_STANDING_MM / m.gr.step),
    )
    best: tuple[int, bool, list[tuple[int, int]]] | None = None
    for turned, rows in ((False, mask), (True, mask.T)):
        runs = [_longest_run(r) for r in rows.tolist()]
        top = max(n for n, _at in runs)
        if best is None or top > best[0]:
            best = (top, turned, runs)
    if best is None or best[0] == 0:
        return None
    top, turned, runs = best
    lo = hi = next(i for i, (n, _at) in enumerate(runs) if n == top)
    while lo > 0 and runs[lo - 1][0] >= FLIGHT_SHARE * top:
        lo -= 1
    while hi + 1 < len(runs) and runs[hi + 1][0] >= FLIGHT_SHARE * top:
        hi += 1
    a = max(at for _n, at in runs[lo : hi + 1])
    b = min(at + n for n, at in runs[lo : hi + 1])
    u0, v0, u1, v1 = (lo, a, hi + 1, b) if turned else (a, lo, b, hi + 1)
    k = m.gr.step
    return (x0 + u0) * k, (y0 + v0) * k, (x0 + u1) * k, (y0 + v1) * k


def _without_railing(mask: np.ndarray, thick: int) -> np.ndarray:
    """Помещение вместе с тонкими предметами, которые стоят внутри него и стен не касаются:
    ограждение и стойки маршей на плане похожи на стены. Пилястра касается стены и остаётся."""
    out = np.pad(mask, 1)
    lab, n = label(~out)
    outside = int(lab[0, 0])
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if i != outside and min(int(np.ptp(ys)), int(np.ptp(xs))) < thick:
            out[ys, xs] = True
    return out[1:-1, 1:-1]


def _longest_run(row: Sequence[bool]) -> tuple[int, int]:
    """Самый длинный сплошной отрезок: длина и начало."""
    best, start = (0, 0), 0
    for i, v in enumerate([*row, False]):
        if v:
            continue
        if i - start > best[0]:
            best = (i - start, start)
        start = i + 1
    return best


def layer_of(em: bool) -> str:
    return LAYER_EM if em else "E-EO-DEV"


def emergency(
    lamps: Sequence[Pt],
    exits: Sequence[Pt],
    turns: Sequence[Pt],
    share: float,
    hydrants: Sequence[Pt] = (),
    reach: float = 0.0,
) -> set[int]:
    """Какие светильники помещения аварийные: ближний к каждому выходу; у поворотов — пока
    аварийных не больше половины; затем самые далёкие от выбранных, пока не наберётся доля share;
    в конце — ближний к пожарному шкафу и к повороту, если аварийного в пределах reach у них нет."""
    n = len(lamps)
    out: list[int] = []

    def nearest(q: Pt) -> int:
        return min(range(n), key=lambda k: (geo.dist(lamps[k], q), k))

    if not n:
        return set()
    out += dict.fromkeys(nearest(q) for q in exits)
    for q in turns:
        if len(out) < n // 2 and nearest(q) not in out:
            out.append(nearest(q))
    want = min(n - 1, max(1, math.ceil(n * share - 1e-6)))
    while len(out) < want:
        left = [i for i in range(n) if i not in out]
        if not out:
            out.append(left[len(left) // 2])
            continue
        out.append(max(left, key=lambda i: (min(geo.dist(lamps[i], lamps[j]) for j in out), -i)))
    for q in hydrants:
        if all(geo.dist(lamps[i], q) > reach for i in out):
            out.append(nearest(q))
    for q in turns if reach else ():
        k = nearest(q)
        if all(geo.dist(lamps[i], q) > reach for i in out) and geo.dist(lamps[k], q) <= reach:
            out.append(k)
    return set(out)


def _spare(lamps: Sequence[Pt], em: set[int], hydrants: Sequence[Pt], reach: float) -> int:
    """Аварийный, без которого пожарные шкафы остаются освещены; такого нет — последний."""
    free = [
        i
        for i in em
        if all(any(geo.dist(lamps[j], q) <= reach for j in em - {i}) for q in hydrants)
    ]
    return max(free or em)


def _middle(pts: Sequence[Pt]) -> Pt:
    return (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts))


def _farthest(dist: Mapping[int, float]) -> int:
    return max(dist, key=lambda k: (dist[k], -k))


def _dijkstra(
    rg: RouteGrid, cost: Mapping[int, float], sources: Sequence[int]
) -> tuple[dict[int, float], dict[int, int]]:
    """Кратчайшие пути по узлам помещения: 4 соседа, цена клетки — cost."""
    dist: dict[int, float] = dict.fromkeys(sources, 0.0)
    pred: dict[int, int] = {}
    heap = [(0.0, n) for n in sources]
    heapq.heapify(heap)
    half = rg.step * 0.5
    while heap:
        d, n = heapq.heappop(heap)
        if d > dist.get(n, math.inf):
            continue
        for k in range(4):
            nb = rg.nbr[k][n]
            if nb not in cost:
                continue
            nd = d + half * (cost[n] + cost[nb])
            if nd < dist.get(nb, math.inf):
                dist[nb] = nd
                pred[nb] = n
                heapq.heappush(heap, (nd, nb))
    return dist, pred


def _spread(
    rg: RouteGrid, room: Collection[int], dist: Mapping[int, float], sources: Sequence[int]
) -> dict[int, float]:
    """Расстояние по полу до ветвей оси, мм: 8 соседей, без цены клеток. dist — до прежних ветвей,
    sources — узлы новой."""
    out = {**dist, **dict.fromkeys(sources, 0.0)}
    heap = [(0.0, n) for n in sources]
    heapq.heapify(heap)
    while heap:
        d, n = heapq.heappop(heap)
        if d > out[n]:
            continue
        for k in range(4):
            side, turned = rg.nbr[k][n], rg.nbr[(k + 1) % 4][n]
            if side not in room:
                continue
            near = [(side, rg.step)]
            if turned in room:  # наискось — только когда обе клетки по сторонам свободны
                near.append((rg.nbr[k][turned], rg.step * math.sqrt(2)))
            for nb, way in near:
                if nb in room and d + way < out.get(nb, math.inf):
                    out[nb] = d + way
                    heapq.heappush(heap, (d + way, nb))
    return out


def _bends(
    rg: RouteGrid, axis: Sequence[int], clear: Mapping[int, float], least: float
) -> list[Pt]:
    """Повороты оси: направление до точки и после неё, на ширину помещения в каждую сторону,
    расходится больше чем на least градусов."""
    pts = [geo.node_xy(rg, n) for n in axis]
    out: list[Pt] = []
    run: list[tuple[float, int]] = []
    for i, n in enumerate(axis):
        arm = max(TURN_ARM_MM, 2 * clear[n])
        k = round(arm / rg.step)
        u = geo.sub(pts[i], pts[max(0, i - k)])
        v = geo.sub(pts[min(len(pts) - 1, i + k)], pts[i])
        size = math.hypot(*u), math.hypot(*v)
        turn = 0.0
        if min(size) >= arm / 2:
            turn = math.degrees(math.acos(max(-1.0, min(1.0, geo.dot(u, v) / (size[0] * size[1])))))
        if turn > least:
            run.append((turn, -i))
        elif run:
            out.append(pts[-max(run)[1]])
            run = []
    return out


def _core(rg: RouteGrid, axis: Sequence[int], clear: Mapping[int, float]) -> list[int]:
    """Ось без заходов в углы торцов; короткое помещение — одно самое просторное место."""
    lo, hi = _hook(rg, axis, clear), len(axis) - _hook(rg, axis[::-1], clear)
    if (hi - lo) * rg.step >= TURN_ARM_MM:
        return list(axis[lo:hi])
    return [max(axis, key=lambda n: (clear[n], -n))]


def _hook(rg: RouteGrid, axis: Sequence[int], clear: Mapping[int, float]) -> int:
    """Узлов в начале оси, где она идёт из угла к середине помещения."""
    for i, n in enumerate(axis):
        ahead = max(10, math.ceil(2 * clear[n] / rg.step))
        if clear[n] >= max(clear[q] for q in axis[i : i + ahead + 1]):
            return i
    return len(axis)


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
