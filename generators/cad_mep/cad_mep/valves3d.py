"""Арматура routes3d.v2 (`type = "valve"`): краны, узлы учёта, ВПВ/АУП, ОЗК и клапаны дымоудаления.

Чистые функции над полилиниями v2 (целые мм вида DXF, Z от чистого пола). Все расстояния и размеры —
параметры params/v1.json (valve_from_riser_mm, apt_inlet_valve_step_mm, fire_damper_length_mm).

Где что ставится:
- В1/Т3/Т4: шаровой кран на каждой подводке от стояка (kind = leadin), valve_from_riser_mm от оси;
- ввод в квартиру В1 и Т3 (не Т4): от точки ввода по ходу воды кран, фильтр, редуктор, счётчик,
  обратный клапан. Ввод — вертикаль квартиры (два узла в одной точке плана, kind = route, apt задан;
  aptwater: от z_entry до z_apt); цепочка идёт по первому горизонтальному участку квартиры на той же
  отметке, чей конец ближе всего к вертикали;
- отопление Т1/Т2: первая линия каждого слоя квартиры (подводка от шкафа, нет подводки — луч от
  коллектора): Т1 — кран, фильтр, теплосчётчик; Т2 — кран, балансировочный клапан;
- ВПВ: кран ПК на каждом конце ветки (лист дерева), отступ apt_inlet_valve_step_mm внутрь;
- АУП: задвижка и сигнализатор потока на подводке от стояка (kind = leadin);
- вентиляция: ОЗК (fire_damper) на каждом пересечении полилинии M-OV-* с контуром шахты, снаружи
  вплотную к контуру;
- дымоудаление: клапаны ДУ/КДУ/подпора ДП, которые движок ставит на стояках (NodeMark valve_nz) —
  smoke_damper в их позициях.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from shapely import get_parts
from shapely.affinity import translate
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from cad_mep import fittings3d
from cad_mep.geom3d import chain_offsets, horizontal_length, plan_profile, point_along, unit_axis
from cad_mep.layers import SYSTEM_OF_LAYER
from cad_mep.levels import Levels
from cad_mep.params import Params
from cad_mep.result import Result
from cad_mep.routes3d_types import Element, IPt3, RoutePolyline

TOL_MM = fittings3d.TOL_MM

WATER_RISER_LAYERS = ("M-VK-V1", "M-VK-T3", "M-VK-T4")
INLET_LAYERS = ("M-VK-V1", "M-VK-T3")
INLET_CHAIN = ("ball_valve", "filter", "pressure_reducer", "water_meter", "check_valve")
HEAT_CHAINS: dict[str, tuple[str, ...]] = {
    "M-OV-T1": ("ball_valve", "filter", "heat_meter"),
    "M-OV-T2": ("ball_valve", "balancing_valve"),
}
VPV_LAYER = "M-PT-VPV"
AUP_LAYER = "M-PT-AUP"
AUP_CHAIN = ("gate_valve", "flow_switch")
VENT_SYSTEM = "vent"
SMOKE_SYSTEM = "smoke"


def _valve(
    subtype: str,
    p: RoutePolyline,
    pos: IPt3,
    axis: IPt3,
    length_mm: int | None = None,
) -> Element:
    rect = p.shape == "rect"
    return Element(
        "valve",
        subtype,
        p.layer,
        pos,
        axis,
        None if rect else p.dn_mm,
        p.w_mm if rect else None,
        p.h_mm if rect else None,
        length_mm,
        None,
        p.apt,
    )


def _chain(
    p: RoutePolyline, pts: Sequence[IPt3], subtypes: Sequence[str], step: float
) -> list[Element]:
    """Арматура подряд вдоль pts от первой точки; участок короче цепочки — шаг сжимается."""
    length = horizontal_length(pts)
    if length <= 0:
        return []
    out: list[Element] = []
    for subtype, dist in zip(subtypes, chain_offsets(length, len(subtypes), step), strict=True):
        hit = point_along(pts, dist)
        if hit is not None:
            out.append(_valve(subtype, p, hit[0], hit[1]))
    return out


def _riser_branches(polys: Sequence[RoutePolyline], params: Params) -> list[Element]:
    """Шаровой кран на подводке В1/Т3/Т4 от стояка."""
    dist = params.num("valve_from_riser_mm")
    out: list[Element] = []
    for p in polys:
        if p.kind == "leadin" and p.layer in WATER_RISER_LAYERS:
            out += _chain(p, p.pts, ("ball_valve",), dist)
    return out


def _is_entry_vertical(p: RoutePolyline) -> bool:
    return (
        len(p.pts) == 2
        and p.pts[0][:2] == p.pts[1][:2]
        and p.pts[0][2] != p.pts[1][2]
        and p.kind == "route"
    )


def _inlet_chains(polys: Sequence[RoutePolyline], step: float) -> list[Element]:
    """Цепочка арматуры на вводе В1/Т3 в квартиру: по ходу воды от вертикали ввода."""
    groups: dict[tuple[str, str], list[RoutePolyline]] = defaultdict(list)
    for p in polys:
        if p.layer in INLET_LAYERS and p.apt is not None and p.kind == "route":
            groups[(p.layer, p.apt)].append(p)
    out: list[Element] = []
    for key in sorted(groups):
        group = groups[key]
        for entry in (p for p in group if _is_entry_vertical(p)):
            top = entry.pts[-1]  # вертикаль идёт от z_entry к z_apt: последняя точка — квартира
            best: tuple[float, float, int, bool] | None = None
            for i, p in enumerate(group):
                if p is entry or horizontal_length(p.pts) <= 0:
                    continue
                if any(abs(q[2] - top[2]) > TOL_MM for q in p.pts):
                    continue  # отводы к приборам с подъёмом/спуском — не магистраль ввода
                for at_end in (False, True):
                    q = p.pts[-1] if at_end else p.pts[0]
                    d = math.hypot(q[0] - top[0], q[1] - top[1])
                    cand = (d, -horizontal_length(p.pts), i, at_end)
                    if best is None or cand[:3] < best[:3]:
                        best = cand
            if best is None:
                continue
            p = group[best[2]]
            pts = p.pts[::-1] if best[3] else p.pts
            out += _chain(p, pts, INLET_CHAIN, step)
    return out


def _heating_nodes(polys: Sequence[RoutePolyline], step: float) -> list[Element]:
    """Узел отопления на начале ответвления к квартире: первая линия слоя Т1/Т2 каждой квартиры."""
    seen: set[tuple[str, str]] = set()
    out: list[Element] = []
    for p in polys:
        if p.layer not in HEAT_CHAINS or p.apt is None or p.kind != "route":
            continue
        if (p.layer, p.apt) in seen:
            continue
        seen.add((p.layer, p.apt))
        out += _chain(p, p.pts, HEAT_CHAINS[p.layer], step)
    return out


def _near(a: IPt3, b: IPt3) -> bool:
    return math.dist(a, b) <= TOL_MM


def _vpv_pk_valves(polys: Sequence[RoutePolyline], step: float) -> list[Element]:
    """Кран ПК на каждом конце ветки ВПВ (лист дерева): отступ step внутрь от конца."""
    vpv = [p for p in polys if p.layer == VPV_LAYER]
    out: list[Element] = []
    for k, p in enumerate(vpv):
        if p.kind != "route" or horizontal_length(p.pts) <= 0:
            continue
        for at_end in (False, True):
            end = p.pts[-1] if at_end else p.pts[0]
            if any(_near(end, q) for j, o in enumerate(vpv) if j != k for q in o.pts):
                continue  # конец в узле дерева: ветка продолжается, это не лист
            pts = p.pts[::-1] if at_end else p.pts  # шаг считается от конца ветки
            length = horizontal_length(pts)
            dist = chain_offsets(length, 1, step)[0]
            hit = point_along(pts, dist)
            if hit is None:
                continue
            pos, axis = hit
            if at_end:  # ось — по ходу самой полилинии
                axis = (-axis[0], -axis[1], -axis[2])
            out.append(_valve("pk_valve", p, pos, axis))
    return out


def _aup_nodes(polys: Sequence[RoutePolyline], step: float) -> list[Element]:
    """Задвижка и сигнализатор потока на подводке АУП от стояка."""
    out: list[Element] = []
    for p in polys:
        if p.layer == AUP_LAYER and p.kind == "leadin":
            out += _chain(p, p.pts, AUP_CHAIN, step)
    return out


# ---------- ОЗК на подключении воздуховода к шахте
def _fire_dampers(
    polys: Sequence[RoutePolyline], contours: Sequence[BaseGeometry], length: float
) -> list[Element]:
    half = length / 2
    out: list[Element] = []
    for p in polys:
        if SYSTEM_OF_LAYER.get(p.layer) != VENT_SYSTEM or p.kind == "riser":
            continue
        profile = plan_profile(p.pts)
        if profile is None:
            continue
        line = profile.line
        for contour in contours:
            if not line.intersects(contour):
                continue
            for hit in get_parts(line.intersection(contour.boundary)):
                if not isinstance(hit, Point):
                    continue
                s = line.project(hit)
                outside = [
                    s2
                    for s2 in (s + half, s - half)
                    if 0.0 <= s2 <= line.length and not contour.covers(line.interpolate(s2))
                ]
                if len(outside) != 1:  # обе стороны снаружи — касание вскользь, не подключение
                    continue
                pos = profile.at(outside[0])
                axis = unit_axis(profile.at(s), pos)
                out.append(_valve("fire_damper", p, pos, axis, round(length)))
    return out


# ---------- клапаны ДУ/ДП на стояках дымоудаления
def _smoke_dampers(
    res: Result,
    polys: Sequence[RoutePolyline],
    shift: tuple[float, float],
    floor_mm: float,
) -> list[Element]:
    risers = [
        p
        for p in polys
        if p.kind == "riser" and SYSTEM_OF_LAYER.get(p.layer) == SMOKE_SYSTEM and p.pts
    ]
    out: list[Element] = []
    for n in res.nodes:
        if n.kind != "valve_nz" or n.system != SMOKE_SYSTEM:
            continue
        pos = (round(n.xy[0] + shift[0]), round(n.xy[1] + shift[1]), round(n.z - floor_mm))
        stack = next(
            (r for r in risers if math.hypot(r.pts[0][0] - pos[0], r.pts[0][1] - pos[1]) <= TOL_MM),
            None,
        )
        if stack is None:
            continue
        out.append(_valve("smoke_damper", stack, pos, (0, 0, 1000)))
    return out


def build_valves(
    res: Result,
    polylines: Sequence[RoutePolyline],
    shift: tuple[float, float],
    levels: Levels,
    params: Params,
    shaft_contours: Sequence[BaseGeometry] = (),
) -> list[Element]:
    """Арматура всех систем; shaft_contours — контуры шахт в локальных мм плана (до сдвига вида)."""
    step = params.num("apt_inlet_valve_step_mm")
    contours = [translate(c, shift[0], shift[1]) for c in shaft_contours]
    out: list[Element] = [
        *_riser_branches(polylines, params),
        *_inlet_chains(polylines, step),
        *_heating_nodes(polylines, step),
        *_vpv_pk_valves(polylines, step),
        *_aup_nodes(polylines, step),
        *_fire_dampers(polylines, contours, params.num("fire_damper_length_mm")),
        *_smoke_dampers(res, polylines, shift, levels.floor_mm),
    ]
    return fittings3d.dedupe(out)
