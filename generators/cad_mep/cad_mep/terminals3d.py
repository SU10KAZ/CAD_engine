"""Оконечные приборы routes3d.v2 (type = terminal): корпуса по узлам планировщика.

Узел (NodeMark) -> подтип по виду узла и классу прибора; размеры и отметки корпуса — параметр
terminal_bodies. Узлы без подтипа в контракте (варочная панель hob, мойка уборочного инвентаря
mop_sink, узлы учёта, коллекторы, клапаны) приборами не выгружаются. Ориентации приборов в данных
нет: корпус по осям вида.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from cad_mep.layers import SAN_LAYERS, SYSTEM_OF_LAYER
from cad_mep.params import Params
from cad_mep.result import NodeMark, Result
from cad_mep.routes3d_types import Element, RoutePolyline

TERMINAL = "terminal"
AXIS_UP = (0, 0, 1000)
# класс прибора планировщика (fixtures.Fixture.cls, NodeMark.label у узла fixture) -> подтип
FIXTURE_SUBTYPE = {
    "wc": "wc",
    "basin": "washbasin",
    "bath": "bath",
    "shower_tray": "shower",
    "kitchen_sink": "kitchen_sink",
    "washer": "washer",
}
# вид узла -> (подтип, слой системы): слой прибора ВК — M-SAN-* по классу, у решёток — по трассе
NODE_TERMINAL = {
    "device": ("convector", "M-OV-T1"),
    "sprinkler": ("sprinkler", "M-PT-AUP"),
    "pk": ("pk_cabinet", "M-PT-VPV"),
    "unit": ("ac_unit", "M-KV-FR"),
    "ac_inlet": ("ac_inlet", "M-KV-FR"),
}
GRILLE_LAYER = {"vent": "M-OV-VZH", "smoke": "M-PD-DU"}  # решётка без трассы рядом
SPRINKLER_DN = "dn"


def _subtype(node: NodeMark, floor_rel_z: float) -> tuple[str, str | None] | None:
    """(подтип, слой или None — искать по трассе) узла; None — узел не прибор."""
    if node.kind == "fixture":
        sub = FIXTURE_SUBTYPE.get(node.label or "")
        return (sub, SAN_LAYERS[node.label or ""]) if sub is not None else None
    if node.kind == "grille":
        return ("grille", None) if node.system in GRILLE_LAYER else None
    hit = NODE_TERMINAL.get(node.kind)
    if hit is None:
        return None
    sub, layer = hit
    if sub == "convector" and floor_rel_z < 0:
        return "convector_floor", layer  # ось отопления в стяжке: внутрипольный конвектор
    return sub, layer


def _grille_layer(
    node: NodeMark,
    at: tuple[float, float],
    trees: dict[str, tuple[STRtree, list[str]]],
) -> str:
    """Слой решётки: слой ближайшей трассы её системы; трассы нет — слой по умолчанию."""
    system = node.system or ""
    found = trees.get(system)
    if found is None:
        return GRILLE_LAYER[system]
    tree, layers = found
    return layers[int(tree.nearest(Point(at)))]


def _trees(polylines: Sequence[RoutePolyline]) -> dict[str, tuple[STRtree, list[str]]]:
    by_system: dict[str, tuple[list[LineString], list[str]]] = {}
    for p in polylines:
        system = SYSTEM_OF_LAYER.get(p.layer)
        if system not in GRILLE_LAYER or p.kind == "riser" or len(p.pts) < 2:
            continue
        geoms, layers = by_system.setdefault(system, ([], []))
        geoms.append(LineString([(q[0], q[1]) for q in p.pts]))
        layers.append(p.layer)
    return {s: (STRtree(g), ly) for s, (g, ly) in by_system.items()}


def _apt_label(res: Result, idx: int | None) -> str | None:
    if idx is None:
        return None
    number = res.per_apt.get(idx, {}).get("number")
    return str(number) if number else str(idx)


def build_terminals(
    res: Result,
    shift: tuple[float, float],
    floor_mm: float,
    ceiling_rel_mm: int,
    params: Params,
    polylines: Sequence[RoutePolyline] = (),
) -> list[Element]:
    """Оконечные приборы по узлам res.nodes; ceiling_rel_mm — потолок от чистого пола (шапка)."""
    bodies = params.nested_num_map("terminal_bodies")
    trees = _trees(polylines)
    out: list[Element] = []
    for node in res.nodes:
        hit = _subtype(node, node.z - floor_mm)
        if hit is None:
            continue
        sub, layer = hit
        body = bodies.get(sub)
        if body is None:
            continue
        x, y = round(node.xy[0] + shift[0]), round(node.xy[1] + shift[1])
        if layer is None:
            layer = _grille_layer(node, (x, y), trees)
        z = (
            ceiling_rel_mm - body["z_below_ceiling"]
            if "z_below_ceiling" in body
            else body["z_center"]
        )
        apt = _apt_label(res, node.apt)
        pos = (x, y, round(z))
        if sub == "sprinkler":  # цилиндр Ø dn, высота h
            out.append(
                Element(
                    TERMINAL,
                    sub,
                    layer,
                    pos,
                    AXIS_UP,
                    dn_mm=round(body[SPRINKLER_DN]),
                    h_mm=round(body["h"]),
                    apt=apt,
                )
            )
            continue
        if sub in ("convector", "convector_floor") and len(node.axis) >= 2 and node.length_mm:
            out.append(_convector(node, body, shift, round(z), layer, apt))
            continue
        out.append(
            Element(
                TERMINAL,
                "convector" if sub == "convector_floor" else sub,
                layer,
                pos,
                AXIS_UP,
                w_mm=round(body["w"]),
                h_mm=round(body["h"]),
                length_mm=round(body["length"]),
                apt=apt,
            )
        )
    return out


def _convector(
    node: NodeMark,
    body: dict[str, float],
    shift: tuple[float, float],
    z: int,
    layer: str,
    apt: str | None,
) -> Element:
    """Прибор отопления по оси (v16): центр — середина оси, длина — по оси, вдоль окна.

    Корпус в контракте — коробка по осям вида (w вдоль X, length вдоль Y): длина прибора идёт в
    w или length по преобладающему направлению оси, глубина корпуса — в другое. axis — единичный
    горизонтальный вектор вдоль прибора ×1000.
    """
    line = LineString(node.axis)
    mid = line.interpolate(0.5, normalized=True)
    (ax, ay), (bx, by) = node.axis[0], node.axis[-1]
    dx, dy = bx - ax, by - ay
    norm = math.hypot(dx, dy) or 1.0
    if abs(dx) < abs(dy) or (abs(dx) == abs(dy) and dy < 0):
        dx, dy = (dx, dy) if dy > 0 else (-dx, -dy)
    elif dx < 0:
        dx, dy = -dx, -dy
    length = round(node.length_mm or line.length)
    depth = round(body["w"])
    along_x = abs(dx) >= abs(dy)
    return Element(
        TERMINAL,
        "convector",
        layer,
        (round(mid.x + shift[0]), round(mid.y + shift[1]), z),
        (round(dx / norm * 1000), round(dy / norm * 1000), 0),
        w_mm=length if along_x else depth,
        h_mm=round(body["h"]),
        length_mm=depth if along_x else length,
        apt=apt,
    )
