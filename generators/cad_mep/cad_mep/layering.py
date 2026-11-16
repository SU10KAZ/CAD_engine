"""Приоритет сетей в запотолочном пространстве МОП (v16.6, решение владельца 2026-11-16).

Параметр ceiling_layer_order — группы слоёв сверху вниз (от плиты к потолку): вентиляция и ДП,
вода, пожарка, фреон. Где сети разных групп накладываются в плане на одной высоте, сеть из группы
ниже по списку уходит «уткой» под сеть выше с зазором gap_vertical_mm в свету. Внутри группы
ничего не трогается: короба между собой решают dip_crossings и tier_side_by_side.

Группы обрабатываются сверху вниз; габариты группы k — линии групп 1…k−1 уже с их утками.
Любой опущенный участок сетей МОП (утки этого модуля, утки коробов между собой и фреона под
коробом), чей низ ниже потолка коридора с запасом, — замечание layer_dip_below_ceiling: утку всё
равно строим, видимое замечание лучше пересечения. Нехватку на своей отметке линии ловят проверки
levels (ceiling_space_insufficient, duct_below_ceiling) — здесь она не дублируется.

Фреон (M-KV-FR) идёт по МОП от ниши, но все его линии записаны с номером квартиры — он участвует
наравне с линиями МОП. Узлы воды и пожарки (счётчики, оросители, СПЖ, ПК) после уток переносятся
на отметку трубы под ними.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING

from shapely.geometry import LineString, Point, Polygon

from cad_mep import ductlanes
from cad_mep.ductlanes import DUCT_LAYERS
from cad_mep.layers import SYSTEM_OF_LAYER
from cad_mep.result import Line3D

if TYPE_CHECKING:
    from cad_mep.systems import Planner

_SYSTEM_NAME = {
    "M-OV": "вентиляция и ДП",
    "M-PD": "вентиляция и ДП",
    "M-VK": "вода",
    "M-PT": "пожарка",
    "M-KV": "фреон",
}


def group_name(layers: tuple[str, ...]) -> str:
    """Название группы слоёв по системам, из которых она состоит."""
    names: list[str] = []
    for layer in layers:
        n = _SYSTEM_NAME.get(layer[:4], layer)
        if n not in names:
            names.append(n)
    return " и ".join(names) if names else "—"


FR = "M-KV-FR"
# подводка клапана ДУ и КДУ по замыслу идёт под потолком: её «ниже потолка» не нехватка места
NO_CEILING_CHECK = ("M-PD-DU", "M-PD-KDU")


def _in_mop(ln: Line3D) -> bool:
    """Линия, которую можно опускать: коридорная либо фреон (он с номером квартиры)."""
    return ln.kind != "riser" and (ln.apt is None or ln.layer == FR)


def _home(pl: Planner, ln: Line3D) -> float:
    """Своя отметка линии: ярус воды и пожарки, ось фреона; у прочих — высшая из горизонталей."""
    lv = pl.levels
    if ln.layer.startswith("M-VK-"):
        return lv.tier1_mm
    if ln.layer.startswith("M-PT-"):
        return lv.tier2_mm
    if ln.layer == FR:
        return lv.slab_bottom_mm - pl.p.num("ac_axis_below_slab_mm")
    flat = [p[2] for p, q in pairwise(ln.pts) if abs(p[2] - q[2]) <= 1.0]
    return max(flat, default=0.0)


def _follow_nodes(pl: Planner) -> None:
    """Узлы на домашней отметке переезжают на отметку трубы, опущенной уткой, под ними."""
    lv = pl.levels
    homes = (lv.tier1_mm, lv.tier2_mm, lv.slab_bottom_mm - pl.p.num("ac_axis_below_slab_mm"))
    for node in pl.res.nodes:
        if node.system is None or not any(abs(node.z - h) <= 1.0 for h in homes):
            continue
        here = Point(node.xy)
        zs: list[float] = []
        for ln in pl.res.lines:
            if ln.kind == "riser" or SYSTEM_OF_LAYER.get(ln.layer) != node.system:
                continue
            for a, b in pairwise(ln.pts):
                if abs(a[2] - b[2]) > 1.0 or math.hypot(a[0] - b[0], a[1] - b[1]) < 1.0:
                    continue
                if LineString([a[:2], b[:2]]).distance(here) <= 1.0:
                    zs.append(a[2])
        if zs and not any(abs(node.z - z) <= 1.0 for z in zs):
            node.z = zs[0]


def resolve(pl: Planner) -> int:
    """Утки сетей МОП по приоритету групп; возвращает число уток."""
    groups = pl.p.text_groups("ceiling_layer_order")
    gap = pl.p.num("gap_vertical_mm")
    limit = pl.levels.ceiling_mm + pl.levels.ceiling_clear_mm
    names = [group_name(g) for g in groups]
    pairs: dict[tuple[int, int], int] = {}  # (группа утки, группа короба) -> число уток
    worst: dict[int, float] = {}  # группа -> худшая нехватка высоты до потолка с запасом, мм
    below: dict[int, int] = {}  # группа -> число горизонтальных участков ниже потолка
    total = 0
    for k in range(1, len(groups)):
        boxes: list[tuple[Polygon, float, float]] = []
        owner: list[int] = []
        for j in range(k):
            for ln in pl.res.lines:
                if ln.layer not in groups[j] or ln.kind == "riser":
                    continue
                if ln.layer in DUCT_LAYERS:
                    got = ductlanes.line_boxes(ln, pl.p)
                elif ln.apt is None:
                    got = ductlanes.line_boxes(ln, pl.p, skip_end_verticals=True)
                else:
                    continue  # трубы внутри квартиры — не запотолочное пространство МОП
                boxes += got
                owner += [j] * len(got)
        if not boxes:
            continue
        lines = [ln for ln in pl.res.lines if ln.layer in groups[k] and _in_mop(ln)]
        for dip in ductlanes.dip_pipes(pl, lines, gap, boxes):
            total += 1
            for j in sorted({owner[i] for i in dip.hits}):
                key = (k, j)
                pairs[key] = pairs.get(key, 0) + 1
    _follow_nodes(pl)
    # Ниже потолка — любой опущенный горизонтальный участок сетей МОП, а не только утки этого
    # модуля: утки коробов между собой (dip_crossings, tier_side_by_side) и фреона под коробом
    # (aircond) тоже.
    for g, layers in enumerate(groups):
        for ln in pl.res.lines:
            if ln.layer not in layers or ln.layer in NO_CEILING_CHECK or not _in_mop(ln):
                continue
            half_h = ductlanes.lane_extent(ln, pl.p)[1]
            home = _home(pl, ln)
            for p, q in pairwise(ln.pts):
                if abs(p[2] - q[2]) > 1.0 or p[2] >= home - 1.0:
                    continue  # вертикаль утки или участок на своей отметке
                lack = limit - (p[2] - half_h)
                if lack > 0:
                    below[g] = below.get(g, 0) + 1
                    worst[g] = max(worst.get(g, 0.0), lack)
    if pairs:
        text = "; ".join(f"{names[k]} под {names[j]} — {n}" for (k, j), n in sorted(pairs.items()))
        pl.issue(
            "layer_dips",
            f"справка: сети МОП пересекаются в плане — по приоритету слоёв сеть ниже по списку "
            f"проходит «уткой» под сетью выше с зазором {gap:.0f} мм в свету: {text} "
            "(уточнить в РД)",
        )
    if below:
        text = "; ".join(
            f"{names[g]} — {n} участков, в худшем не хватает {worst[g]:.0f} мм"
            for g, n in sorted(below.items())
        )
        pl.issue(
            "layer_dip_below_ceiling",
            "не хватает высоты запотолочного пространства: участки сетей МОП (в том числе утки "
            f"на пересечениях) ниже потолка коридора с запасом ({text}) — уточнить в РД / "
            "поднять потолок",
        )
    return total
