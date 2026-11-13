"""Результат планировщика трасс: 3D-линии, узлы, сведения по квартирам и замечания."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise

from cad_mep.heatdev import HeatRoom
from cad_mep.issues import Issue

Pt = tuple[float, float]
Pt3 = tuple[float, float, float]


@dataclass
class Line3D:
    layer: str
    pts: list[Pt3]
    apt: int | None = None  # None — общий участок / стояк
    kind: str = "route"  # route | jumper | riser | leadin
    dn_mm: int | None = None  # условный диаметр трубы, если известен
    size: str | None = None  # сечение воздуховода/короба «AxB» или «ØD», если известно
    # отдельная сеть слоя (стояк реестра): пересечение линий разных сетей одного слоя — это
    # пересечение разных систем, а не самопересечение сети; None — сеть не различается
    net: str | None = None
    # уклон самотёка, уже заложенный в Z точек (падение к стояку на единицу длины в плане);
    # None — линия не самотёчная или её Z плоский
    slope: float | None = None
    # Ø стояка по реестру (условный диаметр записи): только для routes3d и гильз; в dn_mm не
    # пишется, чтобы не менять длины по Ø и габарит в проверке высот
    stack_dn_mm: int | None = None
    # сечение стояка воздуховода по реестру («AxB» или «ØD»): только для routes3d; в size не
    # пишется, чтобы не менять проверку высот и пересечений
    stack_size: str | None = None
    # марка стояка по реестру (только kind = riser): для routes3d
    mark: str | None = None
    # роль участка для умолчаний Ø в routes3d, если kind её не различает (feed — подводка
    # отопления от этажного узла до коллектора квартиры); None — роль задаёт kind
    part: str | None = None


@dataclass
class NodeMark:
    layer: str  # M-NODE | M-RISER
    # collector | device | meter | riser | cabinet | pk | valve_nz | valve_no | fixture | grille
    # | unit | ac_inlet (ввод фреона над дверью) | ac_drain (слив конденсата)
    # | sprinkler (ороситель АУП) | spzh_valve (СПЖ с затвором) | throttle (дроссель-клапан вытяжки)
    # | kpr (клапан противопожарный над входом в квартиру)
    kind: str
    xy: Pt
    z: float
    apt: int | None = None
    system: str | None = None
    room: str | None = None
    label: str | None = None  # подпись узла в DXF (марка и диаметр стояка из реестра)
    # все системы узла, если в одной точке сходятся несколько (прибор: вода и канализация);
    # system — основная (первая); пусто — только system
    systems: tuple[str, ...] = ()
    # прибор отопления (v16): ось по линии приборов (мм плана) и длина по ней; у прочих узлов пусто
    axis: tuple[Pt, ...] = ()
    length_mm: float | None = None


@dataclass
class Result:
    lines: list[Line3D] = field(default_factory=list)
    nodes: list[NodeMark] = field(default_factory=list)
    per_apt: dict[int, dict[str, object]] = field(default_factory=dict)
    fire: dict[str, object] | None = None
    shaft_use: dict[str, list[str]] = field(default_factory=dict)
    # стояки шахты по местам: слой, система, марка, роль, Ø (марка и др. — только по реестру)
    shaft_risers: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    heat_rooms: list[HeatRoom] = field(default_factory=list)
    # осевые пути лучей по квартирам (узлы сетки): проверка «дерево без петель»
    beam_paths: dict[int, list[list[Pt]]] = field(default_factory=dict)


def len3(pts: list[Pt3]) -> float:
    return float(
        sum(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q, strict=True)))
            for p, q in pairwise(pts)
        )
    )


def plan_len(pts: list[Pt3]) -> float:
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(pts)))
