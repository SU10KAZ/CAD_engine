"""Шахты лифтов по подписям архитектурного листа («ЛП», «ЛПП»).

Проём лифта рисуют без дверного полотна: шахта сливается с холлом, а проходная кабина соединяет
коридор с тамбуром. Шахта выделяется по подписи так же, как в cad_mep.lifts, но её проёмы
закрываются до построения помещений: лифт — своё помещение, без света и трасс. Проём входит в
список дверей листа: прибор на дверь лифта не вешается.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Polygon

from cad_eom import geo
from cad_eom.model import Pt
from cad_mep import dxfin
from cad_mep import lifts as lifts_mod
from cad_mep.dxfin import Door
from cad_mep.labels import Word, to_word
from cad_mep.params import Params
from cad_mep.pdfsrc import WallFill
from cad_mep.plan import PlanInput, wall_polys
from cad_mep.raster import BoolArr, closing, dilate, label, make_grid, raster_polys
from cad_mep.rooms import Model

LIFT = "lift"  # вид помещения модели: шахта лифта
WINDOW_MM = 4500.0  # половина окна вокруг подписи: шахта с холлом перед ней
SAME_MM = 1000.0  # ближе этого — тот же лифт
SCRAP_M2 = 0.3  # обрезок помещения у угла шахты
DOOR_MIN_MM = 600.0  # проём уже этого — щель на чертеже, а не дверь лифта


@dataclass(frozen=True)
class Lifts:
    at: tuple[tuple[str, Pt], ...] = ()  # подпись и место, мм модели листа
    fronts: tuple[Door, ...] = ()  # проёмы шахт
    misses: tuple[str, ...] = ()  # подписи, у которых шахта не выделилась, и причина


def wall_fill(plan: PlanInput, ring: Sequence[Pt]) -> WallFill:
    """Многоугольник в координатах модели — заливкой стены листа."""
    pts = [plan.frame.dxf_to_pt(*plan.frame.local_to_dxf(x, y)) for x, y in ring]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    return WallFill(pts, (min(xs), min(ys), max(xs), max(ys)))


def sheet_walls(plan: PlanInput) -> list[Polygon]:
    """Стены листа, мм модели. Монолит бывает закрашен не цветом стен: тогда он есть только в DXF
    вида — так же, как в build_plan_model."""
    shift = (plan.fx0, plan.fy0)
    return [
        *wall_polys(plan.page, plan.frame, plan.zone),
        *dxfin.fallback_wall_polys(plan.view_doc, plan.params, shift, plan.bbox_local),
    ]


def lift_marks(plan: PlanInput, pattern: str, known: Sequence[Pt] = ()) -> list[tuple[str, Pt]]:
    """Подписи лифтов в рамке плана и места лифтов с других этажей там, где подписи нет."""
    rx = re.compile(pattern)
    x0, y0, x1, y1 = plan.zone
    out: list[tuple[str, Pt]] = []
    for w in plan.page.words:
        if rx.match(w.text) and x0 <= (w.x0 + w.x1) / 2 <= x1 and y0 <= (w.y0 + w.y1) / 2 <= y1:
            out.append((w.text, to_word(w, plan.frame).c))
    for q in known:
        if all(geo.dist(q, p) > SAME_MM for _text, p in out):
            out.append(("лифт", q))
    return out


def _fronts(shaft: BoolArr, rest: BoolArr, step: float, corner: Pt) -> list[tuple[Pt, Pt]]:
    """Проёмы: где клетки шахты касаются остального помещения. Отрезок — от косяка до косяка."""
    parts, n = label(shaft & dilate(rest), diagonal=True)
    out: list[tuple[Pt, Pt]] = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(parts == i)
        x0, x1 = float(xs.min()) * step + corner[0], float(xs.max() + 1) * step + corner[0]
        y0, y1 = float(ys.min()) * step + corner[1], float(ys.max() + 1) * step + corner[1]
        if x1 - x0 >= y1 - y0:
            out.append(((x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)))
        else:
            out.append((((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)))
    return out


def _openings(
    at: tuple[str, Pt], walls: Sequence[Polygon], params: Params, door_max: float
) -> tuple[list[tuple[Pt, Pt]], str]:
    """Проёмы шахты у подписи; не выделилась — причина. Шахта без проёма уже закрыта стенами."""
    text, (x, y) = at
    step = params.num("grid_room_mm")
    ox, oy = ((v - WINDOW_MM) // step * step for v in (x, y))
    size = 2 * WINDOW_MM
    near = [
        translate(p, -ox, -oy)
        for p in walls
        if p.bounds[0] < ox + size
        and p.bounds[2] > ox
        and p.bounds[1] < oy + size
        and p.bounds[3] > oy
    ]
    free: BoolArr = ~closing(raster_polys(make_grid(step, size, size), near))
    u, v = x - ox, y - oy
    word = Word(text, u - 1.0, v - 1.0, u + 1.0, v + 1.0, (0.0, 0.0, 0.0, 0.0))
    parts, n = label(free)
    here = int(parts[int(v // step), int(u // step)])
    if here and (parts == here).sum() * step * step / 1e6 <= params.num("lift_max_area_m2"):
        return [], ""
    # только помещение подписи: клетки соседних помещений за стеной к шахте не относятся
    shaft, found, misses = lifts_mod.carve(parts, set(range(1, n + 1)), [word], step, params)
    if not found:
        return [], misses[0].reason if misses else "подпись вне помещений"
    # клетки за стеной бывают ближе к кабине, чем к своему помещению: шахта — только связная часть
    own, _n = label(shaft)
    ys, xs = np.nonzero(shaft)
    k = int(np.argmin(np.hypot(ys - v // step, xs - u // step)))
    shaft = own == own[ys[k], xs[k]]
    # углы кабины дальше от её середины, чем проём: обрезки без выхода наружу — тоже шахта
    rest, count = label((parts == found[0].comp) & ~shaft)
    for i in range(1, count + 1):
        if (rest == i).sum() * step * step / 1e6 < SCRAP_M2:
            shaft |= rest == i
    fronts = _fronts(shaft, (parts == found[0].comp) & ~shaft, step, (ox, oy))
    wide = max((geo.dist(a, b) for a, b in fronts), default=0.0)
    if wide > door_max:  # выноска подписи стоит в холле: вырезан его кусок, а не шахта
        return [], f"проём {wide / 1000:.1f} м шире двери лифта"
    return fronts, ""


def with_lifts(
    plan: PlanInput, pattern: str, door_max: float, known: Sequence[Pt] = ()
) -> tuple[PlanInput, Lifts]:
    """Лист с закрытыми проёмами лифтов; known — места лифтов с других этажей, мм модели."""
    marks = lift_marks(plan, pattern, known)
    if not marks:
        return plan, Lifts()
    walls = sheet_walls(plan)
    pad = plan.params.num("door_pad_mm")
    fills: list[WallFill] = []
    fronts: list[Door] = []
    misses: list[str] = []
    for k, mark in enumerate(marks):
        openings, reason = _openings(mark, walls, plan.params, door_max)
        if reason:
            misses.append(f"{mark[0]} — {reason}")
        for i, (a, b) in enumerate(openings):
            door = Door(f"lift{k}#{i}", a, b, LIFT)
            if door.width >= DOOR_MIN_MM:
                fronts.append(door)
            fills.append(wall_fill(plan, list(door.barrier(pad).exterior.coords)[:-1]))
    page = dataclasses.replace(plan.page, wall_fills=[*plan.page.wall_fills, *fills])
    return dataclasses.replace(plan, page=page), Lifts(tuple(marks), tuple(fronts), tuple(misses))


def mark_lifts(m: Model, lifts: Lifts) -> int:
    """Помечает помещения-шахты: без марок и не «помещение без марки у квартиры»."""
    found = {geo.comp_at(m, q) for _text, q in lifts.at}
    done = 0
    for cid in found:
        comp = m.comps.get(cid) if cid else None
        if comp is None or comp.room_labels or comp.apt is not None:
            continue
        comp.kind = LIFT
        done += 1
        if comp.id in m.orphans:
            m.orphans.remove(comp.id)
    return done
