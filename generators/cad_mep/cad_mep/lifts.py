"""Лифтовые шахты (v16.2): подпись лифта на плане («Л5») закрывает шахту для трасс.

Двери лифта на листах АР обычно не дверные блоки: шахта сливается с лифтовым холлом в одно
помещение МОП, и горизонтали (вытяжка квартир, фреон) шли сквозь шахту. Шахта — часть помещения
вокруг подписи, отделённая проёмом: ядро помещения (клетки дальше t от его границы) распадается
на части, когда t больше полуширины проёма. t растёт от lift_min_clear_mm до lift_max_clear_mm;
шахта — клетки помещения ближе к части с подписью, чем к остальному ядру, площадью от
lift_min_area_m2 до lift_max_area_m2. Не отделилась — замечание, проходимость не меняется.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from cad_mep.labels import Word
from cad_mep.params import Params
from cad_mep.raster import BoolArr, IntArr, dist_to_background, label, nearest_true


@dataclass(frozen=True)
class Lift:
    """Шахта лифта, вырезанная из помещения comp: подпись, точка подписи и площадь, м²."""

    label: str
    comp: int
    at: tuple[float, float]
    area_m2: float


@dataclass(frozen=True)
class LiftMiss:
    """Подпись лифта, у которой шахту отделить не удалось, и причина."""

    label: str
    at: tuple[float, float]
    reason: str


def lift_words(words: list[Word], params: Params) -> list[Word]:
    rx = re.compile(params.text("lift_label_regex"))
    return [w for w in words if rx.match(w.text)]


def _carve(
    inside: BoolArr, home: tuple[int, int], step: float, params: Params
) -> tuple[BoolArr | None, str]:
    """Клетки шахты в окне помещения inside вокруг клетки подписи home; None — с причиной."""
    t_min = params.num("lift_min_clear_mm")
    t_max = params.num("lift_max_clear_mm")
    a_min = params.num("lift_min_area_m2") / (step * step / 1e6)
    a_max = params.num("lift_max_area_m2") / (step * step / 1e6)
    dist = dist_to_background(inside, math.ceil(t_max / step) + 1) * step
    t = t_min
    seen_split = False
    while t <= t_max + 1e-6:
        core = inside & (dist >= t)
        parts, count = label(core)
        if count >= 2:
            seen_split = True
            cy, cx = np.nonzero(core)
            k = int(np.argmin(np.hypot(cy - home[0], cx - home[1])))
            if math.hypot(cy[k] - home[0], cx[k] - home[1]) * step <= t_max:
                own: BoolArr = parts == parts[cy[k], cx[k]]
                rest: BoolArr = core & ~own
                # углы шахты дальше t от ядра (до t·√2): радиус поиска с запасом, граница шахты —
                # равноудалённость от своей части ядра и от остального ядра (середина проёма)
                r = math.ceil(t * 1.5 / step) + 2
                d_own = nearest_true(own, r).dist
                d_rest = nearest_true(rest, r).dist
                shaft: BoolArr = inside & (d_own < d_rest)
                cells = int(shaft.sum())
                if a_min <= cells <= a_max:
                    return shaft, ""
        t += step
    if not seen_split:
        return None, "шахта не отделяется от помещения узким проёмом"
    return None, "часть помещения у подписи не похожа на шахту по площади"


def _comp_near(lab: IntArr, iy: int, ix: int, r: int) -> int:
    """Помещение в клетке подписи; подпись на стене — ближайшее в радиусе r клеток (0 — нет)."""
    if lab[iy, ix]:
        return int(lab[iy, ix])
    y0, x0 = max(iy - r, 0), max(ix - r, 0)
    win = lab[y0 : iy + r + 1, x0 : ix + r + 1]
    ys, xs = np.nonzero(win)
    if len(ys) == 0:
        return 0
    k = int(np.argmin(np.hypot(ys + y0 - iy, xs + x0 - ix)))
    return int(win[ys[k], xs[k]])


def carve(
    lab: IntArr, mop_ids: set[int], words: list[Word], step: float, params: Params
) -> tuple[BoolArr, list[Lift], list[LiftMiss]]:
    """Маска шахт лифтов в растре помещений lab (шаг step) по подписям words.

    Берутся только помещения МОП (mop_ids): квартиры и непроходимые помещения не меняются.
    Подпись в помещении не МОП или вне помещений пропускается молча: шахта уже закрыта стенами.
    """
    mask: BoolArr = np.zeros(lab.shape, dtype=np.bool_)
    lifts: list[Lift] = []
    misses: list[LiftMiss] = []
    pad = math.ceil(params.num("lift_max_clear_mm") / step) + 2
    for w in words:
        x, y = w.c
        iy, ix = int(y // step), int(x // step)
        if not (0 <= iy < lab.shape[0] and 0 <= ix < lab.shape[1]):
            continue
        cid = _comp_near(lab, iy, ix, math.ceil(params.num("room_label_snap_mm") / step))
        if cid not in mop_ids:
            continue
        ys, xs = np.nonzero(lab == cid)
        y0, x0 = max(int(ys.min()) - pad, 0), max(int(xs.min()) - pad, 0)
        y1, x1 = (
            min(int(ys.max()) + pad + 1, lab.shape[0]),
            min(int(xs.max()) + pad + 1, lab.shape[1]),
        )
        inside: BoolArr = lab[y0:y1, x0:x1] == cid
        shaft, reason = _carve(inside, (iy - y0, ix - x0), step, params)
        if shaft is None:
            misses.append(LiftMiss(w.text, (x, y), reason))
            continue
        mask[y0:y1, x0:x1] |= shaft
        lifts.append(Lift(w.text, cid, (x, y), round(int(shaft.sum()) * step * step / 1e6, 2)))
    return mask, lifts, misses
