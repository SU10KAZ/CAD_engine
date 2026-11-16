"""Подписи этажей вида фасада: «2 этаж», «Этаж 3», «тех. пространство», «Кровля».

Подпись даёт номер этажа (или вид уровня без номера) и положение по высоте листа. Рядом на той же
высоте (не дальше `floor_mark_reach_ratio` высоты подписи) может стоять отметка — её значение и есть
отметка этажа по фасаду; у фасадов, где подпись стоит посреди этажа, отметки рядом нет.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cad_facades.extract import Box, PageData
from cad_facades.marks import Fit, Mark
from cad_facades.params import Params


@dataclass(frozen=True, slots=True)
class FloorLabel:
    text: str
    floor: int | None
    box: Box
    mark_mm: int | None


def read_floors(
    page: PageData, owns: Callable[[float, float], bool], marks: Sequence[Mark], p: Params
) -> list[FloorLabel]:
    floor_re = re.compile(p.text("floor_regex"), re.IGNORECASE)
    level_re = re.compile(p.text("floor_level_regex"), re.IGNORECASE)
    reach = p.num("floor_mark_reach_ratio")
    out: list[FloorLabel] = []
    for line in page.lines:
        if not owns(line.box.cx, line.box.cy):
            continue
        text = " ".join(line.text.split())
        m = floor_re.fullmatch(text)
        if m:
            number = next((g for g in m.groups() if g is not None), None)
            floor = int(number) if number is not None else None
        elif level_re.fullmatch(text):
            floor = None
        else:
            continue
        tol = reach * max(line.box.h, 1.0)
        near = [mk for mk in marks if abs(mk.box.cy - line.box.cy) <= tol]
        near.sort(key=lambda mk: line.box.gap(mk.box))
        out.append(FloorLabel(text, floor, line.box, near[0].value_mm if near else None))
    out.sort(key=lambda f: f.box.cy, reverse=True)
    return out


def floor_out(page: PageData, f: FloorLabel, fit: Fit) -> dict[str, object]:
    z = fit.z(f.box.cy) if fit.status in ("fitted", "weak") else None
    return {
        "label": f.text,
        "floor": f.floor,
        "mark_mm": f.mark_mm,
        "label_z_mm": None if z is None else round(z),
        "bbox": page.norm(f.box),
    }
