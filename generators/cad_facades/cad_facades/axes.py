"""Марки осей вида фасада: кружки с подписью, выстроенные в ряд под (или над) фасадом.

Правило кружка то же, что у `cad_walls` на плане (замкнутый почти круговой путь, одна марка внутри).
На виде фасада оси одного направления — берётся ряд (одинаковый y с допуском `axis_align_tol_ratio`
диаметра) с наибольшим числом разных марок; оси — слева направо. Скрипт ничего не измеряет по осям:
их положение — привязка горизонтали фасада к осям плана на стороне потребителя.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from cad_facades.extract import Circle, PageData
from cad_facades.params import Params

SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
LABEL = re.compile(r"(?:\d{1,2}(?:[/\-]\d{1,2})?[.\-])?(?:\d{1,3}|0?[А-ЯЁA-Z]{1,2})(?:/\d{1,2})?")


@dataclass(frozen=True, slots=True)
class Axis:
    label: str
    # Марка с подстрочным индексом секции, как на листе: «1₄» → `label` «1», `full` «14»
    full: str
    x: float
    y: float
    d: float


def _label(page: PageData, c: Circle, p: Params) -> tuple[str, str] | None:
    """Марка кружка и она же с индексом секции.

    Индекс — фрагмент текста мельче `axis_sub_height_ratio` крупнейшего в кружке или подстрочные
    цифры в слове («1₄», 328). PyMuPDF склеивает «1» и мелкую «4» в одно слово, поэтому марка
    собирается из фрагментов (span) с размером шрифта, а не из слов.
    """
    reach = p.num("axis_label_reach_ratio") * c.d / 2
    inside = [s for s in page.spans if math.dist((s.box.cx, s.box.cy), (c.cx, c.cy)) <= reach]
    if not inside:
        return None
    biggest = max(s.size for s in inside)
    ratio = p.num("axis_sub_height_ratio")
    ordered = sorted(inside, key=lambda s: s.box.x0)
    full = "".join(s.text for s in ordered).translate(SUBSCRIPT)
    main = "".join(
        "".join(ch for ch in s.text if ch.translate(SUBSCRIPT) == ch)
        for s in ordered
        if s.size >= ratio * biggest
    )
    if LABEL.fullmatch(main):
        return main, full
    return (full, full) if LABEL.fullmatch(full) else None


def view_axes(page: PageData, owns: Callable[[float, float], bool], p: Params) -> list[Axis]:
    found = [
        Axis(label[0], label[1], c.cx, c.cy, c.d)
        for c in page.circles
        if owns(c.cx, c.cy) and (label := _label(page, c, p)) is not None
    ]
    if not found:
        return []
    rows: list[list[Axis]] = []
    for a in sorted(found, key=lambda a: a.y):
        if rows and a.y - rows[-1][-1].y <= p.num("axis_align_tol_ratio") * a.d:
            rows[-1].append(a)
        else:
            rows.append([a])
    best = max(rows, key=lambda row: (len({a.label for a in row}), -row[0].y))
    unique: dict[str, Axis] = {}
    for a in sorted(best, key=lambda a: a.x):
        unique.setdefault(a.label, a)
    return sorted(unique.values(), key=lambda a: a.x)
