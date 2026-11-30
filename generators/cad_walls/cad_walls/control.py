"""Сверка классов кладки по толщине с контролем движка (`Контроль_CAD.json`, необязательный вход).

Движок считает площадь кладки по классам толщины независимо от cad_walls
(`masonry_by_thickness`): класс — не номинал, а диапазон локальной толщины. Границы диапазонов —
удвоенные радиусы морфологического раскрытия `open_radii_mm` (45, 75, 125 мм): класс `80` —
тоньше 90 мм, `100` — 90…150, `200` — 150…250, `undetermined` — 250 мм и толще. Номиналы cad_walls
(75, 120, 250 …, «без номинала») в эти классы по имени не ложатся, поэтому сверка идёт в классах
контроля: конструкция кладки относится к классу по измеренной толщине.

У границы классов движок и cad_walls вправе разойтись (стена ровно 250 мм — `200` или
`undetermined`), поэтому площадь класса cad_walls — интервал: «твёрдая» (толщина дальше полосы
`class_area_boundary_mm` от границ) … «с пограничными». Предупреждение `class_area_mismatch` —
когда площадь контроля выходит из интервала больше чем на допуск `class_area_tol` от неё.
Перекрытие кладки монолитом cad_walls отдаёт монолиту (`fill.py`), контроль его не вычитает: на
эту площадь контроль может быть больше. Без контроля гейт молчит. Невязка `area_residue`
сравнивает разбиение с самим собой, этот гейт проверяет его против независимого подсчёта.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry.base import BaseGeometry

from cad_walls.constructions import Construction
from cad_walls.errors import Issue

UNDETERMINED = "undetermined"
_MM2_IN_M2 = 1_000_000.0


@dataclass(frozen=True)
class ControlClass:
    """Класс контроля: имя, диапазон локальной толщины [lo, hi) в мм и площадь, м²."""

    key: str
    lo: float
    hi: float
    area_m2: float


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _control_classes(path: Path) -> list[ControlClass] | None:
    """Классы контроля по возрастанию толщины; нечитаемый или неполный файл — None."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    block = raw.get("masonry_by_thickness") if isinstance(raw, dict) else None
    classes = block.get("classes") if isinstance(block, dict) else None
    radii_raw = block.get("open_radii_mm") if isinstance(block, dict) else None
    if not isinstance(classes, dict) or not isinstance(radii_raw, list):
        return None
    radii = [_number(r) for r in radii_raw]
    named: list[tuple[float, str, float]] = []
    rest: list[tuple[str, float]] = []
    for key, item in classes.items():
        area = _number(item.get("area_m2")) if isinstance(item, dict) else None
        if area is None or not isinstance(item, dict):
            return None
        nominal = _number(item.get("nominal_thickness_mm"))
        if nominal is None:
            rest.append((str(key), area))
        else:
            named.append((nominal, str(key), area))
    # именованных классов столько же, сколько радиусов; класс без номинала — толще последнего
    if any(r is None or r <= 0 for r in radii) or len(named) != len(radii) or len(rest) != 1:
        return None
    bounds = [0.0, *sorted(2 * r for r in radii if r is not None), math.inf]
    ordered = [(key, area) for _, key, area in sorted(named)] + rest
    return [
        ControlClass(key, bounds[i], bounds[i + 1], area) for i, (key, area) in enumerate(ordered)
    ]


def _range_text(c: ControlClass) -> str:
    if c.lo <= 0:
        return f"тоньше {c.hi:g} мм"
    if math.isinf(c.hi):
        return f"{c.lo:g} мм и толще"
    return f"{c.lo:g}–{c.hi:g} мм"


def class_area_issues(
    cons: Sequence[Construction],
    control: Path | None,
    tolerance: float,
    boundary_mm: float = 0.0,
    overlap_mm2: float = 0.0,
    ai_union: BaseGeometry | None = None,
) -> list[Issue]:
    """Предупреждения о расхождении площадей классов толщины кладки с контролем движка.

    `ai_union` - слой кладки по классу ИИ (v1.30): движок считает его отдельно от классов толщины,
    поэтому площадь конструкции берётся без части, лежащей на этом слое.
    """
    if control is None:
        return []
    classes = _control_classes(control)
    if classes is None:
        return [
            Issue(
                "class_area_control_unreadable",
                "контроль движка не прочитан (нет masonry_by_thickness.classes и open_radii_mm): "
                "сверка классов кладки не выполнена",
            )
        ]
    outside_ai = ai_union is not None and not ai_union.is_empty
    masonry = [
        (
            c.thickness_measured,
            (
                c.polygon.difference(ai_union).area
                if outside_ai and ai_union is not None
                else c.polygon.area
            )
            / _MM2_IN_M2,
        )
        for c in cons
        if c.kind == "masonry"
    ]
    overlap = overlap_mm2 / _MM2_IN_M2
    issues: list[Issue] = []
    for cls in classes:
        firm = sum(a for t, a in masonry if cls.lo + boundary_mm <= t < cls.hi - boundary_mm)
        loose = sum(a for t, a in masonry if cls.lo - boundary_mm <= t < cls.hi + boundary_mm)
        theirs = cls.area_m2
        if loose == 0.0 and theirs == 0.0:
            continue
        slack = tolerance * theirs
        if firm - slack <= theirs <= loose + overlap + slack:
            continue
        nearest = firm if theirs < firm else loose
        shown = f"{(nearest - theirs) / theirs:+.2%}" if theirs > 0 else "не определено"
        ours = f"{firm:.3f}" if abs(loose - firm) < 5e-4 else f"{firm:.3f}–{loose:.3f}"
        issues.append(
            Issue(
                "class_area_mismatch",
                f"класс {cls.key} ({_range_text(cls)}): площадь кладки cad_walls {ours} м², "
                f"контроль движка {theirs:.3f} м², отклонение {shown} (допуск {tolerance:.2%})",
            )
        )
    return issues
