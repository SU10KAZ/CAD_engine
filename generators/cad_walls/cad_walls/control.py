"""Сверка классов кладки по толщине с контролем движка (`Контроль_CAD.json`, необязательный вход).

Движок считает площадь кладки по классам толщины независимо от cad_walls
(`masonry_by_thickness.classes`: ключ — номинал в мм или `undetermined`, `area_m2`). Гейт сравнивает
сумму площадей конструкций кладки того же номинала с этим значением: расхождение больше допуска —
предупреждение `class_area_mismatch`. Без контроля гейт молчит. Невязка `area_residue` сравнивает
разбиение с самим собой, этот гейт проверяет его против независимого подсчёта.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from cad_walls.constructions import Construction
from cad_walls.errors import Issue

UNDETERMINED = "undetermined"
_MM2_IN_M2 = 1_000_000.0


def _class_key(nominal: float | None) -> str:
    return UNDETERMINED if nominal is None else f"{nominal:g}"


def _control_areas(path: Path) -> dict[str, float] | None:
    """Площади классов контроля, м²; нечитаемый или неполный файл — None."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    block = raw.get("masonry_by_thickness") if isinstance(raw, dict) else None
    classes = block.get("classes") if isinstance(block, dict) else None
    if not isinstance(classes, dict):
        return None
    out: dict[str, float] = {}
    for key, item in classes.items():
        area = item.get("area_m2") if isinstance(item, dict) else None
        if not isinstance(area, int | float) or isinstance(area, bool):
            return None
        out[str(key)] = float(area)
    return out


def class_area_issues(
    cons: Sequence[Construction], control: Path | None, tolerance: float
) -> list[Issue]:
    """Предупреждения о расхождении площадей классов толщины кладки с контролем движка."""
    if control is None:
        return []
    expected = _control_areas(control)
    if expected is None:
        return [
            Issue(
                "class_area_control_unreadable",
                "контроль движка не прочитан (нет masonry_by_thickness.classes): "
                "сверка классов кладки не выполнена",
            )
        ]
    area: dict[str, float] = defaultdict(float)
    for c in cons:
        if c.kind == "masonry":
            area[_class_key(c.thickness_nominal)] += c.polygon.area / _MM2_IN_M2
    issues: list[Issue] = []
    for key in sorted(set(area) | set(expected), key=lambda k: (k == UNDETERMINED, k.zfill(6))):
        ours, theirs = area.get(key, 0.0), expected.get(key, 0.0)
        if ours == 0.0 and theirs == 0.0:
            continue
        deviation = (ours - theirs) / theirs if theirs > 0 else float("inf")
        if abs(deviation) <= tolerance:
            continue
        shown = "не определена" if deviation == float("inf") else f"{deviation:+.2%}"
        issues.append(
            Issue(
                "class_area_mismatch",
                f"класс {key}: площадь кладки cad_walls {ours:.3f} м², контроль движка "
                f"{theirs:.3f} м², отклонение {shown} (допуск {tolerance:.2%})",
            )
        )
    return issues
