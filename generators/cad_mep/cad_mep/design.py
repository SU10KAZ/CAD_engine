"""Проектные данные для подбора диаметров (cad_design.v1): чтение и проверка входа `--design`.

Движок не зашивает решения конкретного объекта. Всё, что задаёт проект (график теплоносителя,
нагрузки квартир, ряд труб, уровень шума, арматура узла, трубы фреона), приходит этим файлом, и у
каждого значения обязателен источник — лист или раздел ПД («ИОС4.1 ПЗ, табл. 3»). Критерии подбора
— нормы с пунктом (параметры движка, например таблица И.1 СП 60.13330.2020). Нет значения в файле —
диаметр не подбирается, в замечаниях — вопрос к проекту.

Формат:

    {"schema": "cad_design.v1",
     "heating": {
       "supply_c": {"value": 80, "source": "ИОС4.1 ПЗ"},
       "return_c": {"value": 60, "source": "ИОС4.1 ПЗ"},
       "apartment_loads_w": {"value": {"Кв 3151": 6400}, "source": "ИОС4.1, табл. нагрузок"},
       "pipe_series_mm": {"value": {"16": 2.2, "20": 2.8, "25": 3.5}, "source": "ИОС4.1, спец."},
       "noise_dba": {"value": 30, "source": "СП 51.13330 / ИОС4.1"},
       "node_zeta": {"value": 15, "source": "схема узла ИОС4.1"},
       "node_valves": {"value": "ball", "source": "схема узла ИОС4.1"}},
     "cooling": {"pipes_mm": {"value": [9.52, 15.88], "source": "ИОС4.3, л. 2"}}}

Все разделы и поля необязательны.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from cad_mep.errors import MepError

SCHEMA = "cad_design.v1"
SOURCE_MAX = 200
VALVES = ("ball", "regulating")


@dataclass(frozen=True)
class Value:
    value: object
    source: str


@dataclass(frozen=True)
class Design:
    heating: dict[str, Value] = field(default_factory=dict)
    cooling: dict[str, Value] = field(default_factory=dict)

    def num(self, section: str, key: str) -> tuple[float, str] | None:
        v = getattr(self, section).get(key)
        if v is None or isinstance(v.value, bool) or not isinstance(v.value, int | float):
            return None
        return float(v.value), v.source

    def text(self, section: str, key: str) -> tuple[str, str] | None:
        v = getattr(self, section).get(key)
        return (v.value, v.source) if v is not None and isinstance(v.value, str) else None

    def num_map(self, section: str, key: str) -> tuple[dict[str, float], str] | None:
        v = getattr(self, section).get(key)
        if v is None or not isinstance(v.value, dict):
            return None
        return {str(k): float(x) for k, x in v.value.items()}, v.source

    def nums(self, section: str, key: str) -> tuple[list[float], str] | None:
        v = getattr(self, section).get(key)
        if v is None or not isinstance(v.value, list):
            return None
        return [float(x) for x in v.value], v.source


def _bad(msg: str) -> MepError:
    return MepError("design_invalid", f"проектные данные {SCHEMA}: {msg}")


def _is_num(x: object) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def _in(x: object, lo: float, hi: float) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and lo <= x <= hi


def _loads(v: object) -> bool:
    return isinstance(v, dict) and all(_in(x, 1e-6, 1e5) for x in v.values())


def _series(v: object) -> bool:
    if not isinstance(v, dict) or not v:
        return False
    for k, w in v.items():
        try:
            outer = float(k)
        except (TypeError, ValueError):
            return False
        if not (_in(w, 0.5, 15) and 10 <= outer <= 110) or not outer > 2 * float(w):
            return False
    return True


def _pipes(v: object) -> bool:
    return isinstance(v, list) and 0 < len(v) <= 4 and all(_in(x, 3, 60) for x in v)


# поле -> (что ожидается, проверка значения)
Check = Callable[[object], bool]
_CHECKS: dict[str, dict[str, tuple[str, Check]]] = {
    "heating": {
        "supply_c": ("число 30–150 °C", lambda v: _in(v, 30, 150)),
        "return_c": ("число 20–130 °C", lambda v: _in(v, 20, 130)),
        "apartment_loads_w": ("словарь «номер квартиры: Вт» (до 100000)", _loads),
        "pipe_series_mm": ("словарь «наружный Ø: стенка» (Ø 10–110, стенка 0,5–15)", _series),
        "noise_dba": ("число 20–60 дБА", lambda v: _in(v, 20, 60)),
        "node_zeta": ("число 0–100", lambda v: _in(v, 0, 100)),
        "node_valves": (f"одно из {', '.join(VALVES)}", lambda v: v in VALVES),
    },
    "cooling": {"pipes_mm": ("список Ø, мм (3–60, до 4 шт.)", _pipes)},
}


def parse(raw: object) -> Design:
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise _bad(f"ожидался объект со schema = {SCHEMA}")
    out: dict[str, dict[str, Value]] = {"heating": {}, "cooling": {}}
    for section, fields in raw.items():
        if section == "schema":
            continue
        if section not in _CHECKS or not isinstance(fields, dict):
            raise _bad(f"неизвестный раздел {section}")
        for key, item in fields.items():
            rule = _CHECKS[section].get(key)
            if rule is None:
                raise _bad(f"{section}.{key}: неизвестное поле")
            if not isinstance(item, dict) or set(item) != {"value", "source"}:
                raise _bad(f"{section}.{key}: ожидалось {{value, source}}")
            source = item["source"]
            if not isinstance(source, str) or not source.strip() or len(source) > SOURCE_MAX:
                raise _bad(f"{section}.{key}: источник — непустая строка до {SOURCE_MAX} символов")
            what, check = rule
            if not check(item["value"]):
                raise _bad(f"{section}.{key}: ожидалось {what}")
            out[section][key] = Value(item["value"], source.strip())
    design = Design(out["heating"], out["cooling"])
    sup, ret = design.num("heating", "supply_c"), design.num("heating", "return_c")
    if sup is not None and ret is not None and not sup[0] > ret[0]:
        raise _bad("heating: подача должна быть выше обратки")
    return design


def load(path: Path) -> Design:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MepError(
            "design_unreadable", f"проектные данные {path.name} не читаются: {exc}"
        ) from None
    return parse(raw)
