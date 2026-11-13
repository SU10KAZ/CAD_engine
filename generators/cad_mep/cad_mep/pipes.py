"""Подбор Ø подводки отопления: данные проекта (cad_design.v1) + критерий нормы (v16).

Подводка от этажного узла до квартирного коллектора. Расход квартиры G = Q · 3,6 / (c · (t1 − t2)),
кг/ч: нагрузка Q и график t1/t2 — только из проекта (`heating.apartment_loads_w`, `supply_c`,
`return_c`). Ряд труб — из проекта (`heating.pipe_series_mm`). Критерий — допустимая скорость
теплоносителя по СП 60.13330.2020 п. 6.3.6, приложение И, табл. И.1: по допустимому эквивалентному
уровню шума в помещении (`heating.noise_dba`) и сумме КМС узла (`heating.node_zeta`), шаровые краны
или регулирующая арматура (`heating.node_valves`). Таблица — параметр `sp60_heat_velocity_*`.
Выбирается наименьшая труба ряда, скорость в которой не больше допустимой. Чего-то из проекта нет —
подбора нет, причина возвращается для замечания (вопрос к ПД). Ничего объектного в движке нет.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from cad_mep.design import Design
from cad_mep.params import Params

WATER_C_KJ_KG_K = 4.19
RULE = "СП 60.13330.2020 п. 6.3.6, прил. И, табл. И.1"


@dataclass(frozen=True)
class PipePick:
    outer_mm: float
    wall_mm: float
    load_w: float
    flow_kg_h: float
    velocity_m_s: float
    allowed_m_s: float
    basis: dict[str, str]  # величина -> источник (проект или норма)

    @property
    def label(self) -> str:
        wall = f"{self.wall_mm:g}".replace(".", ",")
        return f"{self.outer_mm:g}×{wall}"


def allowed_velocity(noise_dba: float, zeta: float, valves: str, params: Params) -> float:
    """Допустимая скорость по табл. И.1: строка — ближайший не больший уровень шума (запас),
    столбец — ближайшая не меньшая сумма КМС; вне таблицы — крайние значения."""
    table = params.nested_num_map(
        "sp60_heat_velocity_ball_m_s" if valves == "ball" else "sp60_heat_velocity_valve_m_s"
    )
    rows = sorted(float(k) for k in table)
    r = rows[max(bisect.bisect_right(rows, noise_dba) - 1, 0)]
    row = next(v for k, v in table.items() if float(k) == r)
    cols = sorted(float(k) for k in row)
    c = cols[min(bisect.bisect_left(cols, zeta), len(cols) - 1)]
    return next(v for k, v in row.items() if float(k) == c)


def velocity_m_s(flow_kg_h: float, inner_mm: float, params: Params) -> float:
    d = inner_mm / 1000
    return flow_kg_h / 3600 / params.num("heat_water_density_kg_m3") / (math.pi * d * d / 4)


def pick_feed(apartment: str, design: Design | None, params: Params) -> PipePick | str:
    """Труба подводки квартиры или причина, по которой подбора нет (текст для замечания)."""
    if design is None:
        return "проектные данные (--design) не заданы"
    need = {
        "apartment_loads_w": design.num_map("heating", "apartment_loads_w"),
        "supply_c": design.num("heating", "supply_c"),
        "return_c": design.num("heating", "return_c"),
        "pipe_series_mm": design.num_map("heating", "pipe_series_mm"),
        "noise_dba": design.num("heating", "noise_dba"),
    }
    missing = [k for k, v in need.items() if v is None]
    if missing:
        return "в проектных данных нет heating." + ", heating.".join(missing)
    loads, loads_src = design.num_map("heating", "apartment_loads_w") or ({}, "")
    if apartment not in loads:
        return f"в heating.apartment_loads_w нет нагрузки квартиры {apartment}"
    sup = design.num("heating", "supply_c") or (0.0, "")
    ret = design.num("heating", "return_c") or (0.0, "")
    series, series_src = design.num_map("heating", "pipe_series_mm") or ({}, "")
    noise, noise_src = design.num("heating", "noise_dba") or (0.0, "")
    zeta_v = design.num("heating", "node_zeta")
    valves_v = design.text("heating", "node_valves")
    # нет данных узла — самый строгий столбец и регулирующая арматура (запас по норме)
    zeta, zeta_src = zeta_v if zeta_v is not None else (math.inf, "нет в проекте: столбец «до 30»")
    valves, valves_src = (
        valves_v if valves_v is not None else ("regulating", "нет в проекте: вентили (строже)")
    )
    load = loads[apartment]
    flow = load * 3.6 / (WATER_C_KJ_KG_K * (sup[0] - ret[0]))
    allowed = allowed_velocity(noise, zeta, valves, params)
    basis = {
        "load_w": loads_src,
        "temperatures": f"{sup[1]}; {ret[1]}" if sup[1] != ret[1] else sup[1],
        "pipe_series": series_src,
        "noise_dba": noise_src,
        "node_zeta": zeta_src,
        "node_valves": valves_src,
        "rule": RULE,
    }
    ordered = sorted((float(k), w) for k, w in series.items())
    for outer, wall in ordered:
        v = velocity_m_s(flow, outer - 2 * wall, params)
        if v <= allowed:
            return PipePick(outer, wall, load, flow, v, allowed, basis)
    outer, wall = ordered[-1]
    return (
        f"ни одна труба ряда проекта не проходит по скорости: {outer:g}×{wall:g} — "
        f"{velocity_m_s(flow, outer - 2 * wall, params):.2f} м/с при допустимой {allowed:g} м/с"
    )
