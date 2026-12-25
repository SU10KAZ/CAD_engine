"""Ведомость: штуки по плану, кабели по трассе и с запасом, носители по геометрии.

Кабель: (подъём + линия + опуск + разделка 2×1,5 м) × 1,07 (practice_tender_eom R24, R27); проводнику
уравнивания потенциалов разделка не добавляется. Труба линий ЭОМ = метры кабеля этих линий (R71),
держатели П16 = метры трубы × 3. Лоток, трубы СС в квартире и стояки — по геометрии без запаса.
"""

from __future__ import annotations

import math
from collections import defaultdict

from cad_eom.eo import SYS_DEVICES, SYS_FEED, SYS_LT, SYS_PE
from cad_eom.model import Line, Result
from cad_eom.mop import SYS_EM, SYS_MOP
from cad_eom.params import EomParams

JsonObj = dict[str, object]


def cable_m(ln: Line, p: EomParams) -> float:
    term = p.num("cable_termination_mm") if ln.termination else 0.0
    return (ln.route_mm + term) * p.num("cable_reserve") / 1000


def _m(v_mm: float) -> float:
    return round(v_mm / 1000, 2)


def quantities(res: Result, p: EomParams) -> list[JsonObj]:
    out: list[JsonObj] = []
    k = p.num("cable_reserve")
    term = p.num("cable_termination_mm")
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for c in res.counts:
        counts[(c.system, c.item)] += c.qty
    for (system, item), qty in sorted(counts.items()):
        rule = "по одному на квартиру" if system == SYS_DEVICES else "по плану"
        out.append(
            {
                "system": system,
                "item": item,
                "unit": "шт",
                "qty": qty,
                "route_m": None,
                "formula": f"{rule}: {qty} шт",
                "source": "plan",
            }
        )
    lines: dict[tuple[str, str], list[Line]] = defaultdict(list)
    for ln in res.lines:
        lines[(ln.system, ln.item)].append(ln)
    cable_by_sys: dict[str, float] = defaultdict(float)
    for (system, item), group in sorted(lines.items()):
        rise = sum(x.rise_mm for x in group)
        line = sum(x.line_mm for x in group)
        drop = sum(x.drop_mm for x in group)
        n_term = sum(1 for x in group if x.termination)
        qty = round(sum(cable_m(x, p) for x in group), 2)
        cable_by_sys[system] += qty
        t_txt = f" + разделка {n_term} × {term / 1000:g}" if n_term else ""
        out.append(
            {
                "system": system,
                "item": item,
                "unit": "м",
                "qty": qty,
                "route_m": _m(rise + line + drop),
                "formula": (
                    f"({len(group)} лин.: подъём {_m(rise)} + линия {_m(line)} + опуск {_m(drop)}"
                    f"{t_txt}) × {k:g} = {qty} м"
                ),
                "source": "geometry+practice_R24_R27",
            }
        )
    conduits = (
        (SYS_FEED, p.text("feeder_pipe")),
        (SYS_LT, p.text("conduit_p16")),
        (SYS_PE, p.text("conduit_p16")),
        (SYS_MOP, p.text("conduit_p16")),
        (SYS_EM, p.text("conduit_p16")),
    )
    for system, item in conduits:
        qty = round(cable_by_sys.get(system, 0.0), 2)
        if not qty:
            continue
        route = sum(x.route_mm for x in res.lines if x.system == system)
        out.append(
            {
                "system": system,
                "item": item,
                "unit": "м",
                "qty": qty,
                "route_m": _m(route),
                "formula": f"= метры кабеля линий системы {qty} м (practice R71)",
                "source": "practice_R71",
            }
        )
        if system == SYS_LT:
            hp = p.num("holders_per_m")
            nh = math.ceil(qty * hp - 1e-9)
            out.append(
                {
                    "system": system,
                    "item": f"Держатель (клипса) для трубы {item.split()[-1]}",
                    "unit": "шт",
                    "qty": nh,
                    "route_m": None,
                    "formula": f"{qty} м трубы × {hp:g} = {nh} шт (practice R71)",
                    "source": "practice_R71",
                }
            )
    carriers: dict[tuple[str, str], float] = defaultdict(float)
    for c in res.carriers:
        carriers[(c.system, c.item)] += c.length_mm
    for (system, item), length in sorted(carriers.items()):
        out.append(
            {
                "system": system,
                "item": item,
                "unit": "м",
                "qty": _m(length),
                "route_m": _m(length),
                "formula": f"по геометрии трассы {_m(length)} м (без запаса)",
                "source": "geometry",
            }
        )
    return sorted(out, key=lambda r: (str(r["system"]), str(r["item"])))


# ключ удельного количества -> отбор: (что, система или подтип, марка/наименование)
def per_apt(res: Result, p: EomParams) -> dict[str, dict[str, float]]:
    """Количества по квартирам: светильники, коробки, КУП, кабели с запасом (м)."""
    cables = p.text_map("ss_cables")
    keys = {
        (SYS_LT, p.text("lt_cable")): "temp_light_cable_m",
        (SYS_FEED, p.text("feeder_cable")): "feeder_cable_m",
        (SYS_PE, p.text("pe_cable")): "pe_cable_m",
        ("СС: GPON", cables["optical"]): "optical_cable_m",
        ("СС: домофон", cables["intercom"]): "intercom_cable_m",
        ("СС: радиофикация", cables["radio"]): "radio_cable_m",
    }
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for ln in res.lines:
        key = keys.get((ln.system, ln.item))
        if key and ln.apt:
            out[ln.apt][key] += cable_m(ln, p)
    for e in res.elems:
        if e.apt is None:
            continue
        if e.subtype == "light_temp":
            out[e.apt]["temp_light"] += 1
        elif e.subtype == "junction_box":
            out[e.apt]["jbox"] += 1
        elif e.subtype == "bonding_box":
            out[e.apt]["kup"] += 1
    return {a: {k: round(v, 2) for k, v in d.items()} for a, d in sorted(out.items())}
