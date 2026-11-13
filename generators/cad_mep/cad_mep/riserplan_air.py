"""Стояки остальных систем реестра (cad_risers.v1): вентиляция, дымоудаление, подпор, канализация.

Системы: К1, К2, К4, DRK (дренаж), VZH, MO, VMOP, PMOP, TRV, DU, KDU, DP. Только вертикаль стояка и
отметки клапанов на M-NODE; горизонтальных трасс этих систем здесь нет.

Шахта: явный shaft_id, иначе автовыбор по классу подписи шахты АР (ОВ, ДУ, КДУ, ПД, ВК в МОП).
Стояки ставятся по одному: из шахт, ещё не занятых стояком той же системы и марки, берётся наименее
загруженная (число мест стояков в шахте, затем номер) — сначала свободные, потом по кругу. К2 и К4
обходят шахты со стояком воды, пока есть ВК-шахты без воды. Не нашлось — замечание
riser_shaft_missing, стояк не ставится.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from cad_mep.aptvent import floor_number
from cad_mep.riserplan import WATER_LAYER
from cad_mep.risers import AIR_SYSTEMS, RiserEntry
from cad_mep.rooms import Shaft

if TYPE_CHECKING:
    from cad_mep.systems import Planner

# система реестра -> слой
LAYER = {
    "VZH": "M-OV-VZH",
    "MO": "M-OV-MO",
    "VMOP": "M-OV-VMOP",
    "PMOP": "M-OV-PMOP",
    "TRV": "M-OV-TR",
    "DU": "M-PD-DU",
    "KDU": "M-PD-KDU",
    "DP": "M-PD-DP",
    "K1": "M-VK-K1",
    "K2": "M-VK-K2",
    "K4": "M-VK-K4",
    "DRK": "M-KV-DR",
}
AVOID_WATER = ("K2", "K4")  # канализационные стояки без нужды не делят шахту с водой
# система реестра -> классы подписи шахты по порядку предпочтения; пусто — только по shaft_id
AUTO_CLASSES: dict[str, tuple[str, ...]] = {
    "VZH": ("ОВ",),
    "MO": ("ОВ",),
    "VMOP": ("ОВ",),
    "PMOP": ("ОВ",),
    "DU": ("ДУ",),
    "KDU": ("КДУ",),
    "DP": ("ПД", "ОВ"),
    "K1": ("ВК",),
    "K2": ("ВК",),
    "K4": ("ВК",),
    "DRK": (),
    "TRV": (),
}
# вытяжные системы с выбросом на кровлю: выше диапазона floors стояк идёт транзитом
# (systems_distribution.md, §3.2); у остальных выше диапазона стояка нет
ROOF_DISCHARGE_SYSTEMS = ("VZH", "MO", "VMOP", "PMOP", "DU", "KDU")
ROLE_MISMATCH = "riser_role_floor_mismatch"
VALVE_NZ_SYSTEMS = ("DU", "KDU", "DP")  # клапан нормально закрытый: valve = NZ или не задан
VALVE_NO_SYSTEMS = ("VZH", "MO", "VMOP")  # клапан нормально открытый: только valve = NO


def role_on_floor(e: RiserEntry, floor_no: int) -> str | None:
    """Роль стояка на этаже по floors: в диапазоне — own, выше у систем с выбросом на кровлю —
    transit, иначе стояка на этаже нет (None). У записи без floors не определяется."""
    if e.floors is None:
        return e.role
    lo, hi = e.floors
    if lo <= floor_no <= hi:
        return "own"
    if floor_no > hi and e.system in ROOF_DISCHARGE_SYSTEMS:
        return "transit"
    return None


def resolve_roles(pl: Planner, reg: list[RiserEntry]) -> list[RiserEntry]:
    """Роль записи с floors берётся для этажа листа из floors; расхождение с role — замечание.

    Только воздушные системы (канальные: floors задаёт этажи участка вертикали); у трубных
    стояков воды и пожаротушения роль — как в реестре (нижний диапазон зоны идёт транзитом
    снизу). Номер этажа неизвестен или floors не задан — запись как есть. Стояка на этаже нет по
    floors — запись остаётся с заданной ролью (стояк не убирается), расхождение идёт замечанием.
    """
    floor_no = floor_number(pl)
    if floor_no is None:
        return reg
    out: list[RiserEntry] = []
    for e in reg:
        if e.floors is None or e.system not in AIR_SYSTEMS:
            out.append(e)
            continue
        role = role_on_floor(e, floor_no)
        if role == e.role:
            out.append(e)
            continue
        span = f"{e.floors[0]}–{e.floors[1]}"
        if role is None:
            where = (
                "ниже диапазона"
                if floor_no < e.floors[0]
                else "выше диапазона без выброса на кровлю"
            )
            pl.issue(
                ROLE_MISMATCH,
                f"справка: стояк {e.mark} ({e.system}): floors {span}, этаж {floor_no} — {where}: "
                f"стояка на этаже быть не должно; оставлена роль {e.role} из реестра",
            )
            out.append(e)
            continue
        pl.issue(
            ROLE_MISMATCH,
            f"справка: стояк {e.mark} ({e.system}): в реестре role={e.role}, по floors {span} "
            f"на этаже {floor_no} роль {role} — принята роль по floors",
        )
        out.append(replace(e, role=role))
    return out


def valve_kind(e: RiserEntry) -> str | None:
    """Вид отметки клапана на M-NODE или None; транзит клапана не имеет."""
    if e.role == "transit":
        return None
    if e.system in VALVE_NZ_SYSTEMS and e.valve in (None, "NZ"):
        return "valve_nz"
    if e.system in VALVE_NO_SYSTEMS and e.valve == "NO":
        return "valve_no"
    return None


def valve_z_key(e: RiserEntry, kind: str) -> str:
    """Ключ параметра valve_z_mm — система для НЗ; для НО отметка — ось воздуховода, метка «NO»."""
    return e.system if kind == "valve_nz" else "NO"


def _number(sid: str) -> tuple[int, str]:
    digits = sid[1:]
    return (int(digits) if digits.isdigit() else 0, sid)


def _pool(pl: Planner, code: str) -> list[Shaft]:
    """Шахты класса code в МОП с найденным контуром, по номеру."""
    if code == "ОВ":
        found = pl.ov_mop
    elif code == "ВК":
        found = pl.vk_mop
    else:
        found = [s for s in pl.m.shafts if code in s.systems and s.place == "mop" and s.has_contour]
    return sorted(found, key=lambda s: _number(s.id))


def _auto_pool(pl: Planner, system: str) -> list[Shaft]:
    for code in AUTO_CLASSES[system]:
        pool = _pool(pl, code)
        if pool:
            return pool
    return []


def _slot(layer: str, idx: int, k: int) -> str:
    return f"{layer}|{idx}.{k}"


def _has_water(pl: Planner, sh: Shaft) -> bool:
    water = set(WATER_LAYER.values())
    return any(pl.slot_layer.get((sh.id, key)) in water for key in pl.riser_x.get(sh.id, {}))


def _least_loaded(pl: Planner, e: RiserEntry, candidates: list[Shaft]) -> Shaft:
    """Наименее загруженная шахта; К2 и К4 — сначала шахты без стояка воды."""

    def key(sh: Shaft) -> tuple[int, int, tuple[int, str]]:
        water = int(_has_water(pl, sh)) if e.system in AVOID_WATER else 0
        return (water, len(pl.riser_x.get(sh.id, {})), _number(sh.id))

    return min(candidates, key=key)


def place_extra(pl: Planner, reg: list[RiserEntry]) -> None:
    """Вертикали стояков систем LAYER по реестру; отметки клапанов запоминает планировщик."""
    by_id = {s.id: s for s in pl.m.shafts}
    busy: dict[tuple[str, str], set[str]] = {}  # (система, марка) -> шахты со стояком
    for i, e in enumerate(reg):
        if e.system not in LAYER:
            continue
        layer = LAYER[e.system]
        taken = busy.setdefault((e.system, e.mark), set())
        explicit = _explicit(pl, e, by_id)
        placed = 0
        for k in range(e.count):
            if explicit is not None:
                sh = explicit  # как у воды и пожаротушения: все стояки записи — в ней
            else:
                candidates = [s for s in _auto_pool(pl, e.system) if s.id not in taken]
                if not candidates:
                    break
                sh = _least_loaded(pl, e, candidates)
            taken.add(sh.id)
            slot = _slot(layer, i, k)
            pl.riser(sh, layer, e, slot)
            placed += 1
            kind = valve_kind(e)
            if kind is not None:
                pl.slot_valve[(sh.id, slot)] = (kind, valve_z_key(e, kind))
        if placed < e.count:
            pl.issue(
                "riser_shaft_missing",
                f"стояк {e.mark} ({e.system}): "
                + _missing_reason(e, placed)
                + " — стояк не нарисован",
            )


def _missing_reason(e: RiserEntry, placed: int) -> str:
    classes = AUTO_CLASSES[e.system]
    if not classes:
        return "шахта не задана (shaft_id) — автовыбор для этой системы не выполняется"
    names = " или ".join(classes)
    if placed:
        return f"свободных шахт {names} в МОП не хватило: поставлено {placed} из {e.count}"
    return f"нет свободной шахты {names} в МОП"


def _explicit(pl: Planner, e: RiserEntry, by_id: dict[str, Shaft]) -> Shaft | None:
    """Шахта из shaft_id; неверный id — замечание, дальше автовыбор."""
    if e.shaft_id is None:
        return None
    sh = by_id.get(e.shaft_id)
    if sh is None or not sh.has_contour:
        pl.issue(
            "riser_shaft_invalid",
            f"стояк {e.mark}: шахта {e.shaft_id} "
            + ("не найдена" if sh is None else "без найденного контура")
            + " — шахта выбрана автоматически",
        )
        return None
    classes = AUTO_CLASSES[e.system]
    if classes and not any(code in sh.systems for code in classes):
        pl.issue(
            "riser_shaft_class_mismatch",
            f"справка: стояк {e.mark} ({e.system}) поставлен в шахту {sh.id} с подписью "
            f"{'/'.join(sh.systems)}, ожидалась {' или '.join(classes)}",
        )
    return sh
