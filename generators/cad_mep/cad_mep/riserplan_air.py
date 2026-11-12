"""Стояки остальных систем реестра (cad_risers.v1): вентиляция, дымоудаление, подпор, канализация.

Системы: К1, К2, К4, DRK (дренаж), VZH, MO, VMOP, PMOP, TRV, DU, KDU, DP. Только вертикаль стояка и
отметки клапанов на M-NODE; горизонтальных трасс этих систем здесь нет.

Шахта: явный shaft_id, иначе автовыбор по классу подписи шахты АР (ОВ, ДУ, КДУ, ПД, ВК в МОП).
Из подходящих берётся первая по номеру, ещё не занятая стояком той же системы и марки; не нашлось —
замечание riser_shaft_missing, стояк не ставится.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from cad_mep.risers import RiserEntry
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
VALVE_NZ_SYSTEMS = ("DU", "KDU", "DP")  # клапан нормально закрытый: valve = NZ или не задан
VALVE_NO_SYSTEMS = ("VZH", "MO", "VMOP")  # клапан нормально открытый: только valve = NO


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
    """Ключ параметра valve_z_mm: система для НЗ, «NO» для НО."""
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
        found = [
            s
            for s in pl.m.shafts
            if code in s.systems and s.place == "mop" and s.contour_status == "found"
        ]
    return sorted(found, key=lambda s: _number(s.id))


def _auto_pool(pl: Planner, system: str) -> list[Shaft]:
    for code in AUTO_CLASSES[system]:
        pool = _pool(pl, code)
        if pool:
            return pool
    return []


def _slot(layer: str, idx: int, k: int) -> str:
    return f"{layer}|{idx}.{k}"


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
        targets: list[Shaft] = []
        if explicit is not None:
            targets = [explicit] * e.count  # как у воды и пожаротушения: все стояки записи — в ней
        else:
            pool = _auto_pool(pl, e.system)
            free = [s for s in pool if s.id not in taken]
            targets = free[: e.count]
            if len(targets) < e.count:
                pl.issue(
                    "riser_shaft_missing",
                    f"стояк {e.mark} ({e.system}): "
                    + _missing_reason(e, len(targets))
                    + " — стояк не нарисован",
                )
        for k, sh in enumerate(targets):
            taken.add(sh.id)
            slot = _slot(layer, i, k)
            pl.riser(sh, layer, e, slot)
            kind = valve_kind(e)
            if kind is not None:
                pl.slot_valve[(sh.id, slot)] = (kind, valve_z_key(e, kind))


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
    if sh is None or sh.contour_status != "found":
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
