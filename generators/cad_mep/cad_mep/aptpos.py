"""Квартиры этажа -> системы вытяжки VZH и МО по таблице систем реестра (v12).

Реестр называет, какие квартиры этажа обслуживает система: поле `apt_positions` или, если его нет,
шаблон «кв N-M» / «кв N, M» в примечании (параметр vent_apt_note_regex). Номер квартиры на этаже
берётся из полного номера и номера этажа планировщика (параметр vent_apt_number_regex).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from cad_mep.risers import RiserEntry
from cad_mep.rooms import Apartment

if TYPE_CHECKING:
    from cad_mep.aptvent import Slot
    from cad_mep.systems import Planner

FROM_NOTE = "vent_apt_positions_from_note"
NOT_IN_REGISTRY = "vent_apt_not_in_registry"
NUMBER_UNPARSED = "vent_apt_number_unparsed"
RANGE_SEP = re.compile(r"\s*[-–—]\s*")


def _expand(text: str) -> tuple[int, ...]:
    out: set[int] = set()
    for part in text.split(","):
        bounds = [int(x) for x in RANGE_SEP.split(part.strip()) if x]
        if len(bounds) == 1:
            out.add(bounds[0])
        elif len(bounds) == 2 and bounds[0] <= bounds[1]:
            out.update(range(bounds[0], bounds[1] + 1))
    return tuple(sorted(out))


def note_positions(pl: Planner, e: RiserEntry) -> tuple[int, ...] | None:
    """Номера квартир из примечания записи по шаблону «кв N-M»; нет шаблона — None."""
    if not e.note:
        return None
    rx = re.compile(pl.p.text("vent_apt_note_regex"), re.IGNORECASE)
    found: set[int] = set()
    for m in rx.finditer(e.note):
        found.update(_expand(m.group(1)))
    return tuple(sorted(found)) or None


def entry_positions(pl: Planner, e: RiserEntry) -> tuple[tuple[int, ...] | None, bool]:
    """Квартиры записи: (номера или None, взяты ли из примечания)."""
    if e.apt_positions is not None:
        return e.apt_positions, False
    found = note_positions(pl, e)
    return found, found is not None


def apt_position(pl: Planner, ap: Apartment) -> int | None:
    """Номер квартиры на этаже по полному номеру и номеру этажа; не разобралось — None."""
    floor_no = getattr(pl, "floor_no", None)
    if not isinstance(floor_no, int) or isinstance(floor_no, bool):
        return None
    pattern = pl.p.text("vent_apt_number_regex").replace("{floor}", str(floor_no))
    m = re.match(pattern, ap.number.strip())
    return int(m.group(1)) if m else None


def allowed_slots(
    pl: Planner, system: str, slots: list[Slot], apts: list[Apartment]
) -> tuple[dict[int, list[Slot]] | None, list[int]]:
    """(квартира (idx) -> стояки, названные для неё в реестре; idx квартир вне всех групп).

    Словарь None — реестр квартир этой системы не называет. Квартира без номера на этаже или
    вне всех групп в словарь не попадает: назначается по расстоянию, с замечанием.
    """
    groups: dict[tuple[str, str], tuple[int, ...]] = {}
    marks: list[str] = []
    for s in slots:
        pos, from_note = entry_positions(pl, s.entry)
        if pos is None:
            continue
        groups[(s.shaft.id, s.key)] = pos
        if from_note:
            marks.append(f"{s.entry.mark} -> кв {', '.join(map(str, pos))}")
    if not groups:
        return None, []
    if marks:
        pl.issue(
            FROM_NOTE,
            f"справка: {system}: номера квартир стояков взяты из примечания реестра "
            f"({'; '.join(marks)})",
        )
    out: dict[int, list[Slot]] = {}
    outside: list[int] = []
    for ap in apts:
        pos = apt_position(pl, ap)
        if pos is None:
            pl.issue(
                NUMBER_UNPARSED,
                f"{ap.number}: {system} — номер квартиры на этаже не определён из номера и "
                "номера этажа, назначена ближайшему стояку по пути",
                ap,
            )
            continue
        mine = [s for s in slots if pos in groups.get((s.shaft.id, s.key), ())]
        if mine:
            out[ap.idx] = mine
        else:
            outside.append(ap.idx)
    return out, outside
