"""Реестр стояков листа из ИОС (cad_risers.v1): чтение и проверка входного файла `--risers`."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from cad_mep.errors import MepError

SCHEMA = "cad_risers.v1"
WATER_SYSTEMS = ("V1", "T3", "T4")
# трубные системы: размер — dn_mm; воздушные (каналы): section_mm или d_mm
PIPE_SYSTEMS = ("V1", "T3", "T4", "VPV", "AUP", "FS", "K1", "K2", "K4", "DRK")
AIR_SYSTEMS = ("VZH", "MO", "VMOP", "PMOP", "DU", "KDU", "DP", "TRV")
SYSTEMS = (*PIPE_SYSTEMS, *AIR_SYSTEMS)
ROLES = ("own", "transit")
SERVES = ("apartments", "corridor", "lobby_pbz", "tambour", "stair", "lift", "parking")
VALVES = ("none", "NO", "NZ")
MAX_RISERS = 120
MARK_MAX = 32
DN_MIN, DN_MAX = 10, 400
COUNT_MIN, COUNT_MAX = 1, 8
TEXT_MAX = 200
SECTION_MIN, SECTION_MAX = 50, 3000
D_MIN, D_MAX = 50, 2000
FLOOR_MIN, FLOOR_MAX = -10, 200
EI_MAX = 16
APT_POS_MIN, APT_POS_MAX = 1, 99
APT_POS_COUNT_MAX = 40
SHAFT_ID_RE = re.compile(r"^S\d{2,3}$")

JsonObj = dict[str, object]


@dataclass(frozen=True)
class RiserEntry:
    system: str
    mark: str
    dn_mm: int | None
    role: str
    count: int
    shaft_id: str | None
    source: str | None
    note: str | None
    # необязательные поля (по умолчанию не заданы)
    section_mm: tuple[int, int] | None = None  # сечение прямоугольного канала, мм
    d_mm: int | None = None  # круглый канал, мм
    floors: tuple[int, int] | None = None  # этажи от…до: информативно, роль задаёт role
    serves: str | None = None
    valve: str | None = None  # none | NO | NZ
    ei: str | None = None
    # номера квартир этажа, которые обслуживает система (VZH, MO); нет — примечание, иначе путь
    apt_positions: tuple[int, ...] | None = None

    def to_json(self) -> JsonObj:
        out: JsonObj = {
            "system": self.system,
            "mark": self.mark,
            "dn_mm": self.dn_mm,
            "role": self.role,
            "count": self.count,
            "shaft_id": self.shaft_id,
            "source": self.source,
            "note": self.note,
        }
        # необязательные поля — только заданные: старые файлы возвращаются без изменений
        if self.section_mm is not None:
            out["section_mm"] = list(self.section_mm)
        if self.d_mm is not None:
            out["d_mm"] = self.d_mm
        if self.floors is not None:
            out["floors"] = list(self.floors)
        if self.serves is not None:
            out["serves"] = self.serves
        if self.valve is not None:
            out["valve"] = self.valve
        if self.ei is not None:
            out["ei"] = self.ei
        if self.apt_positions is not None:
            out["apt_positions"] = list(self.apt_positions)
        return out

    def label(self) -> str:
        """Подпись стояка в DXF: марка, диаметр и пометка транзита."""
        text = self.mark if self.dn_mm is None else f"{self.mark} Ø{self.dn_mm}"
        return f"{text} транзит" if self.role == "transit" else text


def registry_json(entries: list[RiserEntry]) -> JsonObj:
    return {"schema": SCHEMA, "risers": [e.to_json() for e in entries]}


def _fail(message: str) -> MepError:
    return MepError("risers_invalid", f"реестр стояков: {message}")


def _int_field(row: JsonObj, key: str, lo: int, hi: int, where: str, default: int | None) -> int:
    value = row.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise _fail(f"{where}: {key} — целое {lo}…{hi}")
    return value


def _text_field(row: JsonObj, key: str, where: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > TEXT_MAX:
        raise _fail(f"{where}: {key} — строка до {TEXT_MAX} символов или null")
    return value


def _int_pair(row: JsonObj, key: str, lo: int, hi: int, where: str) -> tuple[int, int] | None:
    value = row.get(key)
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi for v in value)
    ):
        raise _fail(f"{where}: {key} — два целых {lo}…{hi}")
    return (int(value[0]), int(value[1]))


def _int_list(row: JsonObj, key: str, where: str) -> tuple[int, ...] | None:
    value = row.get(key)
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not value
        or len(value) > APT_POS_COUNT_MAX
        or any(
            isinstance(v, bool) or not isinstance(v, int) or not APT_POS_MIN <= v <= APT_POS_MAX
            for v in value
        )
    ):
        raise _fail(
            f"{where}: {key} — непустой список целых {APT_POS_MIN}…{APT_POS_MAX}, "
            f"не больше {APT_POS_COUNT_MAX}"
        )
    return tuple(sorted({int(v) for v in value}))


def _enum_field(row: JsonObj, key: str, allowed: tuple[str, ...], where: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or value not in allowed:
        raise _fail(f"{where}: {key} — одно из {', '.join(allowed)} или null")
    return value


def _entry(raw: object, index: int) -> RiserEntry:
    where = f"запись {index + 1}"
    if not isinstance(raw, dict):
        raise _fail(f"{where}: ожидался объект")
    row: JsonObj = {str(k): v for k, v in raw.items()}
    system = row.get("system")
    if not isinstance(system, str) or system not in SYSTEMS:
        raise _fail(f"{where}: system — одно из {', '.join(SYSTEMS)}")
    mark = row.get("mark")
    if not isinstance(mark, str) or not mark.strip() or len(mark) > MARK_MAX:
        raise _fail(f"{where}: mark — строка 1…{MARK_MAX} символов")
    dn = row.get("dn_mm")
    dn_mm = None if dn is None else _int_field(row, "dn_mm", DN_MIN, DN_MAX, where, None)
    role = row.get("role")
    if not isinstance(role, str) or role not in ROLES:
        raise _fail(f"{where}: role — own или transit")
    count = _int_field(row, "count", COUNT_MIN, COUNT_MAX, where, 1)
    shaft = row.get("shaft_id")
    if shaft is not None and (not isinstance(shaft, str) or not SHAFT_ID_RE.match(shaft)):
        raise _fail(f"{where}: shaft_id — вид S12 или null")
    section = _int_pair(row, "section_mm", SECTION_MIN, SECTION_MAX, where)
    d = row.get("d_mm")
    d_mm = None if d is None else _int_field(row, "d_mm", D_MIN, D_MAX, where, None)
    if section is not None and d_mm is not None:
        raise _fail(f"{where}: section_mm и d_mm вместе задавать нельзя")
    if system in PIPE_SYSTEMS and (section is not None or d_mm is not None):
        raise _fail(f"{where}: у трубной системы {system} section_mm и d_mm должны быть null")
    if system in AIR_SYSTEMS and dn_mm is not None:
        raise _fail(f"{where}: у воздушной системы {system} dn_mm должен быть null")
    floors = _int_pair(row, "floors", FLOOR_MIN, FLOOR_MAX, where)
    if floors is not None and floors[0] > floors[1]:
        raise _fail(f"{where}: floors — первый этаж не больше второго")
    ei = row.get("ei")
    if ei is not None and (not isinstance(ei, str) or len(ei) > EI_MAX):
        raise _fail(f"{where}: ei — строка до {EI_MAX} символов или null")
    return RiserEntry(
        system,
        mark,
        dn_mm,
        role,
        count,
        shaft,
        _text_field(row, "source", where),
        _text_field(row, "note", where),
        section,
        d_mm,
        floors,
        _enum_field(row, "serves", SERVES, where),
        _enum_field(row, "valve", VALVES, where),
        ei,
        _int_list(row, "apt_positions", where),
    )


def parse_risers(data: object) -> list[RiserEntry]:
    if not isinstance(data, dict):
        raise _fail("ожидался объект JSON")
    if data.get("schema") != SCHEMA:
        raise _fail(f"schema должна быть {SCHEMA}")
    rows = data.get("risers")
    if not isinstance(rows, list):
        raise _fail("risers — список")
    if len(rows) > MAX_RISERS:
        raise _fail(f"записей {len(rows)}, не больше {MAX_RISERS}")
    return [_entry(raw, i) for i, raw in enumerate(rows)]


def load_risers(path: Path) -> list[RiserEntry]:
    """Записи реестра из файла; нечитаемый файл или неверный формат — ошибка генератора."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise MepError("risers_unreadable", f"нет файла реестра стояков {path.name}") from None
    except ValueError:
        raise _fail("файл не является JSON") from None
    return parse_risers(data)
