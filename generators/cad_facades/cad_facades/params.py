"""Параметры скрипта (params/v1.json): значение, единица, источник и примечание каждой."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from cad_facades.errors import FacadesError

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

SOURCES = ("observed", "derived", "assumed", "algorithm")
DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent.parent / "params" / "v1.json"


@dataclass(frozen=True)
class Entry:
    value: JsonValue
    unit: str
    source: str
    note: str


class Params:
    """Типизированный доступ к параметрам; отсутствующий или неверный ключ — ошибка входа."""

    def __init__(self, entries: dict[str, Entry], sha256: str, version: str) -> None:
        self._e = entries
        self.sha256 = sha256
        self.version = version

    def _v(self, name: str) -> JsonValue:
        try:
            return self._e[name].value
        except KeyError:
            raise FacadesError("params_invalid", f"нет параметра {name}") from None

    def num(self, name: str) -> float:
        v = self._v(name)
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise FacadesError("params_invalid", f"параметр {name}: ожидалось число")
        return float(v)

    def count(self, name: str) -> int:
        return round(self.num(name))

    def text(self, name: str) -> str:
        v = self._v(name)
        if not isinstance(v, str):
            raise FacadesError("params_invalid", f"параметр {name}: ожидалась строка")
        return v


def canonical_sha256(raw: object) -> str:
    text = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse(raw: object) -> dict[str, Entry]:
    if not isinstance(raw, dict):
        raise FacadesError("params_invalid", "файл параметров: ожидался объект")
    out: dict[str, Entry] = {}
    for name, item in raw.items():
        if not isinstance(item, dict) or not {"value", "unit", "source", "note"} <= set(item):
            raise FacadesError(
                "params_invalid", f"параметр {name}: нужны value, unit, source, note"
            )
        source, unit, note = item["source"], item["unit"], item["note"]
        if source not in SOURCES or not isinstance(unit, str) or not isinstance(note, str):
            raise FacadesError("params_invalid", f"параметр {name}: неверные source/unit/note")
        out[str(name)] = Entry(item["value"], unit, str(source), note)
    return out


def _read(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FacadesError("params_invalid", f"не читается файл параметров: {exc}") from exc


def load_params(path: Path | None = None) -> Params:
    """Читает файл параметров; набор ключей должен включать эталонный params/v1.json."""
    target = path or DEFAULT_PARAMS_PATH
    raw = _read(target)
    entries = _parse(raw)
    if target.resolve() != DEFAULT_PARAMS_PATH.resolve():
        missing = sorted(set(_parse(_read(DEFAULT_PARAMS_PATH))) - set(entries))
        if missing:
            raise FacadesError("params_invalid", f"в параметрах нет ключей: {', '.join(missing)}")
    return Params(entries, canonical_sha256(raw), target.stem)
