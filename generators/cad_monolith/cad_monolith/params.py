"""Параметры скрипта (params/v1.json): значение, единица, источник, статус и примечание каждой.

`source` — откуда число: observed (замерено на листах), derived (выведено), assumed (допущение),
algorithm (технический шаг алгоритма), standard (норма). `status` — assumption для правила,
подобранного на одном объекте и не подтверждённого на втором; confirmed — для нормы и
технических шагов.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from cad_monolith.errors import MonolithError

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

SOURCES = ("observed", "derived", "assumed", "algorithm", "standard")
STATUSES = ("assumption", "confirmed")
DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent.parent / "params" / "v1.json"


@dataclass(frozen=True)
class Entry:
    value: JsonValue
    unit: str
    source: str
    status: str
    note: str


class Params:
    """Типизированный доступ к параметрам; отсутствующий или неверный ключ — ошибка входа."""

    def __init__(
        self,
        entries: dict[str, Entry],
        sha256: str,
        version: str,
        hints: dict[str, float] | None = None,
    ) -> None:
        self._e = entries
        self.sha256 = sha256
        self.version = version
        self._hints: dict[str, float] = dict(hints) if hints else {}

    def entry(self, name: str) -> Entry:
        try:
            return self._e[name]
        except KeyError:
            raise MonolithError("params_invalid", f"нет параметра {name}") from None

    def copy_entries(self) -> dict[str, Entry]:
        return dict(self._e)

    def hint(self, name: str) -> float | None:
        return self._hints.get(name)

    def _v(self, name: str) -> JsonValue:
        try:
            return self._e[name].value
        except KeyError:
            raise MonolithError("params_invalid", f"нет параметра {name}") from None

    def num(self, name: str) -> float:
        v = self._v(name)
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise MonolithError("params_invalid", f"параметр {name}: ожидалось число")
        return float(v)

    def count(self, name: str) -> int:
        return round(self.num(name))

    def text(self, name: str) -> str:
        v = self._v(name)
        if not isinstance(v, str):
            raise MonolithError("params_invalid", f"параметр {name}: ожидалась строка")
        return v

    def nums(self, name: str) -> list[float]:
        v = self._v(name)
        if not isinstance(v, list) or any(
            isinstance(x, bool) or not isinstance(x, int | float) for x in v
        ):
            raise MonolithError("params_invalid", f"параметр {name}: ожидался список чисел")
        return [float(x) for x in v]  # type: ignore[arg-type]

    def texts(self, name: str) -> list[str]:
        v = self._v(name)
        if not isinstance(v, list) or any(not isinstance(x, str) for x in v):
            raise MonolithError("params_invalid", f"параметр {name}: ожидался список строк")
        return [str(x) for x in v]

    def mapping(self, name: str) -> dict[str, str]:
        v = self._v(name)
        if not isinstance(v, dict) or any(not isinstance(x, str) for x in v.values()):
            raise MonolithError("params_invalid", f"параметр {name}: ожидался словарь строк")
        return {k: str(x) for k, x in v.items()}

    def assumptions(self) -> list[dict[str, str]]:
        """Правила со статусом «допущение»: идут в результат как явные допущения."""
        return [
            {"param": n, "status": e.status, "source": e.source, "note": e.note}
            for n, e in sorted(self._e.items())
            if e.status == "assumption"
        ]


def canonical_sha256(raw: object) -> str:
    text = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse(raw: object) -> dict[str, Entry]:
    if not isinstance(raw, dict):
        raise MonolithError("params_invalid", "файл параметров: ожидался объект")
    out: dict[str, Entry] = {}
    for name, item in raw.items():
        if not isinstance(item, dict) or not {"value", "unit", "source", "status", "note"} <= set(
            item
        ):
            raise MonolithError(
                "params_invalid", f"параметр {name}: нужны value, unit, source, status, note"
            )
        source, status, unit, note = item["source"], item["status"], item["unit"], item["note"]
        if (
            source not in SOURCES
            or status not in STATUSES
            or not isinstance(unit, str)
            or not isinstance(note, str)
        ):
            raise MonolithError(
                "params_invalid", f"параметр {name}: неверные source/status/unit/note"
            )
        out[str(name)] = Entry(item["value"], unit, str(source), str(status), note)
    return out


def _read(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MonolithError("params_invalid", f"не читается файл параметров: {exc}") from exc


def load_params(path: Path | None = None) -> Params:
    """Читает файл параметров; набор ключей должен включать эталонный params/v1.json."""
    target = path or DEFAULT_PARAMS_PATH
    raw = _read(target)
    entries = _parse(raw)
    if target.resolve() != DEFAULT_PARAMS_PATH.resolve():
        missing = sorted(set(_parse(_read(DEFAULT_PARAMS_PATH))) - set(entries))
        if missing:
            raise MonolithError("params_invalid", f"в параметрах нет ключей: {', '.join(missing)}")
    return Params(entries, canonical_sha256(raw), target.stem)
