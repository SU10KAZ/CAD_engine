"""Параметры ЭОМ/СС (params/v1.json) в формате cad_mep: {имя: {value, unit, source, note}}."""

from __future__ import annotations

import json
from pathlib import Path

from cad_mep.errors import MepError
from cad_mep.params import SOURCES, Entry, Params, canonical_sha256

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent.parent / "params" / "v1.json"


class EomParams(Params):
    """Доступ cad_mep.Params и словари строк (марки кабелей по системам)."""

    def text_map(self, name: str) -> dict[str, str]:
        v = self._v(name)
        if not isinstance(v, dict) or not all(isinstance(x, str) for x in v.values()):
            raise MepError("params_invalid", f"параметр {name}: ожидался словарь строк")
        return {str(k): str(x) for k, x in v.items()}

    def size(self, name: str) -> tuple[float, ...]:
        """Габарит прибора [ширина, высота, глубина] или сечение [ширина, высота], мм."""
        return self.nums(name)

    def size_map(self, name: str) -> dict[str, tuple[float, ...]]:
        v = self._v(name)
        if not isinstance(v, dict):
            raise MepError("params_invalid", f"параметр {name}: ожидался словарь габаритов")
        out: dict[str, tuple[float, ...]] = {}
        for k, x in v.items():
            if not isinstance(x, list) or not all(
                isinstance(c, int | float) and not isinstance(c, bool) for c in x
            ):
                raise MepError("params_invalid", f"параметр {name}.{k}: ожидался список чисел")
            out[str(k)] = tuple(float(c) for c in x if isinstance(c, int | float))
        return out


def _parse(raw: object) -> dict[str, Entry]:
    if not isinstance(raw, dict):
        raise MepError("params_invalid", "файл параметров ЭОМ: ожидался объект")
    out: dict[str, Entry] = {}
    for name, item in raw.items():
        if not isinstance(item, dict) or not {"value", "unit", "source", "note"} <= set(item):
            raise MepError("params_invalid", f"параметр {name}: нужны value, unit, source, note")
        source, unit, note = item["source"], item["unit"], item["note"]
        if source not in SOURCES or not isinstance(unit, str) or not isinstance(note, str):
            raise MepError("params_invalid", f"параметр {name}: неверные source/unit/note")
        out[str(name)] = Entry(item["value"], unit, str(source), note)
    return out


def _read(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MepError("params_invalid", f"не читается файл параметров ЭОМ: {exc}") from exc


def load_params(path: Path | None = None) -> EomParams:
    """Читает параметры; набор ключей должен совпадать с эталонным params/v1.json."""
    target = path or DEFAULT_PARAMS_PATH
    raw = _read(target)
    entries = _parse(raw)
    if target.resolve() != DEFAULT_PARAMS_PATH.resolve():
        ref = _parse(_read(DEFAULT_PARAMS_PATH))
        missing = sorted(set(ref) - set(entries))
        if missing:
            raise MepError("params_invalid", f"в параметрах ЭОМ нет ключей: {', '.join(missing)}")
    return EomParams(entries, canonical_sha256(raw))
