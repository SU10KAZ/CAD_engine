"""Синтетический этаж для тестов ЭОМ/СС: этаж cad_mep (tests/synth.py) с нишей «ЭО/СС» в коридоре.

Этаж 24 × 12 м: сквозной коридор, по две квартиры (спальня, прихожая, кухня, санузел) с каждой
стороны. Шахта на северной стене коридора подписана «ЭО/СС» вместо одного из шкафов ПК. Данные
придуманы, к чертежам заказчика отношения не имеют. Модуль cad_mep грузится по пути: у обоих
генераторов пакет тестов называется tests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_MEP_SYNTH = Path(__file__).resolve().parents[2] / "cad_mep" / "tests" / "synth.py"
_spec = importlib.util.spec_from_file_location("cad_mep_tests_synth", _MEP_SYNTH)
if _spec is None or _spec.loader is None:  # pragma: no cover
    raise ImportError(f"нет {_MEP_SYNTH}")
mep: Any = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mep  # dataclass ищет свой модуль в sys.modules
_spec.loader.exec_module(mep)

# подписи шахт по порядку synth.build_floor: три на северной стене коридора, две на южной, затем
# канализационная в квартире; вторая северная — ниша ЭО/СС
SHAFTS_EO = ("ОВ", "ЭО/СС", "ОВ", "ВК", "ПК", "ВК")
SHAFTS_NO_EO = ("ОВ", "ПК", "ОВ", "ВК", "ПК", "ВК")
SHIFT: tuple[float, float] = mep.SHIFT


def write_floor(folder: Path, shafts: tuple[str, ...] = SHAFTS_EO, **kw: Any) -> dict[str, Path]:
    """Входы генератора (floor.pdf, plan_candidates.dxf, scale.json, preview.json) в folder."""
    floor = mep.build_floor(shaft_labels=shafts, **kw)
    files: dict[str, Path] = mep.write_inputs(floor, folder)
    return files
