"""Разбор подписей шахт: шифр «ПД» (подпор) только целым токеном."""

from __future__ import annotations

import pytest

from cad_mep.labels import split_shaft_text
from cad_mep.params import load_params

CODES = tuple(sorted(load_params(None).texts("shaft_codes"), key=lambda c: (-len(c), c)))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ПД", ["ПД"]),
        ("ПД/ОВ", ["ПД", "ОВ"]),
        ("ОВ/ПД", ["ОВ", "ПД"]),
        ("ДУ", ["ДУ"]),
        ("КДУ", ["КДУ"]),
        ("ОВВК", ["ОВ", "ВК"]),
        ("ЭО/СС", ["ЭО", "СС"]),
        ("ПК", ["ПК"]),
    ],
)
def test_shaft_text_is_split_into_codes(text: str, expected: list[str]) -> None:
    assert split_shaft_text(text, CODES) == expected


@pytest.mark.parametrize("text", ["Пд-3", "ПД-3", "ПДx", "ПДУ", "ОВПД", "ПДОВ", "Лф-1", "В1", "пд"])
def test_traps_are_not_shafts(text: str) -> None:
    assert split_shaft_text(text, CODES) is None
