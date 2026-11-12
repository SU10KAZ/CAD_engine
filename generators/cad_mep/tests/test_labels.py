"""Разбор подписей шахт: шифр «ПД» (подпор) только целым токеном."""

from __future__ import annotations

from pathlib import Path

import pytest

from cad_mep import plan
from cad_mep.labels import (
    Word,
    fallback_room_labels,
    is_apartment_word_mark,
    parse_apartment_words,
    parse_mop_explication,
    parse_plan,
    split_shaft_text,
)
from cad_mep.params import load_params
from tests import synth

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


# --- резервный режим: на плане нет марок «1-1/1» (лист вида «Квартира №14», МОП «2501»)

PARAMS = load_params(None)


def _w(text: str, x0: float, y0: float, x1: float, y1: float) -> Word:
    return Word(text, x0 * 10, y0 * 10, x1 * 10, y1 * 10, (x0, y0, x1, y1))


def test_apartment_word_pair_becomes_label() -> None:
    words = [
        _w("Квартира", 100, 50, 137, 62),
        _w("№14", 139, 50, 154, 62),
        _w("2К", 100, 20, 113, 36),
    ]
    (rl,) = parse_apartment_words(words, PARAMS)
    assert (rl.room_id, rl.section, rl.apt_index, rl.mop) == ("Кв 14", "", 14, False)
    assert rl.word.pt == (100.0, 50.0, 154.0, 62.0) and rl.word.c == (1270.0, 560.0)


def test_apartment_word_variants_and_misses() -> None:
    glued = [_w("Квартира№07", 0, 0, 50, 10)]
    assert [r.room_id for r in parse_apartment_words(glued, PARAMS)] == ["Кв 07"]
    far = [_w("Квартира", 0, 0, 30, 10), _w("№5", 200, 0, 210, 10)]  # далеко по строке
    other_line = [_w("Квартира", 0, 0, 30, 10), _w("№5", 32, 40, 42, 50)]
    lone = [_w("№5", 0, 0, 10, 10), _w("Квартиры", 0, 20, 30, 30)]
    for words in (far, other_line, lone):
        assert parse_apartment_words(words, PARAMS) == []


def test_apartment_numbers_are_not_mixed() -> None:
    words = [
        _w("Квартира", 0, 0, 30, 10),
        _w("№1", 32, 0, 40, 10),
        _w("Квартира", 0, 50, 30, 60),
        _w("№11", 32, 50, 44, 60),
    ]
    assert sorted(r.room_id for r in parse_apartment_words(words, PARAMS)) == ["Кв 1", "Кв 11"]


def _expl() -> list[Word]:
    return [
        _w("2501", 110, 100, 126, 110),
        _w("Лифтовый", 143, 100, 180, 110),
        _w("холл", 182, 100, 198, 110),
        _w("/", 201, 100, 205, 110),
        _w("ПБЗ", 207, 100, 221, 110),
        _w("19,8", 279, 100, 295, 110),
        _w("2502", 110, 115, 126, 125),
        _w("ПУИ", 143, 115, 157, 125),
        _w("4,9", 280, 115, 292, 125),
        _w("B4", 319, 115, 330, 125),
        _w("3500", 110, 130, 126, 140),  # размер: строки с названием нет
        _w("Спальня", 143, 130, 180, 140),
        _w("18,54", 279, 130, 295, 140),
    ]


def test_mop_explication_rows() -> None:
    assert parse_mop_explication(_expl(), PARAMS) == {
        "2501": "Лифтовый холл / ПБЗ",
        "2502": "ПУИ",
    }


def test_fallback_mop_label_needs_explication_row() -> None:
    plan_words = [
        _w("2501", 10, 10, 26, 20),
        _w("3500", 40, 10, 56, 20),
        _w("2999", 70, 10, 86, 20),
    ]
    got = fallback_room_labels(plan_words, _expl(), PARAMS)
    assert [(r.room_id, r.section, r.apt_index, r.mop) for r in got] == [("2501", "", None, True)]


def test_fallback_is_off_when_any_mark_exists() -> None:
    words = [_w("1-1/1", 0, 0, 20, 10), _w("Квартира", 0, 40, 30, 50), _w("№14", 32, 40, 46, 50)]
    lab = parse_plan(words, PARAMS)
    assert [r.room_id for r in lab.rooms] == ["1-1/1"]  # parse_plan сам резерв не включает
    assert not is_apartment_word_mark(lab.rooms[0])


FLOOR_NUMBERS = {1: "1", 2: "11", 3: "14", 4: "55"}


def _width(text: str) -> float:
    return float(synth.FONT.text_length(text, fontsize=6))  # type: ignore[no-untyped-call]


def _floor_328(with_mark: bool = False) -> synth.Floor:
    """Синтетический этаж по форме листа 328: «Квартира»+«№NN», МОП «25xx» и экспликация МОП."""
    f = synth.build_floor(hall=True)
    marks = {  # первые комнаты квартир: юго-запад, юго-восток, северо-запад, северо-восток
        1: (3000.0, 2700.0),
        2: (synth.mx(3000.0), 2700.0),
        3: (3000.0, synth.my(2700.0)),
        4: (synth.mx(3000.0), synth.my(2700.0)),
    }
    f.labels = [lab for lab in f.labels if "/" not in lab[0] and "." not in lab[0]]
    for k, (x, y) in marks.items():
        w1, w2 = _width("Квартира"), _width(f"№{FLOOR_NUMBERS[k]}")
        left = x - (w1 + 2 + w2) / 2 * synth.SCALE
        f.labels.append(("Квартира", left + w1 / 2 * synth.SCALE, y))
        f.labels.append((f"№{FLOOR_NUMBERS[k]}", left + (w1 + 2 + w2 / 2) * synth.SCALE, y))
    f.labels += [("2501", 7000.0, 6000.0), ("2502", 1000.0, 5700.0), ("3500", 9000.0, 6500.0)]
    if with_mark:
        f.labels.append(("1-9/1", 7000.0, 3000.0))
    f.expl = [
        ("2501", "Межквартирный коридор", 37.0),
        ("2502", "Лифтовый холл / ПБЗ", 4.2),
    ]
    return f


def _model(tmp: Path, floor: synth.Floor) -> plan.PlanModel:
    files = synth.write_inputs(floor, tmp)
    pl = plan.open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    return plan.build_plan_model(pl)


def test_fallback_builds_apartments_by_doors(tmp_path: Path) -> None:
    pm = _model(tmp_path, _floor_328())
    m = pm.model
    assert sorted(r.room_id for r in pm.lab.rooms if not r.mop) == [
        f"Кв {n}" for n in sorted(FLOOR_NUMBERS.values())
    ]
    assert sorted(r.room_id for r in pm.lab.rooms if r.mop) == ["2501", "2502"]  # «3500» — не МОП
    assert sorted(a.number for a in m.apts.values()) == ["Кв 1", "Кв 11", "Кв 14", "Кв 55"]
    assert [c.kind for c in m.comps.values()].count("mop") == 2
    for a in m.apts.values():
        assert a.entry_door is not None and len(a.comps) >= 3
        assert all(m.comps[c].kind != "mop" for c in a.comps)
    assert not any(i.code == "rooms_outside_apartments" for i in pm.assigned)


def test_fallback_apartment_label_beats_mop_number(tmp_path: Path) -> None:
    floor = _floor_328()
    floor.labels.append(("2501", 3000.0, 2000.0))  # номер МОП в комнате квартиры
    floor.expl.append(("2501", "Коридор", 5.0))
    m = _model(tmp_path, floor).model
    comp = next(c for c in m.comps.values() if any(r.apt_index == 1 for r in c.room_labels))
    assert comp.kind == "room" and comp.apt is not None


def test_regular_marks_keep_old_behaviour(tmp_path: Path) -> None:
    floor = synth.build_floor(hall=True)
    pm = _model(tmp_path, floor)
    assert not any(is_apartment_word_mark(r) for r in pm.lab.rooms)
    assert sorted(a.number for a in pm.model.apts.values()) == [f"Кв 101{k}" for k in range(1, 5)]
    # хоть одна марка «1-9/1» — «Квартира №NN» метками не становятся, номера МОП тоже
    floor = _floor_328(with_mark=True)
    pm = _model(tmp_path / "mixed", floor)
    assert [r.room_id for r in pm.lab.rooms] == ["1-9/1"]
