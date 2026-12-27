"""Разбор подписей шахт: шифр «ПД» (подпор) только целым токеном."""

from __future__ import annotations

from pathlib import Path

import pytest
from ezdxf.filemanagement import new as new_dxf
from shapely.geometry import Polygon

from cad_mep import dxfin, pdfsrc, plan
from cad_mep.labels import (
    Word,
    fallback_room_labels,
    is_apartment_word_mark,
    parse_apartment_words,
    parse_explication,
    parse_mop_explication,
    parse_plan,
    split_shaft_text,
)
from cad_mep.params import load_params
from cad_mep.zones import ZoneArgs, extract_zones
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


def _floor_328(with_mark: bool = False, closed_bedroom: int | None = None) -> synth.Floor:
    """Синтетический этаж по форме листа 328: «Квартира»+«№NN», МОП «25xx» и экспликация МОП."""
    f = synth.build_floor(hall=True, closed_bedroom=closed_bedroom)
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
    inside = [c for c in m.comps.values() if c.apt is not None and c.room_labels]
    assert [c.kind for c in inside] == ["room"]  # метки «Кв» после сборки убраны, номер — остался
    assert [r.room_id for r in inside[0].room_labels] == ["2501"]
    assert m.apts[inside[0].apt or 0].number == "Кв 1"


def test_regular_marks_keep_old_behaviour(tmp_path: Path) -> None:
    floor = synth.build_floor(hall=True)
    pm = _model(tmp_path, floor)
    assert not any(is_apartment_word_mark(r) for r in pm.lab.rooms)
    assert sorted(a.number for a in pm.model.apts.values()) == [f"Кв 101{k}" for k in range(1, 5)]
    # хоть одна марка «1-9/1» — «Квартира №NN» метками не становятся, номера МОП тоже
    floor = _floor_328(with_mark=True)
    pm = _model(tmp_path / "mixed", floor)
    assert [r.room_id for r in pm.lab.rooms] == ["1-9/1"]


# --- резервный режим: номера в кружках, экспликация квартир, зоны

ROOM_POINTS = {  # первые комнаты синтетических квартир: спальня, прихожая, кухня, санузел
    1: [(3000.0, 2700.0), (9000.0, 4000.0), (9000.0, 1700.0), (11000.0, 4000.0)],
}
PLAN_AREAS = {1: "24,15", 2: "7,29", 3: "14,35", 4: "3,36"}
NAMES = {1: "Спальня", 2: "Прихожая", 3: "Кухня", 4: "Санузел"}


def _room_points(k: int) -> list[tuple[float, float]]:
    flip_x, flip_y = k in (2, 4), k in (3, 4)
    return [(synth.mx(x) if flip_x else x, synth.my(y) if flip_y else y) for x, y in ROOM_POINTS[1]]


def _floor_328_circles(closed_bedroom: int | None = None) -> synth.Floor:
    """К этажу 328: номер комнаты в кружке и площадь под ним (площадь комнаты 2 квартиры №11 — с
    расхождением)."""
    f = _floor_328(closed_bedroom=closed_bedroom)
    for k, number in FLOOR_NUMBERS.items():
        for n, (x, y) in enumerate(_room_points(k), start=1):
            area = "7,69" if (number, n) == ("11", 2) else PLAN_AREAS[n]
            f.labels += [(str(n), x, y), (area, x, y - 7 * synth.SCALE)]
    return f


def _add_apartment_explication(pdf: Path) -> None:
    """Таблицы «Квартира №NN» / «<n> <название> <площадь>» / «Итого» в двух столбцах листа."""
    items: list[tuple[str, float, float]] = []
    for i, number in enumerate(FLOOR_NUMBERS.values()):
        col, y = (450.0 if i % 2 == 0 else 650.0), 120.0 + 70.0 * (i // 2)
        items += [("Квартира", col, y), (f"№{number}", col + synth.text_width("Квартира") + 2, y)]
        for n in range(1, 5):
            y += 10.0
            items += [(str(n), col, y), (NAMES[n], col + 33, y), (PLAN_AREAS[n], col + 168, y)]
        items += [("Итого:", col, y + 10.0), ("49,15", col + 168, y + 10.0)]
    synth.append_texts(pdf, items)


def _inputs_328(tmp: Path) -> dict[str, Path]:
    files = synth.write_inputs(_floor_328_circles(), tmp)
    _add_apartment_explication(files["pdf"])
    return files


def test_apartment_explication_and_circles(tmp_path: Path) -> None:
    files = _inputs_328(tmp_path)
    pl = plan.open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    pm = plan.build_plan_model(pl)
    ids = {f"{n}/{i}" for n in FLOOR_NUMBERS.values() for i in range(1, 5)}
    assert pm.lab.fallback and ids <= set(pm.lab.expl) and {"2501", "2502"} <= set(pm.lab.expl)
    assert pm.lab.expl["14/3"].name == "Кухня" and pm.lab.expl["14/3"].area_m2 == 14.35
    assert len(pm.lab.circles) == 16
    placed = {rl.room_id for c in pm.model.comps.values() for rl in c.room_labels}
    assert ids <= placed and not any(r.startswith("Кв ") for r in placed)
    assert pm.lab.plan_areas["11/2"] == 7.69


def test_fallback_zones(tmp_path: Path) -> None:
    files = _inputs_328(tmp_path)
    out = tmp_path / "zones.json"
    data = extract_zones(
        ZoneArgs(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None, out)
    )
    zones = {str(z["room_mark"]): z for z in data["zones"]}  # type: ignore[attr-defined]
    ids = {f"{n}/{i}" for n in FLOOR_NUMBERS.values() for i in range(1, 5)}
    assert ids | {"2501", "2502"} == set(zones), sorted(set(zones) ^ (ids | {"2501", "2502"}))
    assert zones["14/3"]["apartment_no"] == "14" and zones["2501"]["apartment_no"] is None
    assert zones["2501"]["kind"] == "room_mop" and zones["55/1"]["kind"] == "room_apartment"
    assert data["unmatched_marks"] == []
    assert any("не совпадает с экспликацией" in n for n in zones["11/2"]["notes"])
    assert not any("не совпадает с экспликацией" in n for n in zones["14/2"]["notes"])


def test_fallback_wall_polys_take_hatches_of_wall_layers(tmp_path: Path) -> None:
    doc = new_dxf()
    msp = doc.modelspace()
    ring = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 100.0), (0.0, 100.0)]
    for layer, shift in (
        ("01_КЛАДКА_80", 0.0),
        ("02_МОНОЛИТ", 500.0),
        ("05_УТЕПЛИТЕЛЬ", 1000.0),  # утеплитель — не стена
        ("01_КЛАДКА_100", 99999.0),  # вне рамки плана
    ):
        hatch = msp.add_hatch(dxfattribs={"layer": layer})
        hatch.paths.add_polyline_path([(x + 1500.0, y + shift) for x, y in ring], is_closed=True)
    polys = dxfin.fallback_wall_polys(doc, PARAMS, (1000.0, 0.0), (0.0, 0.0, 5000.0, 5000.0))
    assert sorted(p.bounds[1] for p in polys) == [0.0, 500.0]
    assert all(p.bounds[0] == 500.0 for p in polys)  # сдвиг в локальные координаты


def test_ai_class_masonry_layer_is_masonry_like_main_layer() -> None:
    """Слой «01_КЛАДКА_ПО_КЛАССУ_ИИ» (движок 2026.11.30) — кладка наравне с основным слоем."""
    ai_layer = "01_КЛАДКА_ПО_КЛАССУ_ИИ"
    for key in ("fallback_wall_layers", "dxf_pier_layers", "dxf_underlay_hatch_layers"):
        assert ai_layer in PARAMS.texts(key), key
    doc = new_dxf()
    msp = doc.modelspace()
    ring = [(1500.0, 0.0), (2500.0, 0.0), (2500.0, 100.0), (1500.0, 100.0)]
    for layer, dy in (("01_КЛАДКА_100", 0.0), (ai_layer, 500.0)):
        hatch = msp.add_hatch(dxfattribs={"layer": layer})
        hatch.paths.add_polyline_path([(x, y + dy) for x, y in ring], is_closed=True)
    # режим «без марок»: кладка по классу ИИ добавляется к заливкам стен PDF как стена
    polys = dxfin.fallback_wall_polys(doc, PARAMS, (1000.0, 0.0), (0.0, 0.0, 5000.0, 5000.0))
    assert sorted(p.bounds[1] for p in polys) == [0.0, 500.0]
    # простенки фасада и подложка A-WALL берут тот же слой
    piers = dxfin.hatch_polys(doc, set(PARAMS.texts("dxf_pier_layers")), (1000.0, 0.0))
    assert sorted(p.bounds[1] for p in piers) == [0.0, 500.0]
    under = dxfin.hatch_polys(doc, set(PARAMS.texts("dxf_underlay_hatch_layers")), (0.0, 0.0))
    assert sum(p.area for p in under) == 2 * 1000.0 * 100.0


def test_hint_wall_masonry_layer_is_masonry_like_main_layer() -> None:
    """Слой «01_КЛАДКА_ПО_ПОДСКАЗКЕ» (стены из подсказки правщика, v16.10) — кладка наравне."""
    hint_layer = "01_КЛАДКА_ПО_ПОДСКАЗКЕ"
    for key in ("fallback_wall_layers", "dxf_pier_layers", "dxf_underlay_hatch_layers"):
        assert hint_layer in PARAMS.texts(key), key
    doc = new_dxf()
    msp = doc.modelspace()
    ring = [(1500.0, 0.0), (2500.0, 0.0), (2500.0, 100.0), (1500.0, 100.0)]
    for layer, dy in (("01_КЛАДКА_100", 0.0), (hint_layer, 500.0)):
        hatch = msp.add_hatch(dxfattribs={"layer": layer})
        hatch.paths.add_polyline_path([(x, y + dy) for x, y in ring], is_closed=True)
    polys = dxfin.fallback_wall_polys(doc, PARAMS, (1000.0, 0.0), (0.0, 0.0, 5000.0, 5000.0))
    assert sorted(p.bounds[1] for p in polys) == [0.0, 500.0]
    piers = dxfin.hatch_polys(doc, set(PARAMS.texts("dxf_pier_layers")), (1000.0, 0.0))
    assert sorted(p.bounds[1] for p in piers) == [0.0, 500.0]
    under = dxfin.hatch_polys(doc, set(PARAMS.texts("dxf_underlay_hatch_layers")), (0.0, 0.0))
    assert sum(p.area for p in under) == 2 * 1000.0 * 100.0


def test_regular_marks_get_pdf_walls_only(tmp_path: Path) -> None:
    files = synth.write_inputs(synth.build_floor(hall=True), tmp_path)
    pl = plan.open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    pm = plan.build_plan_model(pl)
    assert len(pm.wall_polys) == len(plan.wall_polys(pl.page, pl.frame, pl.zone))


def test_circles_move_rooms_into_their_apartment_by_explication(tmp_path: Path) -> None:
    """Спальня квартиры 1 без двери: «Кв 1» стоит в ней, остальные комнаты — отдельная группа."""
    files = synth.write_inputs(_floor_328_circles(closed_bedroom=1), tmp_path)
    _add_apartment_explication(files["pdf"])
    pl = plan.open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    pm = plan.build_plan_model(pl)
    m = pm.model
    apt1 = next(a for a in m.apts.values() if a.number == "Кв 1")
    rooms_1 = {rl.room_id for c in apt1.comps for rl in m.comps[c].room_labels}
    assert rooms_1 == {"1/1", "1/2", "1/3", "1/4"}
    assert all(a.entry_door is not None for a in m.apts.values() if a.number != "Кв 1")
    assert m.orphans == [] and any("перенесено в Кв 1" in n for n in m.notes)


def test_dot_format_mop_and_apartments_with_dot_areas() -> None:
    """Формат Капельского: МОП «02.1..02.3», квартиры «1.1»/«2.4», площади с точкой «17.97»."""
    from cad_mep.labels import fallback_explication, parse_room_circles

    expl_words = [
        # Таблица МОП
        _w("02.1", 10, 100, 26, 110),
        _w("Коридор", 35, 100, 70, 110),
        _w("17.97", 120, 100, 140, 110),
        _w("02.2", 10, 115, 26, 125),
        _w("Лифтовой", 35, 115, 70, 125),
        _w("холл", 72, 115, 90, 125),
        _w("8.64", 120, 115, 136, 125),
        _w("02.3", 10, 130, 26, 140),
        _w("Лестничная", 35, 130, 80, 140),
        _w("клетка", 82, 130, 110, 140),
        _w("15.20", 120, 130, 140, 140),
        # Таблица квартиры 1.1
        _w("1.1", 10, 200, 22, 210),
        _w("1", 10, 215, 16, 225),
        _w("Прихожая", 30, 215, 70, 225),
        _w("8.00", 120, 215, 136, 225),
        _w("2", 10, 230, 16, 240),
        _w("Кухня-столовая", 30, 230, 90, 240),
        _w("42.10", 120, 230, 140, 240),
    ]
    expl = fallback_explication(expl_words, PARAMS)
    assert set(expl) == {"02.1", "02.2", "02.3", "1.1/1", "1.1/2"}
    assert expl["02.1"].area_m2 == 17.97
    assert expl["1.1/2"].area_m2 == 42.1

    # На плане есть 02.1, 1.1 и случайные уклоны 4.2 и 1.5 (без таблицы — не должны попасть!)
    plan_words = [
        _w("02.1", 50, 50, 66, 60),
        _w("1.1", 150, 50, 162, 60),
        _w("4.2", 250, 50, 262, 60),
        _w("1.5", 280, 50, 292, 60),
        _w("2", 160, 80, 166, 90),
        _w("42.1", 158, 92, 174, 102),
    ]
    got = fallback_room_labels(plan_words, expl_words, PARAMS)
    assert [(r.room_id, r.mop) for r in got] == [("Кв 1.1", False), ("02.1", True)]
    circles = parse_room_circles(plan_words, PARAMS)
    assert [(c.n, c.area_m2) for c in circles] == [(2, 42.1)]


def test_numbered_mark_with_type_becomes_apartment() -> None:
    """«№1.12» + тип «3К» под номером (разные тексты) — одна квартира 1.12; тип входит в рамку."""
    from cad_mep.labels import parse_apartment_numbered_marks

    words = [
        _w("№1.12", 677.1, 47.7, 701.8, 62.3),
        _w("3К", 679.3, 68.9, 691.0, 83.6),
        _w("44.1", 716.8, 44.1, 735.3, 58.8),
    ]
    (rl,) = parse_apartment_numbered_marks(words, PARAMS)
    assert (rl.room_id, rl.section, rl.apt_index, rl.mop) == ("Кв 1.12", "", 112, False)
    assert is_apartment_word_mark(rl)
    assert rl.word.pt == (677.1, 47.7, 701.8, 83.6)


def test_numbered_mark_variants() -> None:
    from cad_mep.labels import numbered_mark_ids, parse_apartment_numbered_marks

    separate = [_w("№", 10, 10, 18, 22), _w("2.9", 20, 10, 36, 22), _w("Ст", 21, 26, 33, 38)]
    (rl,) = parse_apartment_numbered_marks(separate, PARAMS)
    assert (rl.room_id, rl.apt_index) == ("Кв 2.9", 209) and rl.word.pt[3] == 38
    same_line = [_w("№1.1", 10, 10, 30, 22), _w("студия", 33, 10, 60, 22)]
    assert parse_apartment_numbered_marks(same_line, PARAMS)[0].word.pt[2] == 60
    no_type = [_w("№1.2", 10, 10, 30, 22), _w("4Е", 200, 100, 210, 112)]  # тип далеко: не берётся
    (rl,) = parse_apartment_numbered_marks(no_type, PARAMS)
    assert rl.word.pt == (10.0, 10.0, 30.0, 22.0)
    assert numbered_mark_ids([*separate, *no_type], PARAMS) == {"2.9", "1.2"}
    for text in ("1.12", "№14", "№1.123", "№0.5"):  # без «№», без точки, не секция.квартира
        assert parse_apartment_numbered_marks([_w(text, 0, 0, 20, 10)], PARAMS) == []


def _numbered_sheet() -> tuple[list[Word], list[Word]]:
    """План: «№1.12 3К» с площадями-«N.M» рядом; экспликация: заголовок «2.12» и строки."""
    plan_words = [
        _w("№1.12", 677, 47, 701, 62),
        _w("3К", 679, 69, 691, 84),
        _w("44.1", 716, 44, 735, 58),  # жилая площадь рядом с маркой
        _w("54.10", 716, 58, 735, 72),
        _w("15.3", 716, 72, 735, 86),
    ]
    expl_words = [
        _w("2.12", 156, 186, 172, 199),  # заголовок таблицы квартиры
        _w("1", 174, 205, 177, 217),
        _w("Прихожая", 249, 205, 287, 217),
        _w("5.00", 359, 205, 375, 217),
        _w("2", 173, 228, 178, 240),
        _w("Кухня", 236, 228, 270, 240),
        _w("21.60", 357, 228, 377, 240),
        _w("54.20", 355, 474, 379, 486),  # «итого» — похожа на «N.M», но строк под ней нет
    ]
    return plan_words, expl_words


def test_numbered_marks_win_over_bare_dot_areas() -> None:
    plan_words, expl_words = _numbered_sheet()
    got = fallback_room_labels(plan_words, expl_words, PARAMS)
    assert [(r.room_id, r.mop) for r in got] == [("Кв 1.12", False)]  # 54.10 и 15.3 — не квартиры


def test_numbered_format_explication_header_and_rows() -> None:
    from cad_mep.labels import fallback_explication

    _plan_words, expl_words = _numbered_sheet()
    expl = fallback_explication(expl_words, PARAMS, {"1.12", "2.12"})
    assert sorted(expl) == ["2.12/1", "2.12/2"]
    assert (expl["2.12/1"].name, expl["2.12/1"].area_m2) == ("Прихожая", 5.0)
    assert expl["2.12/2"].area_m2 == 21.6
    # режим находится и по самим словам листа (марка в рамке экспликации)
    marks_in_expl = [*expl_words, _w("№2.12", 150, 10, 170, 22)]
    assert sorted(fallback_explication(marks_in_expl, PARAMS)) == ["2.12/1", "2.12/2"]
    # площади в строках с названием не становятся заголовками, даже если «N.M» совпала с маркой
    assert "5.00/1" not in expl and "21.60/2" not in expl


def test_bare_dot_marks_without_numbered_marks_work_as_before() -> None:
    """Без «№»-марок: старое поведение — голая «1.1» с таблицей экспликации."""
    from cad_mep.labels import fallback_explication

    expl_words = [
        _w("1.1", 10, 200, 22, 210),
        _w("1", 10, 215, 16, 225),
        _w("Прихожая", 30, 215, 70, 225),
        _w("8.00", 120, 215, 136, 225),
    ]
    assert sorted(fallback_explication(expl_words, PARAMS)) == ["1.1/1"]
    plan_words = [_w("1.1", 150, 50, 162, 60), _w("54.1", 250, 50, 262, 60)]
    got = fallback_room_labels(plan_words, expl_words, PARAMS)
    assert [r.room_id for r in got] == ["Кв 1.1"]


def test_apartment_word_marks_are_not_affected_by_numbered_mode() -> None:
    plan_words = [_w("Квартира", 100, 50, 137, 62), _w("№14", 139, 50, 154, 62)]
    got = fallback_room_labels(plan_words, [_w("№2.9", 0, 0, 20, 10)], PARAMS)
    assert [r.room_id for r in got] == ["Кв 14"]


def test_numbered_explication_tables_side_by_side() -> None:
    """Две таблицы на одной строке листа: заголовок «1.10» не отбрасывается «Секцией» соседней."""
    from cad_mep.labels import fallback_explication

    def table(x: float, head: str, first_room: str, area: str) -> list[Word]:
        return [
            _w("1", x, 172, x + 3, 184),  # «1 Секция» — шапка таблицы
            _w("Секция", x + 6, 172, x + 34, 184),
            _w(head, x, 187, x + 16, 199),
            _w("1", x + 17, 205, x + 20, 217),
            _w(first_room, x + 90, 205, x + 128, 217),
            _w(area, x + 203, 205, x + 219, 217),
        ]

    words = [*table(156, "1.9", "Прихожая", "8.00"), *table(425, "1.10", "Кухня", "5.80")]
    words.append(_w("1.10", 800, 172, 816, 184))  # «1.10» на строке «Секции» первой таблицы
    # заголовок без марки на плане: признаётся по положению (над строкой помещения)
    expl = fallback_explication(words, PARAMS, {"2.5"})
    assert sorted(expl) == ["1.10/1", "1.9/1"]
    assert (expl["1.9/1"].area_m2, expl["1.10/1"].area_m2) == (8.0, 5.8)


# --- марки через точку «5.396.1» и «5.МОП.3» (АР стадии П)


def _pt_words(*texts: str) -> list[pdfsrc.WordPt]:
    return [pdfsrc.WordPt(t, 10.0 * i, 0.0, 10.0 * i + 8, 4.0) for i, t in enumerate(texts)]


def _texts(words: list[pdfsrc.WordPt]) -> list[str]:
    return [w.text for w in words]


def test_dotted_marks_become_regular_only_with_mop_of_the_same_building() -> None:
    words = _pt_words("5.396.1", "5.МОП.3", "30.09.25", "1.111.2", "5.А")
    assert _texts(pdfsrc.dotted_room_marks(words)) == [
        "5-396/1",
        "5-0.3",
        "30.09.25",
        "1.111.2",
        "5.А",
    ]


def test_dotted_marks_are_not_touched_without_mop_or_with_dashed_marks() -> None:
    for texts in (("5.396.1", "30.09.25"), ("5.396.1", "5.МОП.3", "5-396/1")):
        words = _pt_words(*texts)
        assert pdfsrc.dotted_room_marks(words) == words


def test_wide_explication_rows() -> None:
    def w(text: str, x: float, y: float) -> Word:
        return _w(text, x, y, x + 20, y + 6)

    words = [
        w("5-396/1", 0, 0), w("Жилая", 32, 0), w("11,2", 166, 0), w("5-402/1", 283, 0),
        w("Кухня", 315, 0), w("8,9", 449, 0),
        w("5-396/9", 0, 20), w("Лоджия", 32, 20), w("1,4", 120, 20), w("/", 142, 20), w("2,8", 148, 20),
        w("5-396/8", 0, 90), w("Балкон", 32, 90), w("1,2", 156, 90), w("/2,4", 170, 90),
        w("5-0.3", 0, 40), w("Коридор", 32, 35), w("общий", 32, 45), w("47,6", 120, 40),
        w("5-0.4", 0, 70), w("Без", 32, 70), w("площади", 60, 70),
    ]  # fmt: skip
    rows = parse_explication(words, load_params(None))
    assert {k: (r.name, r.area_m2) for k, r in rows.items()} == {
        "5-396/1": ("Жилая", 11.2),
        "5-402/1": ("Кухня", 8.9),
        "5-396/9": ("Лоджия", 2.8),
        "5-0.3": ("Коридор общий", 47.6),
        "5-396/8": ("Балкон", 2.4),
    }


def test_uncovered_share_of_dxf_walls() -> None:
    wall = Polygon([(0, 0), (10, 0), (10, 2), (0, 2)])
    half = Polygon([(0, 0), (5, 0), (5, 2), (0, 2)])
    assert plan.uncovered_share([wall], [wall]) == 0
    assert plan.uncovered_share([wall], [half]) == 0.5
    assert plan.uncovered_share([wall], []) == 1
    assert plan.uncovered_share([], [half]) == 0
