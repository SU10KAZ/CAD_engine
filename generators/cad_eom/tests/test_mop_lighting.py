"""Освещение мест общего пользования: две сети, группы, лестница, указатели, число светильников.
Всё на синтетическом этаже cad_mep."""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cad_eom import geo
from cad_eom.mop import Axis, Mop, Room, _links, emergency, flights
from cad_eom.params import DEFAULT_PARAMS_PATH, load_params
from cad_eom.site import Site
from cad_mep import route
from cad_mep.dxfin import Door
from cad_mep.params import load_params as load_mep_params
from cad_mep.raster import make_grid
from cad_mep.rooms import Comp, DoorLink
from tests import synth
from tests.test_floor_panels import NICHE, Built, _build, _write

WORK, EM = "ЭОМ: освещение МОП", "ЭОМ: аварийное освещение МОП"
HF, FRHF = "ППГнг(А)-HF 3×1.5", "ППГнг(А)-FRHF 3×1.5"
STAIR = {"1-0.2": "ЛК-1.1"}  # холл в торце коридора — лестничная клетка
CLOSET = (7200.0, 6040.0, 9200.0, 6940.0)
# подпись СПЗ — в коридоре у шахты ЭО, холл за дверью в торце есть во всех сценах
SPZ = (("СПЗ", 12900.0, 6300.0),)
OTHER = (("ВД", 700.0, 6500.0),)  # просто надпись: холл без стояков

Tweak = Callable[[Any], None]


def _split(
    cuts: tuple[tuple[float, bool], ...],
    rooms: tuple[tuple[str, float], ...],
    marks: tuple[tuple[str, float, float], ...] = SPZ,
) -> Tweak:
    """Перегородки поперёк коридора (x, есть ли дверь), помещения (название, x) и подписи."""

    def go(floor: Any) -> None:
        for x, door in cuts:
            synth.mep._vwall(floor, x, 5060.0, 6940.0, [(5550.0, 6450.0)] if door else [])
            if door:
                floor.doors.append(synth.mep.Door((x, 5550.0), (x, 6450.0)))
        for i, (name, x) in enumerate(rooms):
            floor.labels.append((f"1-0.{i + 5}", x, 5700.0))
            floor.expl.append((f"1-0.{i + 5}", name, 4.0))
        floor.labels += marks

    return go


def _far_niche(floor: Any, spz: float = 10400.0) -> None:
    """Вторая ниша ЭО восточнее первой: до подписи СПЗ у первой — больше 6 м."""
    synth.mep._shaft(floor, 16500.0, 6540.0, 20000.0, 6940.0, sides="WES")
    floor.labels += [("ЭО", x, 6790.0) for x in (17500.0, 18500.0)]
    floor.labels.append(("СПЗ", spz, 6300.0))


def _cut_off(spz: float) -> Tweak:
    """Та же вторая ниша, но коридор между нишами перегорожен глухой стеной."""

    def go(floor: Any) -> None:
        _far_niche(floor, spz)
        _split(((14250.0, False),), (("Коридор", 15800.0),), ())(floor)

    return go


def _two_risers(floor: Any) -> None:
    """Ниши разделены стеной, у каждой свой СПЗ; к щитам второй чужая подпись ближе своей."""
    _cut_off(13900.0)(floor)
    floor.labels.append(("СПЗ", 21500.0, 6300.0))


WEST = ("Лестничная клетка", 1000.0)
EAST = ("ЛК-2.1", 20500.0)

SCENES: dict[str, dict[str, Any]] = {
    "hall": {"room": OTHER},
    "stair": {"room": SPZ, "names": STAIR},
    "closet": {"room": SPZ, "names": STAIR, "closet": CLOSET},
    "zone": {
        "room": SPZ,
        "names": {**STAIR, "1-0.3": "Зона ПБЗ"},
        "closet": CLOSET,
    },
}
# пути к лестницам: коридор между перегородками, помещения в его торцах
EXITS: dict[str, dict[str, Any]] = {
    "two_stairs": {
        "tweak": _split(
            ((3000.0, True), (18000.0, True), (19500.0, True)), (WEST, ("Тамбур", 18700.0), EAST)
        )
    },
    "both_ends": {"tweak": _split(((3000.0, True), (19500.0, True)), (WEST, EAST))},
    "unnamed_airlock": {"tweak": _split(((18000.0, True), (19500.0, True)), (EAST,))},
    "no_door": {"tweak": _split(((19500.0, False),), (EAST,))},
    "merged_stair": {"tweak": _split(((19500.0, True),), (WEST, EAST))},
    "merged_zone": {"tweak": _split(((19500.0, True),), (("Зона безопасности МГН", 1000.0), EAST))},
    "wc": {
        "tweak": _split(((3000.0, True),), (WEST,)),
        "closet": CLOSET,
        "names": {"1-0.3": "Санузел МГН"},
    },
    "lift": {
        "tweak": _split(((3000.0, True),), (WEST,)),
        "closet": CLOSET,
        "names": {"1-0.3": "Шахта лифта"},
    },
    "far_labels": {"tweak": _split(((3000.0, True),), (WEST,), (("ПК", 3000.0, 3000.0),))},
    "two_niches": {"tweak": _far_niche},
    "cut_off_niche": {"tweak": _cut_off(10400.0)},
    "riser_behind_the_wall": {"tweak": _cut_off(13400.0)},
    "stair_hall": {
        "tweak": _split(
            ((3000.0, True), (5500.0, True)), (("Лестнично-лифтовой холл", 4000.0), WEST)
        )
    },
    "two_airlocks": {
        "tweak": _split(
            ((3000.0, True), (16500.0, True), (18000.0, True), (19500.0, True)),
            (WEST, ("Тамбур 1", 17200.0), ("Тамбур 2", 18700.0), EAST),
        )
    },
    "merged_then_airlocks": {
        "tweak": _split(
            ((16500.0, True), (18000.0, True), (19500.0, True)),
            (WEST, ("Тамбур 1", 17200.0), ("Тамбур 2", 18700.0), EAST),
        )
    },
    "merged_then_hall": {
        "tweak": _split(
            ((16500.0, True), (18000.0, True), (19500.0, True)),
            (WEST, ("Лифтовой холл", 17200.0), ("Тамбур 2", 18700.0), EAST),
        )
    },
    "loggia": {
        "tweak": _split(((18000.0, True), (19500.0, True)), (("Переходная лоджия", 18700.0), EAST))
    },
    "own_riser_farther": {"tweak": _two_risers},
    "hall_between_stairs": {
        "tweak": _split(
            ((3000.0, True), (18000.0, True), (19500.0, True)), (WEST, ("Тамбур", 18700.0), EAST)
        ),
        "names": {"1-0.1": "Лифтовой холл"},
    },
}


@pytest.fixture(scope="module")
def scenes(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Built]:
    root = tmp_path_factory.mktemp("mop")

    def go(name: str) -> Built:
        folder = root / name
        folder.mkdir()
        extra = ("--floor-panels", "2", "--floor-panel-width-mm", "800")
        return _build(folder, _write(folder, **SCENES[name]), *extra)

    with ThreadPoolExecutor(2) as pool:
        return dict(zip(SCENES, pool.map(go, SCENES), strict=True))


@pytest.fixture(scope="module")
def exits(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Built]:
    root = tmp_path_factory.mktemp("exits")

    def go(name: str) -> Built:
        folder = root / name
        folder.mkdir()
        return _build(folder, _write(folder, **EXITS[name]))

    with ThreadPoolExecutor(2) as pool:
        return dict(zip(EXITS, pool.map(go, EXITS), strict=True))


def _at(b: Built, subtype: str, word: str = "") -> list[tuple[float, float, float]]:
    """Приборы, мм здания; word — часть названия."""
    return sorted(
        (e["pos"][0] - synth.SHIFT[0], e["pos"][1] - synth.SHIFT[1], e["pos"][2])
        for e in b.elements(subtype)
        if word in e["name"]
    )


def _rooms(b: Built) -> dict[str, dict[str, Any]]:
    return {r["name"]: r for r in b.cand["checks"]["mop_lighting"]["rooms"]}


# ---------- две сети
@pytest.mark.parametrize("name", list(SCENES))
def test_every_room_has_working_and_emergency_lamps(scenes: dict[str, Built], name: str) -> None:
    b = scenes[name]
    assert all(r["lights"] > 0 and r["emergency"] > 0 for r in _rooms(b).values()), _rooms(b)
    assert b.cand["checks"]["mop_lighting"]["passed"] and b.cand["checks"]["trees"]["passed"]
    assert not b.codes() & {"mop_light_unreached", "mop_no_place", "mop_sign_unreached"}


@pytest.mark.parametrize("name", list(SCENES))
def test_the_lighting_lines_stay_out_of_walls(scenes: dict[str, Built], name: str) -> None:
    per = scenes[name].cand["checks"]["no_wall_crossing"]["per_layer"]
    assert {k: per[k]["bad_samples"] for k in ("E-EO-MOP", "E-EO-EM")} == {
        "E-EO-MOP": 0,
        "E-EO-EM": 0,
    }


def test_emergency_lighting_is_a_net_of_its_own(scenes: dict[str, Built]) -> None:
    b = scenes["stair"]
    assert HF in b.qty(WORK) and FRHF not in b.qty(WORK)
    assert FRHF in b.qty(EM) and HF not in b.qty(EM)
    items = {q["layer"]: q["item"] for q in b.lines("E-EO-MOP") + b.lines("E-EO-EM")}
    assert HF in items["E-EO-MOP"] and FRHF in items["E-EO-EM"]
    work, em = (
        {
            q["pts"][0][2]
            for q in b.lines(layer)
            if q["pts"][0][2] == q["pts"][-1][2] and "лестница" not in q["item"]
        }
        for layer in ("E-EO-MOP", "E-EO-EM")
    )
    assert work and em and not work & em, "в коридоре сети идут на разной высоте"


def test_lines_start_at_the_risers_and_not_at_the_floor_panel(scenes: dict[str, Built]) -> None:
    b = scenes["stair"]
    top = 2600.0  # верх этажного щита
    rises = [
        min(q["pts"][0][2], q["pts"][-1][2])
        for q in b.lines("E-EO-MOP") + b.lines("E-EO-EM")
        if q["pts"][0][:2] == q["pts"][-1][:2] and "Стояк" not in q["item"]
    ]
    assert 2000.0 in rises and top not in rises


def test_the_emergency_net_starts_at_the_labelled_riser(scenes: dict[str, Built]) -> None:
    assert "em_riser_not_shown" not in scenes["stair"].codes()
    assert "em_riser_not_shown" in scenes["hall"].codes()
    starts = [
        (q["pts"][0][0] - synth.SHIFT[0], q["pts"][0][1] - synth.SHIFT[1])
        for q in scenes["stair"].lines("E-EO-EM")
        if q["pts"][0][:2] == q["pts"][-1][:2] and q["pts"][0][2] == 2000.0
    ]
    assert starts and all(geo.dist(q, (12900.0, 6300.0)) < 900.0 for q in starts), starts


def test_the_lift_hall_is_a_group_of_its_own(scenes: dict[str, Built]) -> None:
    items = {q["item"] for q in scenes["hall"].lines("E-EO-MOP")}
    assert {
        f"{HF} в Труба гофрированная ПВХ П16, {g}" for g in ("коридор", "лифтовой холл")
    } <= items
    trees = [t for t in scenes["hall"].cand["checks"]["trees"]["trees"] if t.startswith("E-EO-MOP")]
    assert len(trees) == 2, trees


# ---------- лестница
def test_a_stair_has_lamps_on_both_landings_and_its_own_risers(scenes: dict[str, Built]) -> None:
    b = scenes["stair"]
    height, slab = b.routes["floor_height_mm"], b.routes["slab_bottom_mm"]
    for subtype in ("light_mop", "light_em"):
        lamps = _at(b, subtype, "ЛК-1.1")
        assert [z for *_xy, z in sorted(lamps, key=lambda q: q[2])] == [2400.0 - height / 2, slab]
        assert all(500.0 < x < 2940.0 and 5060.0 < y < 6940.0 for x, y, _z in lamps), lamps
        # площадка этажа — у двери в восточной стене, промежуточная — в другом торце
        low, high = sorted(lamps, key=lambda q: q[2])
        assert high[0] > low[0] + 500.0, lamps
    for system in (WORK, EM):
        riser = [v for k, v in b.qty(system).items() if k.startswith("Стояк освещения лестничной")]
        assert riser == [height / 1000]


def test_the_flights_are_found_without_the_passage_to_the_door() -> None:
    """Клетка с проходом в сторону: марши — длинная полоса, проход в неё не входит."""
    lab = np.zeros((40, 60), dtype=np.int32)
    lab[5:20, 5:55] = 7  # марши 50 × 15 клеток
    lab[20:38, 45:55] = 7  # проход к двери
    lab[5:8, 20:24] = 0  # пилястра
    m: Any = SimpleNamespace(lab=lab, gr=SimpleNamespace(step=50.0))
    assert flights(m, 7) == (250.0, 400.0, 2750.0, 1000.0)
    m.lab = lab.T
    assert flights(m, 7) == (400.0, 250.0, 1000.0, 2750.0)
    assert flights(m, 3) is None


# ---------- указатели
def test_a_sign_stands_over_the_door_that_leads_to_the_stair(scenes: dict[str, Built]) -> None:
    b = scenes["stair"]
    ((x, y, z),) = _at(b, "exit_sign", "«Выход»")
    assert (x, y) == (pytest.approx(3060.0, abs=80), pytest.approx(6000.0, abs=30)) and z == 2200.0
    assert b.qty(EM)["Указатель «Выход» с автономным питанием"] == 1
    assert all(e["layer"] == "E-EO-EM" for e in b.elements("exit_sign"))


def test_without_a_stair_there_are_no_signs_and_a_remark(scenes: dict[str, Built]) -> None:
    b = scenes["hall"]
    assert not _at(b, "exit_sign", "«Выход»") and "mop_stairs_not_found" in b.codes()


def test_a_safe_zone_has_its_sign_over_the_door_into_it(scenes: dict[str, Built]) -> None:
    signs = _at(scenes["zone"], "exit_sign", "Зона безопасности")
    assert len(signs) == 1 and signs[0][1] < 5920.0, "указатель — снаружи, в коридоре"
    assert not _at(scenes["closet"], "exit_sign", "Зона безопасности")
    assert len(_at(scenes["zone"], "exit_sign", "«Выход»")) == 2, "из зоны и из коридора"


def test_unlabelled_hydrants_are_a_remark(scenes: dict[str, Built]) -> None:
    """Подпись шахты «ПК» на синтетическом этаже есть: указатель у неё, замечания нет."""
    b = scenes["stair"]
    hydrants = b.qty(EM).get("Указатель «Пожарный кран»", 0)
    assert (hydrants > 0) != ("mop_hydrants_not_shown" in b.codes())


# ---------- помещения и число светильников
def test_a_technical_room_has_switches_at_the_door(scenes: dict[str, Built]) -> None:
    b = scenes["closet"]
    assert _rooms(b)["Помещение ревизии"]["kind"] == "tech"
    switches = _at(b, "switch_mop")
    assert len(switches) == 2 and all(z == 900.0 for *_xy, z in switches), switches
    assert len(_at(b, "motion_sensor")) == len(_at(scenes["stair"], "motion_sensor")) == 1


def test_more_light_needs_more_lamps(tmp_path: Path) -> None:
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text("utf-8"))
    raw["mop_lux"]["value"]["corridor"] = 300
    params = tmp_path / "params.json"
    params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    kw = {"room": OTHER}
    few = _build(tmp_path, _write(tmp_path, **kw))
    folder = tmp_path / "many"
    folder.mkdir()
    many = _build(folder, _write(folder, **kw), "--params", str(params))
    a, b = (_rooms(q)["Коридор"] for q in (few, many))
    need = 300 * b["area_m2"] * 1.4 / (1800 * 0.5)
    assert b["lights"] + b["emergency"] >= need > a["lights"] + a["emergency"]


def test_emergency_lamps_are_at_the_doors_first_then_spread() -> None:
    row = [(x, 0.0) for x in (0.0, 3000.0, 6000.0, 9000.0, 12000.0, 15000.0)]
    assert emergency(row, [(8800.0, 500.0)], [], 0.33) == {3, 0}
    assert emergency(row, [], [], 0.5) == {3, 0, 5}, "без дверей — середина и концы ряда"
    ends = [(0.0, 0.0), (15000.0, 0.0)]
    assert emergency(row[::5], ends, [], 0.33) == {0, 1}, "выходы — все, светильник добавят"
    assert emergency(row, ends, row, 0.33) == {0, 5, 1}, "поворотам — не больше половины"
    assert emergency([], ends, [], 0.33) == set()


def test_lamps_hang_beside_the_low_voltage_tray(scenes: dict[str, Built]) -> None:
    for name in SCENES:
        by = scenes[name].cand["checks"]["eo_ss_clashes_mop"]["by_layers"]
        assert not [k for k in by if k.startswith(("E-EO-MOP", "E-EO-EM"))], (name, by)


# ---------- пути к лестницам
def _exit_signs(b: Built) -> list[tuple[str, int]]:
    """Указатели «Выход»: куда ведут и x здания до полуметра."""
    out = []
    for e in b.elements("exit_sign"):
        if e["name"].startswith("«Выход»"):
            out.append(
                (e["name"].split("к ")[1], round((e["pos"][0] - synth.SHIFT[0]) / 500) * 500)
            )
    return sorted(out, key=lambda q: q[1])


def test_every_way_out_has_its_sign_and_an_emergency_lamp(exits: dict[str, Built]) -> None:
    """Вторая лестница — через тамбур: указатель есть и над дверью в него, обратно — нет."""
    b = exits["two_stairs"]
    assert _exit_signs(b) == [
        ("«Лестничная клетка»", 3000),
        ("«Тамбур»", 18000),
        ("«ЛК-2.1»", 19500),
    ]
    corridor = _rooms(b)["Коридор"]
    assert corridor["exit_to_emergency_mm"] < 3500 and corridor["lights"] > 0, corridor
    both = _rooms(exits["both_ends"])["Коридор"]
    assert both["exit_to_emergency_mm"] < 3500 and both["emergency"] >= 2, both


def test_a_way_through_an_unnamed_room_is_still_a_way(exits: dict[str, Built]) -> None:
    b = exits["unnamed_airlock"]
    assert _exit_signs(b) == [("«помещению без названия»", 18000)]
    (remark,) = [i["message"] for i in b.cand["issues"] if i["code"] == "mop_room_unnamed"]
    assert "на пути к лестнице" in remark
    assert "mop_exit_not_found" not in b.codes()


def test_a_stair_without_a_door_is_a_remark(exits: dict[str, Built]) -> None:
    b = exits["no_door"]
    assert _exit_signs(b) == []
    assert {"mop_stair_no_door", "mop_exit_not_found"} <= b.codes()
    assert not {"mop_stair_no_door", "mop_exit_not_found"} & exits["both_ends"].codes()


def test_a_stair_merged_with_the_corridor_is_a_remark(exits: dict[str, Built]) -> None:
    b = exits["merged_stair"]
    assert "mop_stair_merged" in b.codes() and "mop_stair_merged" not in exits["two_stairs"].codes()
    assert sorted(r["kind"] for r in _rooms(b).values()) == ["corridor", "stair"]
    # до второй, отдельной лестницы путь как обычно: указатель, аварийный светильник, без замечаний
    assert _exit_signs(b) == [("«ЛК-2.1»", 19500)] and "mop_stair_no_door" not in b.codes()
    (corridor,) = [r for r in _rooms(b).values() if r["kind"] == "corridor"]
    assert corridor["exit_to_emergency_mm"] < 3500, corridor


def test_a_hall_with_a_stair_inside_leads_on_to_the_next_stair(exits: dict[str, Built]) -> None:
    b = exits["stair_hall"]
    assert _exit_signs(b) == [("«Лестничная клетка»", 3000), ("«Лестнично-лифтовой холл»", 5500)]
    assert "mop_stair_no_door" not in b.codes()


def test_an_airlock_never_leads_back(exits: dict[str, Built]) -> None:
    """Два тамбура подряд: из первого — ко второму, а не в коридор к дальней лестнице."""
    assert _exit_signs(exits["two_airlocks"]) == [
        ("«Лестничная клетка»", 3000),
        ("«Тамбур 1»", 16500),
        ("«Тамбур 2»", 18000),
        ("«ЛК-2.1»", 19500),
    ]
    for name, first in (
        ("merged_then_airlocks", "Тамбур 1"),
        ("merged_then_hall", "Лифтовой холл"),
    ):
        want = [(f"«{first}»", 16500), ("«Тамбур 2»", 18000), ("«ЛК-2.1»", 19500)]
        assert _exit_signs(exits[name]) == want, name


def test_a_hall_between_two_stairs_shows_both(exits: dict[str, Built]) -> None:
    b = exits["hall_between_stairs"]
    assert _exit_signs(b) == [
        ("«Лестничная клетка»", 3000),
        ("«Тамбур»", 18000),
        ("«ЛК-2.1»", 19500),
    ]
    assert _rooms(b)["Лифтовой холл"]["exit_to_emergency_mm"] < 3500


def test_a_loggia_on_the_way_to_the_stair_has_a_sign(exits: dict[str, Built]) -> None:
    assert _exit_signs(exits["loggia"]) == [("«Переходная лоджия»", 18000), ("«ЛК-2.1»", 19500)]


def test_a_wc_has_no_exit_sign(exits: dict[str, Built]) -> None:
    assert _exit_signs(exits["wc"]) == [("«Лестничная клетка»", 3000)]


def test_a_zone_needs_a_door_of_its_own_and_a_wc_is_not_a_zone(exits: dict[str, Built]) -> None:
    for name in ("merged_zone", "wc"):
        assert not _at(exits[name], "exit_sign", "Зона безопасности"), name
    assert "mop_zone_no_sign" in exits["merged_zone"].codes()
    assert "mop_zone_no_sign" not in exits["wc"].codes()


def test_a_lift_shaft_is_not_lit(exits: dict[str, Built]) -> None:
    b = exits["lift"]
    assert set(_rooms(b)) == {"Лестничная клетка", "Коридор"}
    assert _exit_signs(b) == [("«Лестничная клетка»", 3000)]


def test_a_hydrant_far_from_the_corridor_is_a_remark(exits: dict[str, Built]) -> None:
    assert "mop_hydrant_far" in exits["far_labels"].codes()
    assert "mop_hydrant_far" not in exits["both_ends"].codes()


def test_the_emergency_net_starts_only_at_labelled_risers(exits: dict[str, Built]) -> None:
    b = exits["two_niches"]
    assert "em_riser_far" in b.codes() and "em_riser_not_shown" not in b.codes()
    starts = {
        q["pts"][0][0] - synth.SHIFT[0]
        for q in b.lines("E-EO-EM")
        if q["pts"][0][:2] == q["pts"][-1][:2] and q["pts"][0][2] == 2000.0
    }
    assert starts and max(starts) < NICHE[1], starts


def test_the_riser_of_the_own_section_is_taken(exits: dict[str, Built]) -> None:
    b = exits["own_riser_farther"]
    assert not {"em_riser_not_shown", "em_riser_far", "mop_light_unreached"} & b.codes()


def test_a_niche_cut_off_from_the_riser_feeds_itself(exits: dict[str, Built]) -> None:
    """И когда подпись СПЗ далеко, и когда она близко по прямой, но за глухой стеной."""
    for name in ("cut_off_niche", "riser_behind_the_wall"):
        b = exits[name]
        assert "em_riser_not_shown" in b.codes(), name
        assert not {"em_riser_far", "mop_light_unreached"} & b.codes(), name


# ---------- выключатели и коробки
def test_switches_have_lines_of_their_nets(scenes: dict[str, Built]) -> None:
    b = scenes["closet"]
    spots = {(round(x), round(y)) for x, y, _z in _at(b, "switch_mop")}
    down = {
        layer: {
            (round(q["pts"][0][0] - synth.SHIFT[0]), round(q["pts"][0][1] - synth.SHIFT[1]))
            for q in b.lines(layer)
            if q["pts"][0][2] == 900.0 and q["pts"][0][:2] == q["pts"][-1][:2]
        }
        for layer in ("E-EO-MOP", "E-EO-EM")
    }
    assert all(len(v) == 1 for v in down.values()), down
    assert down["E-EO-MOP"] | down["E-EO-EM"] == spots


def test_a_stair_riser_has_a_box_at_each_tap(scenes: dict[str, Built]) -> None:
    b = scenes["stair"]
    boxes = _at(b, "junction_box", "ЛК-1.1")
    lamps = _at(b, "light_mop", "ЛК-1.1") + _at(b, "light_em", "ЛК-1.1")
    assert sorted(z for *_xy, z in boxes) == sorted(z for *_xy, z in lamps)


# ---------- названия помещений
@pytest.mark.parametrize(
    ("name", "kind", "stair"),
    [
        ("Лестничная клетка", "stair", True),
        ("ЛК-4.1", "stair", True),
        ("ЛК-А", "stair", True),
        ("ЛК", "stair", True),
        ("Лестничная клетка с тамбуром", "stair", True),
        ("Лестнично-лифтовой холл", "hall", True),
        ("Тамбур лестничной клетки", "airlock", False),
        ("Лифтовой холл", "hall", False),
        ("Лифт", "unlit", False),
        ("Лифт для пожарных", "unlit", False),
        ("Пассажирский лифт", "unlit", False),
        ("Шахта дымоудаления", "unlit", False),
        ("Машинное помещение лифта", "other", False),
        ("Холл (лифт)", "hall", False),
        ("Вестибюль (лифт)", "hall", False),
        ("Лифт-холл", "hall", False),
        ("Коридор у шахты лифта", "corridor", False),
        ("Шахта дымоудаления коридора", "unlit", False),
        ("Помещение ревизии", "tech", False),
        ("Санузел МГН", "other", False),
    ],
)
def test_what_a_room_is_by_its_name(name: str, kind: str, stair: bool) -> None:
    site: Any = SimpleNamespace(
        p=load_params(), rooms_of=lambda _c: [SimpleNamespace(name=name)], panel_rooms=set()
    )
    site.is_stair = lambda n: Site.is_stair(site, n)
    assert (Site.mop_kind(site, 1), Site.is_stair(site, name)) == (kind, stair)


@pytest.mark.parametrize(
    ("name", "zone"),
    [
        ("Зона безопасности МГН", True),
        ("Лифтовой холл с зоной безопасности", True),
        ("Тамбур-шлюз с зоной ПБЗ", True),
        ("Пожаробезопасная зона", True),
        ("Безопасная зона 1 типа", True),
        ("Санузел МГН", False),
        ("Зона отдыха", False),
    ],
)
def test_what_is_a_safe_zone_by_its_name(name: str, zone: bool) -> None:
    rx = load_params().text("mop_zone_regex")
    assert bool(re.search(rx, name, re.IGNORECASE)) == zone


# ---------- ось помещения и места светильников
Rect = tuple[float, float, float, float]


def _plain(*rects: Rect, hole: Rect | None = None, lift: Rect | None = None) -> Mop:
    """Помещение из прямоугольников на настоящей сетке трасс; hole — вырез, lift — шахта лифта."""
    mp = load_mep_params(None)
    gr = make_grid(mp.num("grid_room_mm"), 30000.0, 30000.0)

    def cells(r: Rect) -> tuple[slice, slice]:
        x0, y0, x1, y1 = (int(v / gr.step) for v in r)
        return slice(y0, y1), slice(x0, x1)

    lab = np.zeros((gr.ny, gr.nx), dtype=np.int32)
    for r in rects:
        lab[cells(r)] = 1
    if hole is not None:
        lab[cells(hole)] = 0
    shaft = np.zeros(lab.shape, dtype=np.bool_)
    lifts = []
    if lift is not None:
        shaft[cells(lift)] = True
        lifts = [SimpleNamespace(comp=1, area_m2=shaft.sum() * gr.step**2 / 1e6)]
    area = float((lab == 1).sum()) * gr.step**2 / 1e6
    m: Any = SimpleNamespace(
        gr=gr,
        lab=lab,
        comps={1: Comp(1, area, (0.0, 0.0), (0, 0, 0, 0), kind="mop")},
        apts={},
        foot=np.ones(lab.shape, dtype=np.bool_),
        lift_mask=shaft,
        lifts=lifts,
    )
    rg = route.build_grid(m, [], mp)
    mop = Mop.__new__(Mop)
    site: Any = SimpleNamespace(m=m, rg=rg, p=load_params())
    mop.s = site
    mop.trays = []
    return mop


def _lamps(mop: Mop, need: int) -> tuple[Axis, list[tuple[float, float]]]:
    axis = mop._axis(1)
    return axis, [geo.node_xy(mop.s.rg, n) for n in mop._places(axis, need)]


@pytest.mark.parametrize("width", [1200.0, 1500.0, 1800.0, 2400.0])
def test_a_straight_corridor_has_no_turns(width: float) -> None:
    axis, lamps = _lamps(_plain((1000.0, 1000.0, 15000.0, 1000.0 + width)), 4)
    assert axis.turns == [] and len(axis.branches) == 1
    assert len({y for _x, y in lamps}) == 1, "светильники — в один ряд"


def test_a_corner_and_a_crossing_are_turns() -> None:
    ell, _ = _lamps(_plain((1000.0, 1000.0, 15000.0, 2500.0), (1000.0, 1000.0, 2500.0, 9000.0)), 5)
    ((x, y),) = ell.turns
    assert geo.dist((x, y), (1750.0, 1750.0)) < 500.0
    tee, _ = _lamps(
        _plain((1000.0, 1000.0, 21000.0, 2500.0), (14000.0, 1000.0, 15500.0, 7000.0)), 6
    )
    ((x, y),) = tee.turns
    assert geo.dist((x, y), (14750.0, 1750.0)) < 500.0


@pytest.mark.parametrize(
    "size", [(1000.0, 1000.0), (1500.0, 1500.0), (3000.0, 3000.0), (5000.0, 4000.0)]
)
def test_a_lamp_does_not_touch_the_wall(size: tuple[float, float]) -> None:
    w, h = size
    mop = _plain((1000.0, 1000.0, 1000.0 + w, 1000.0 + h))
    _axis, lamps = _lamps(mop, max(2, round(w * h / 2.9e6)))
    assert len(lamps) >= 2
    for x, y in lamps:
        assert min(x - 1000.0, 1000.0 + w - x, y - 1000.0, 1000.0 + h - y) >= 200.0, lamps


def test_a_wide_hall_is_lit_all_over() -> None:
    mop = _plain((1000.0, 1000.0, 13000.0, 10000.0))
    axis, lamps = _lamps(mop, 17)
    assert len(lamps) == 17 and axis.turns == []
    assert min(geo.dist(a, b) for a, b in itertools.combinations(lamps, 2)) > 1500.0
    far = max(min(geo.dist((x, y), q) for q in lamps) for x, y in mop.s.rg.xy[::50])
    assert far < 2500.0


def test_the_lift_shaft_inside_a_hall_needs_no_light() -> None:
    hall = Room(1, "hall", "Лифтовой холл")
    plain = _plain((1000.0, 1000.0, 7000.0, 3500.0))
    merged = _plain((1000.0, 1000.0, 7000.0, 6000.0), lift=(1000.0, 3500.0, 7000.0, 6000.0))
    assert merged.lamps_needed(hall) == plain.lamps_needed(hall)
    assert len(_lamps(merged, 3)[1]) == len(_lamps(plain, 3)[1]) == 3


def test_leaves_of_one_door_are_one_way() -> None:
    def ways(*spans: tuple[float, float]) -> list[tuple[float, float]]:
        doors = [Door(str(i), (a, 0.0), (b, 0.0)) for i, (a, b) in enumerate(spans)]
        m = SimpleNamespace(door_links=[DoorLink(d, 1, 2) for d in doors])
        site: Any = SimpleNamespace(m=m, p=load_params())
        return [(w.mid[0], w.width) for _a, _b, w in _links(site)]

    assert ways((0.0, 700.0), (1400.0, 720.0)) == [(700.0, 1400.0)], "двустворчатая"
    assert ways((0.0, 800.0), (1400.0, 2200.0)) == [(400.0, 800.0), (1800.0, 800.0)], "две двери"


def test_too_much_light_for_the_room_is_a_remark(tmp_path: Path) -> None:
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text("utf-8"))
    raw["mop_lux"]["value"]["corridor"] = 3000
    params = tmp_path / "params.json"
    params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    b = _build(tmp_path, _write(tmp_path, room=OTHER), "--params", str(params))
    assert "mop_lamps_short" in b.codes()
