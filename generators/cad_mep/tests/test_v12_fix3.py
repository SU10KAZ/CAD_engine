"""v12, правки по ответам владельца: квартиры -> системы VZH/MO по реестру, К1 в шахтах ВК квартир,
ДП до единственного лифтового холла."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from cad_mep import aptpos
from cad_mep.errors import MepError
from cad_mep.params import load_params
from cad_mep.risers import RiserEntry, parse_risers
from cad_mep.rooms import Apartment
from cad_mep.systems import Planner
from tests.test_vent_smoke import REGISTRY, Built, _build, _info, _row

# синтетика: «Кв 1011» -> 1
NUMBER_RX: dict[str, object] = {"vent_apt_number_regex": "^\\D*101(\\d{1,2})$"}


def _planner(floor_no: int | None = 14) -> Planner:
    return cast(Planner, SimpleNamespace(p=load_params(), floor_no=floor_no))


def _entry(note: str | None) -> RiserEntry:
    return RiserEntry("VZH", "В-1", None, "own", 1, None, "ИОС", note)


def _apt(number: str) -> Apartment:
    return Apartment(1, number, "", None, [])


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        ("кв 1-3. Раб.+рез. установки на кровле", (1, 2, 3)),
        ("Кв 4-6, 4275 м3/ч Шахта S25", (4, 5, 6)),
        ("Местный отсос, кровля. Кв 1-3, 3735 м3/ч", (1, 2, 3)),
        ("КВ. 2, 5", (2, 5)),
        ("кв 1, 3-4", (1, 3, 4)),
        ("квартиры без номеров", None),
        ("кв 3146", None),
        (None, None),
    ],
)
def test_note_positions(note: str | None, expected: tuple[int, ...] | None) -> None:
    assert aptpos.note_positions(_planner(), _entry(note)) == expected


def test_field_wins_over_note() -> None:
    e = RiserEntry("VZH", "В-1", None, "own", 1, None, None, "кв 1-3", apt_positions=(7,))
    assert aptpos.entry_positions(_planner(), e) == ((7,), False)
    assert aptpos.entry_positions(_planner(), _entry("кв 1-3")) == ((1, 2, 3), True)


@pytest.mark.parametrize(
    ("number", "floor_no", "expected"),
    [("Кв 3146", 14, 6), ("Кв 3141", 14, 1), ("Кв 3146", 15, None), ("Кв 3146", None, None)],
)
def test_apt_position(number: str, floor_no: int | None, expected: int | None) -> None:
    assert aptpos.apt_position(_planner(floor_no), _apt(number)) == expected


def test_registry_apt_positions_field() -> None:
    row = {
        "system": "VZH",
        "mark": "В-1",
        "dn_mm": None,
        "role": "own",
        "count": 1,
        "shaft_id": None,
        "source": None,
        "note": None,
    }
    doc = {"schema": "cad_risers.v1", "risers": [{**row, "apt_positions": [3, 1, 3]}]}
    got = parse_risers(doc)[0]
    assert got.apt_positions == (1, 3)
    assert got.to_json()["apt_positions"] == [1, 3]
    assert "apt_positions" not in parse_risers({**doc, "risers": [row]})[0].to_json()
    for bad in ([], [0], ["1"], [True], "1-3", [100]):
        with pytest.raises(MepError):
            parse_risers({**doc, "risers": [{**row, "apt_positions": bad}]})


def _marks(b: Built, key: str) -> dict[str, str]:
    """Номер квартиры -> марка системы."""
    out: dict[str, str] = {}
    for info in b.res.per_apt.values():
        row = info.get(key)
        if isinstance(row, dict):
            out[str(info["number"])] = str(row["mark"])
    return out


def _registry(**extra: dict[str, object]) -> list[dict[str, object]]:
    rows = [r for r in REGISTRY if r["system"] not in ("VZH", "MO")]
    rows += [
        {**_row("VZH", "В-1", floors=[2, 14]), **extra.get("b1", {})},
        {**_row("VZH", "В-2", floors=[2, 14]), **extra.get("b2", {})},
        {**_row("MO", "МО-1"), **extra.get("m1", {})},
        {**_row("MO", "МО-2"), **extra.get("m2", {})},
    ]
    return rows


def test_apartments_follow_registry_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _registry(
        b1={"apt_positions": [1, 2]},
        b2={"apt_positions": [3]},
        m1={"apt_positions": [3]},
        m2={"apt_positions": [1, 2]},
    )
    b = _build(tmp_path, monkeypatch, rows=rows, hall=True, overrides=NUMBER_RX)
    vzh = _marks(b, "vent_vzh")
    assert (vzh["Кв 1011"], vzh["Кв 1012"], vzh["Кв 1013"]) == ("В-1", "В-1", "В-2")
    mo = _marks(b, "vent_mo")
    assert (mo["Кв 1011"], mo["Кв 1012"], mo["Кв 1013"]) == ("МО-2", "МО-2", "МО-1")
    # Кв 1014 не названа ни в одной группе: ближайшая система и вопрос к документации
    assert "Кв 1014" in vzh and "Кв 1014" in mo
    missing = b.issues("vent_apt_not_in_registry")
    assert len(missing) == 2 and all("Кв 1014" in m for m in missing)
    assert b.issues("vent_assignment_by_distance") == []
    assert b.issues("vent_apt_positions_from_note") == []


def test_positions_from_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _registry(
        b1={"note": "кв 1-2. Раб.+рез."},
        b2={"note": "Кв 3, 4 3735 м3/ч"},
    )
    b = _build(tmp_path, monkeypatch, rows=rows, hall=True, overrides=NUMBER_RX)
    vzh = _marks(b, "vent_vzh")
    assert (vzh["Кв 1011"], vzh["Кв 1012"], vzh["Кв 1013"], vzh["Кв 1014"]) == (
        "В-1",
        "В-1",
        "В-2",
        "В-2",
    )
    assert len(b.issues("vent_apt_positions_from_note")) == 1  # MO без примечаний — не считается
    assert b.issues("vent_apt_not_in_registry") == []


def test_unparsed_number_falls_back_to_distance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _registry(b1={"apt_positions": [1, 2]}, b2={"apt_positions": [3, 4]})
    b = _build(tmp_path, monkeypatch, rows=rows, hall=True)  # номер «Кв 101k» этаж 14 не даёт
    assert len(_info(b, "vent_vzh")) == 4
    assert len(b.issues("vent_apt_number_unparsed")) >= 4
    assert b.issues("vent_apt_not_in_registry") == []


def test_without_positions_assignment_by_distance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, rows=_registry(), hall=True, overrides=NUMBER_RX)
    assert len(b.issues("vent_assignment_by_distance")) == 1
    assert b.issues("vent_apt_not_in_registry") == []


def test_dp_single_lobby_takes_long_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # шахта ДП-1 в синтетике в самом холле (путь 0): отрицательный предел даёт «дальше предела»
    only: dict[str, object] = {
        "smoke_dp_max_stub_mm": -1,
        "smoke_dp_single_room_max_stub_mm": 100000,
    }
    b = _build(tmp_path, monkeypatch, hall=True, overrides=only)
    assert [ln for ln in b.lines("M-PD-DP") if ln.kind == "route"]
    assert not any("ДП-1" in m for m in b.issues("smoke_dp_target_not_found"))
    assert len(b.issues("smoke_dp_stub_long")) == 1
    tight: dict[str, object] = {"smoke_dp_max_stub_mm": -1, "smoke_dp_single_room_max_stub_mm": -1}
    t = _build(tmp_path / "t", monkeypatch, hall=True, overrides=tight)
    assert any("ДП-1" in m for m in t.issues("smoke_dp_target_not_found"))
    assert t.issues("smoke_dp_stub_long") == []


def test_k1_risers_in_apartment_shafts_without_registry_k1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    assert len(b.issues("k1_risers_from_apt_shafts")) == 1
    tagged = [
        r
        for rows in b.res.shaft_risers.values()
        for r in rows
        if r["system"] == "K1" and str(r["mark"]).startswith("Ст К1-")
    ]
    assert tagged and all(r["role"] == "own" for r in tagged)
    risers = [ln for ln in b.lines("M-VK-K1") if ln.kind == "riser"]
    assert len(risers) == len(tagged)
    # стояк — в каждой шахте ВК, лежащей в квартире (с приборами или без)
    apt_shafts = [
        s
        for s in b.pl.m.shafts
        if "ВК" in s.systems and s.place == "apartment" and s.contour_status == "found"
    ]
    assert apt_shafts and len(tagged) == len(apt_shafts)
    assert b.issues("k1_apt_unreachable") == []


def test_registry_k1_is_used_as_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [*REGISTRY, _row("K1", "К1.1", dn_mm=110)]
    b = _build(tmp_path, monkeypatch, rows=rows, hall=True)
    assert b.issues("k1_risers_from_apt_shafts") == []
