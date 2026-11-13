"""Вентиляция квартир и МОП (aptvent), дымоудаление и подпор (smoke) на синтетическом этаже."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from cad_mep import pipeline
from cad_mep.params import DEFAULT_PARAMS_PATH
from cad_mep.result import Line3D, Result
from cad_mep.systems import Planner
from tests import synth
from tests.test_generator import ELEVATION, FOLDER, SLAB_BOTTOM

JsonObj = dict[str, object]

AXIS_Z = ELEVATION + SLAB_BOTTOM - 150  # низ плиты минус vent_axis_below_slab_mm
DIP_MM = 250  # утка: vent_duct_h_mm 200 + vent_tier_gap_mm 50
# шахты синтетического этажа по порядку: ПД, ДУ — на северной стене у западного торца; ОВ — у
# восточного торца; ВК, ОВ — на южной стене; последняя — канализационная в квартире
LABELS = ("ПД", "ДУ", "ОВ", "ВК", "ОВ", "ВК")


def _row(system: str, mark: str, role: str = "own", **extra: object) -> JsonObj:
    return {
        "system": system,
        "mark": mark,
        "dn_mm": None,
        "role": role,
        "count": 1,
        "shaft_id": None,
        "source": "ИОС (тест)",
        "note": None,
        **extra,
    }


REGISTRY = [
    _row("V1", "В1.1.1", dn_mm=50),
    _row("T3", "Т3.1.1", dn_mm=50),
    _row("VZH", "В-1", floors=[2, 14], section_mm=[400, 200]),
    _row("VZH", "В-2", floors=[2, 14], d_mm=250),
    _row("VZH", "В-3", "transit", floors=[15, 28]),
    _row("MO", "МО-1"),
    _row("MO", "МО-2"),
    _row("VMOP", "ВМ-1", serves="corridor"),
    _row("DU", "ДУ-1", serves="corridor"),
    _row("DP", "ДП-1", serves="lobby_pbz"),
    _row("DP", "ДП-2", serves="tambour"),
    _row("KDU", "КДУ-1"),
]


@dataclass
class Built:
    res: Result
    cand: JsonObj
    pl: Planner

    def issues(self, code: str) -> list[str]:
        return [i.message for i in self.res.issues if i.code == code]

    def lines(self, layer: str) -> list[Line3D]:
        return [ln for ln in self.res.lines if ln.layer == layer]


def _build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[JsonObj] | None = None,
    hall: bool = False,
    overrides: dict[str, object] | None = None,
) -> Built:
    floor = synth.build_floor(shaft_labels=LABELS, hall=hall)
    files = synth.write_inputs(floor, tmp_path / "in")
    reg = tmp_path / "risers.json"
    reg.write_text(
        json.dumps({"schema": "cad_risers.v1", "risers": rows or REGISTRY}, ensure_ascii=False),
        encoding="utf-8",
    )
    params: Path | None = None
    if overrides:
        raw = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
        for key, value in overrides.items():
            raw[key]["value"] = value
        params = tmp_path / "params.json"
        params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    seen: list[tuple[Result, Planner]] = []
    original = Planner.run

    def run(self: Planner) -> Result:
        res = original(self)
        seen.append((res, self))
        return res

    monkeypatch.setattr(Planner, "run", run)
    args = pipeline.Args(
        pdf=files["pdf"],
        page_index=0,
        view_dxf=files["dxf"],
        scale=files["scale"],
        preview=files["preview"],
        params=params,
        out=tmp_path / "out",
        view_folder=FOLDER,
        floor_elevation_mm=ELEVATION,
        floor_height_mm=3300,
        risers=reg,
    )
    pipeline.generate(args)
    cand = json.loads(
        (tmp_path / "out" / "views" / FOLDER / "candidate.json").read_text(encoding="utf-8")
    )
    return Built(seen[-1][0], cand, seen[-1][1])


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    with pytest.MonkeyPatch.context() as mp:
        return _build(tmp_path_factory.mktemp("vs"), mp, hall=True)


def _info(b: Built, key: str) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for info in b.res.per_apt.values():
        row = info.get(key)
        assert row is None or isinstance(row, dict)
        if row is not None:
            out.append(row)
    return out


def test_every_apartment_has_one_vzh_system(built: Built) -> None:
    rows = _info(built, "vent_vzh")
    assert len(rows) == 4
    assert {r["mark"] for r in rows} <= {"В-1", "В-2"}
    assert len(built.issues("vent_assignment_by_distance")) == 1
    assert "В-3" not in built.issues("vent_assignment_by_distance")[0]


def test_grilles_in_kitchens_and_bathrooms(built: Built) -> None:
    for row in _info(built, "vent_vzh"):
        rooms = row["rooms"]
        assert isinstance(rooms, list) and len(rooms) == 2
        assert sorted(str(r)[-1] for r in rooms) == ["3", "4"]  # кухня и санузел
    marks = [n for n in built.res.nodes if n.kind == "grille" and n.system == "vent" and n.room]
    assert len(marks) == 4 * 2 + 4  # VZH: кухня и санузел; MO: кухня


def test_mo_only_kitchens(built: Built) -> None:
    rows = _info(built, "vent_mo")
    assert len(rows) == 4
    for r in rows:
        rooms = r["rooms"]
        assert isinstance(rooms, list) and len(rooms) == 1 and str(rooms[0]).endswith("/3")
    assert len(built.issues("vent_mo_path_assumed")) == 1


def test_transit_riser_has_no_branches(built: Built) -> None:
    leads = [ln for ln in built.lines("M-OV-VZH") if ln.kind == "leadin"]
    used = {str(i["mark"]) for i in _info(built, "vent_vzh")}
    assert len(leads) == len(used) and "В-3" not in used  # транзит В-3 горизонталей не имеет


def test_axis_height_and_sizes(built: Built) -> None:
    for layer in ("M-OV-VZH", "M-OV-MO", "M-OV-VMOP"):
        lines = built.lines(layer)
        assert lines
        for ln in lines:
            if ln.kind in ("route", "leadin"):
                # v16: на пересечениях коробов — «утка» вниз (ductlanes.dip_crossings)
                assert {round(p[2]) for p in ln.pts} <= {AXIS_Z, AXIS_Z - DIP_MM}
                assert round(ln.pts[0][2]) == round(ln.pts[-1][2]) == AXIS_Z
    used = {str(i["mark"]) for i in _info(built, "vent_vzh")}
    sizes = {ln.size for ln in built.lines("M-OV-VZH") if ln.kind == "leadin"}
    assert sizes == {{"В-1": "400x200", "В-2": "Ø250"}[m] for m in used}
    assert all(ln.size is None for ln in built.lines("M-OV-VZH") if ln.kind == "route")
    assert {ln.size for ln in built.lines("M-OV-MO") if ln.kind == "leadin"} == {None}
    assert len(built.issues("vent_section_unknown")) == 2  # MO и VMOP без сечения


def test_vmop_grille_and_no_conflict_by_default(built: Built) -> None:
    assert len(built.issues("vent_mop_grilles_assumed")) == 1
    assert [n for n in built.res.nodes if n.kind == "grille" and n.system == "vent" and not n.room]
    assert built.issues("vent_over_door_conflict") == []
    assert built.issues("vent_no_path") == []


def test_du_stub_and_reach(built: Built, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stubs = [ln for ln in built.lines("M-PD-DU") if ln.kind == "route"]
    assert len(stubs) == 1 and stubs[0].size == "1000x500" and stubs[0].apt is None
    assert {round(p[2]) for p in stubs[0].pts} == {ELEVATION + 2700}
    assert built.issues("smoke_du_reach_exceeded") == []
    tight = _build(tmp_path, monkeypatch, hall=True, overrides={"smoke_du_max_reach_mm": 5000})
    assert tight.issues("smoke_du_reach_exceeded")


def test_dp_with_hall_and_without_target(
    built: Built, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dp = [ln for ln in built.lines("M-PD-DP") if ln.kind == "route"]
    # горизонтали ДП — на оси воздуховодов за потолком; у клапана (отметка 2500) — вертикаль
    assert len(dp) >= 1 and {round(p[2]) for ln in dp for p in ln.pts} == {AXIS_Z, ELEVATION + 2500}
    assert all(len({round(p[2]) for p in ln.pts}) == 1 for ln in dp if ln.pts[0][2] == AXIS_Z)
    assert len(built.issues("smoke_dp_target_not_found")) == 1  # тамбура нет
    assert "ДП-2" in built.issues("smoke_dp_target_not_found")[0]
    assert len(built.issues("smoke_dp_section_unknown")) == 1
    assert len(built.issues("smoke_vertical_only")) == 1
    assert "КДУ-1" in built.issues("smoke_vertical_only")[0]
    plain = _build(tmp_path, monkeypatch, hall=False)  # лифтового холла нет
    assert len(plain.issues("smoke_dp_target_not_found")) == 2
    assert plain.lines("M-PD-DP") == [ln for ln in plain.lines("M-PD-DP") if ln.kind == "riser"]


def test_over_door_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build(tmp_path, monkeypatch, overrides={"vent_door_top_mm": 2800})
    assert len(b.issues("vent_over_door_conflict")) == 4


def test_registry_without_air_systems_has_no_horizontals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, rows=[_row("V1", "В1.1.1", dn_mm=50)])
    assert not [ln for ln in b.res.lines if ln.layer in ("M-OV-VZH", "M-OV-MO", "M-PD-DU")]
