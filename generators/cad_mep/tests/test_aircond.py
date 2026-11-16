"""Кондиционирование: фреон от технической ниши до ввода над дверью и дренаж конденсата."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from ezdxf.entities.circle import Circle
from ezdxf.filemanagement import readfile

from cad_mep.params import DEFAULT_PARAMS_PATH
from tests import synth
from tests.test_generator import ELEVATION, FOLDER, SLAB_BOTTOM, _run

AXIS_BELOW_SLAB = 125  # ac_axis_below_slab_mm
DOOR_TOP, OVER_DOOR, STUB = 2420, 150, 300  # ac_door_top_mm, ac_over_door_gap_mm, ac_apt_stub_mm
UNIT_CONN, DRAIN_START = 500, 200  # ac_unit_conn_mm, ac_drain_start_above_floor_mm
# дверь ниши: стена HALL_X, проём y 5550..6450; ниша — к западу от неё
NICHE_X1 = synth.HALL_X + synth.SHIFT[0]
NICHE_Y0, NICHE_Y1 = 5060 + synth.SHIFT[1], 6940 + synth.SHIFT[1]
# входные двери: по x — 9000 и 15000 (центр проёма), по y — 5000 (юг) и 7000 (север)
DOOR_X = {9000.0 + synth.SHIFT[0], 15000.0 + synth.SHIFT[0]}
END_Y = {5000.0 - STUB + synth.SHIFT[1], 7000.0 + STUB + synth.SHIFT[1]}


def _build(tmp_path: Path, floor: synth.Floor, overrides: dict[str, object] | None = None) -> Path:
    files = synth.write_inputs(floor, tmp_path / "in")
    params: Path | None = None
    if overrides:
        raw = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
        for key, value in overrides.items():
            raw[key]["value"] = value
        params = tmp_path / "params.json"
        params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    proc = _run(files, tmp_path / "out", params=params)
    assert proc.returncode == 0, proc.stderr
    return tmp_path / "out" / "views" / FOLDER


@pytest.fixture(scope="module")
def niche_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # ниша синтетики мала: шаг блоков допускается сжать до 0,3 м (по умолчанию он не меньше 0,9 м)
    return _build(
        tmp_path_factory.mktemp("niche"),
        synth.build_floor(niche=True),
        {"ac_unit_spacing_min_mm": 300},
    )


def _polylines(out: Path, layer: str) -> list[list[list[int]]]:
    data: dict[str, Any] = json.loads((out / "routes3d.json").read_text(encoding="utf-8"))
    return [row["pts"] for row in data["polylines"] if row["layer"] == layer]


def _issues(out: Path) -> dict[str, list[str]]:
    data = json.loads((out / "candidate.json").read_text(encoding="utf-8"))
    codes: dict[str, list[str]] = {}
    for i in data["issues"]:
        codes.setdefault(i["code"], []).append(i["message"])
    return codes


def test_freon_one_line_per_apartment_ends_over_door(niche_out: Path) -> None:
    """Линия на квартиру: ось под плитой, у двери опуск на верх двери + зазор, заглушка 300 мм."""
    lines = _polylines(niche_out, "M-KV-FR")
    assert len(lines) == 4
    z_axis = SLAB_BOTTOM - AXIS_BELOW_SLAB
    z_door = DOOR_TOP + OVER_DOOR
    ends = set()
    for pts in lines:
        assert pts[-1][2] == pts[-2][2] == z_door
        assert pts[-3][2] == z_axis
        assert pts[0][2] == UNIT_CONN and pts[1][2] == z_axis  # подъём от блока до оси короба
        # ниже оси - только утки под водой и пожаркой МОП (v16.6: фреон ниже по приоритету)
        assert max(p[2] for p in pts[1:-2]) == z_axis
        ends.add((pts[-1][0], pts[-1][1]))
    assert len(ends) == 4
    assert {x for x, _ in ends} == {round(x) for x in DOOR_X}
    assert {y for _, y in ends} == {round(y) for y in END_Y}  # 300 мм за осью проёма, в квартиру


def test_freon_units_in_niche(niche_out: Path) -> None:
    """Блоки (узлы на отметке присоединения) — внутри ниши, по одному на квартиру."""
    doc = readfile(str(niche_out / "mep_routes.dxf"))
    units = [
        e
        for e in doc.modelspace()
        if isinstance(e, Circle)
        and e.dxf.layer == "M-NODE"
        and round(e.dxf.center.z) == ELEVATION + UNIT_CONN
    ]
    assert len(units) == 4
    for e in units:
        x, y = e.dxf.center.x, e.dxf.center.y
        assert synth.SHIFT[0] < x < NICHE_X1 and NICHE_Y0 < y < NICHE_Y1


def test_drain_falls_to_assumed_riser(niche_out: Path) -> None:
    """Стояка DRK в реестре нет: свой стояк в нише, дренаж идёт с уклоном вниз к нему."""
    codes = _issues(niche_out)
    assert "ac_drain_riser_assumed" in codes
    drains = _polylines(niche_out, "M-KV-DR")
    risers = [p for p in drains if len(p) == 2 and p[0][:2] == p[1][:2] and p[0][2] != p[1][2]]
    routes = [p for p in drains if p not in risers]
    assert len(risers) == 1 and routes
    stack = tuple(risers[0][0][:2])
    zs = [p[2] for pts in routes for p in pts]
    assert max(zs) == DRAIN_START
    low = min(zs)
    assert low < DRAIN_START
    for pts in routes:
        z = [p[2] for p in pts]
        assert z == sorted(z) or z == sorted(z, reverse=True)  # без пилы
    ends_low = [tuple(p[:2]) for pts in routes for p in pts if p[2] == low]
    assert stack in ends_low  # самая низкая точка — у стояка


def test_crowded_niche_is_reported(niche_out: Path) -> None:
    """В нише синтетики четыре блока не помещаются с шагом по умолчанию: замечание, блоки есть."""
    codes = _issues(niche_out)
    assert "ac_niche_crowded" in codes
    assert "ac_size_unknown" in codes and "ac_ei_box" in codes
    lines = _polylines(niche_out, "M-KV-FR")
    assert len(lines) == 4


def test_no_niche_no_freon(tmp_path: Path) -> None:
    """Подписи ниши на плане нет: замечание ac_source_not_found, ни одной линии M-KV-FR."""
    out = _build(tmp_path, synth.build_floor())
    assert "ac_source_not_found" in _issues(out)
    assert _polylines(out, "M-KV-FR") == []
    assert _polylines(out, "M-KV-DR") == []
