"""cad_mep.v13: правки по аудиту стр. 82 (узлы учёта, отопление, ДП, НО, шахты, К1, зазоры)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from cad_mep.result import NodeMark
from tests.test_generator import ELEVATION, SLAB_BOTTOM, TIER2
from tests.test_vent_smoke import REGISTRY, Built, _build

VENT_AXIS_Z = ELEVATION + SLAB_BOTTOM - 150  # низ плиты минус vent_axis_below_slab_mm


def _meters(b: Built) -> list[NodeMark]:
    return [n for n in b.res.nodes if n.kind == "meter"]


# ---------- 1. узел учёта воды за потолком коридора
def test_meter_in_corridor_ceiling_per_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch)
    meters = _meters(b)
    assert meters and {n.z for n in meters} == {ELEVATION + TIER2}
    assert {n.label for n in meters} == {"В1", "Т3"}
    apts = {n.apt for n in meters}
    assert len(meters) == 2 * len(apts)  # отдельный узел на В1 и на Т3
    for n in meters:
        a = n.apt
        assert a is not None
        # узел — со стороны МОП: дальше от квартиры, чем точка ввода внутри неё
        entry_xy = b.pl.entry[a][1]
        mop_xy = b.pl.node_xy(b.pl.entry[a][2])
        assert math.hypot(n.xy[0] - mop_xy[0], n.xy[1] - mop_xy[1]) < math.hypot(
            n.xy[0] - entry_xy[0], n.xy[1] - entry_xy[1]
        )
    # сброса на 1000 нет; вертикаль у ввода — одним отрезком с яруса 2 до разводки квартиры
    z_all = {
        round(p[2]) for ln in b.res.lines if ln.layer in ("M-VK-V1", "M-VK-T3") for p in ln.pts
    }
    assert ELEVATION + 1000 not in z_all
    z_apt = b.pl.zf + b.pl.p.num("wapt_z_above_floor_mm")
    for layer in ("M-VK-V1", "M-VK-T3"):
        assert any(
            ln.layer == layer
            and len(ln.pts) == 2
            and ln.pts[0][2] == b.pl.z_tier2
            and ln.pts[1][2] == z_apt
            for ln in b.res.lines
        )


def test_meter_apartment_wall_keeps_old_behaviour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, overrides={"meter_place": "apartment_wall"})
    meters = _meters(b)
    assert meters and {n.z for n in meters} == {ELEVATION + 1000}
    assert len(meters) == len({n.apt for n in meters})  # один узел на квартиру
    elev = b.cand["elevation"]
    assert isinstance(elev, dict)
    levels = elev["levels_mm"]
    assert isinstance(levels, dict) and levels["meter_m"] == ELEVATION + 1000


# ---------- 2. отопление в стяжке
def test_heating_axis_in_screed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build(tmp_path, monkeypatch)
    z_heat = ELEVATION - 55
    beams = [ln for ln in b.res.lines if ln.layer in ("M-OV-T1", "M-OV-T2") and ln.kind != "riser"]
    assert beams and {p[2] for ln in beams for p in ln.pts} == {z_heat}
    # ось в пироге пола: выше верха плиты (пол − конструкция пола) и ниже чистого пола
    finish = b.pl.levels.floor_finish_mm
    assert finish is not None and ELEVATION - finish < z_heat < ELEVATION
    heat = [n for n in b.res.nodes if n.system == "heating" and n.layer == "M-NODE"]
    assert heat and {n.z for n in heat} == {z_heat}


# ---------- 3. подпор ДП за потолком
def test_dp_horizontals_on_duct_axis_valve_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    dp = [ln for ln in b.res.lines if ln.layer == "M-PD-DP" and ln.kind == "route"]
    assert dp
    valve_z = ELEVATION + 2500
    for ln in dp:
        flat = [p for p in ln.pts if p[2] != VENT_AXIS_Z]
        assert all(p[2] == valve_z for p in flat)
        if flat:  # вертикаль у клапана: общий xy у отметки клапана и оси
            assert len(ln.pts) >= 3 and ln.pts[0][2] == valve_z and ln.pts[1][2] == VENT_AXIS_Z
            assert ln.pts[0][:2] == ln.pts[1][:2]
    risers = [n for n in b.res.nodes if n.layer == "M-RISER" and n.system == "smoke"]
    valves = [n for n in b.res.nodes if n.kind == "valve_nz" and n.system == "smoke"]
    assert any(n.z == valve_z for n in valves)  # клапан ДП остался на своей отметке
    for ln in dp:
        if ln.pts[0][2] == valve_z:  # вертикаль начинается в точке стояка после разноса
            assert any(
                math.hypot(n.xy[0] - ln.pts[0][0], n.xy[1] - ln.pts[0][1]) < 1.0 for n in risers
            )
    assert not [
        n for n in b.res.nodes if n.kind == "grille" and n.system == "smoke" and n.z == valve_z
    ]


# ---------- 4. клапан НО на оси сборного воздуховода
def test_no_valve_on_duct_axis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{**r, "valve": "NO"} if r["system"] in ("VZH", "MO") else r for r in REGISTRY]
    b = _build(tmp_path, monkeypatch, rows=rows, hall=True)
    nos = [n for n in b.res.nodes if n.kind == "valve_no"]
    assert nos and {n.z for n in nos} == {VENT_AXIS_Z}
    assert "NO" not in b.pl.p.num_map("valve_z_mm")
