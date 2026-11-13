"""cad_mep.v16: проектные данные cad_design.v1, подбор Ø по СП 60, приборы, ортогональные трассы."""

from __future__ import annotations

from itertools import pairwise

import pytest

from cad_mep import design, pipes
from cad_mep.errors import MepError
from cad_mep.facade import device_lengths
from cad_mep.params import load_params
from cad_mep.route import ortho_simplify

SRC = "ИОС4.1 ПЗ (синтетика)"


def _design(**heating: object) -> design.Design:
    base: dict[str, object] = {
        "supply_c": 80,
        "return_c": 60,
        "apartment_loads_w": {"Кв 1": 6000, "Кв 2": 20000},
        "pipe_series_mm": {"16": 2.2, "20": 2.8, "25": 3.5, "32": 4.4},
        "noise_dba": 30,
    }
    base.update(heating)
    raw = {
        "schema": design.SCHEMA,
        "heating": {k: {"value": v, "source": SRC} for k, v in base.items()},
    }
    return design.parse(raw)


def test_design_requires_source_and_known_fields() -> None:
    with pytest.raises(MepError):
        design.parse({"schema": design.SCHEMA, "heating": {"supply_c": {"value": 80}}})
    with pytest.raises(MepError):
        design.parse({"schema": design.SCHEMA, "heating": {"unknown": {"value": 1, "source": SRC}}})
    with pytest.raises(MepError):
        _design(supply_c=60, return_c=70)  # подача ниже обратки
    d = _design()
    assert d.num("heating", "supply_c") == (80.0, SRC)


def test_allowed_velocity_follows_sp60_table_i1() -> None:
    p = load_params(None)
    # 30 дБА, КМС до 15, шаровые краны — 1,2 м/с; вентили — 1,0
    assert pipes.allowed_velocity(30, 15, "ball", p) == 1.2
    assert pipes.allowed_velocity(30, 15, "regulating", p) == 1.0
    # 33 дБА — строка 30 (не больший уровень), КМС 12 — столбец «до 15»
    assert pipes.allowed_velocity(33, 12, "ball", p) == 1.2
    # нет КМС — самый строгий столбец
    assert pipes.allowed_velocity(25, float("inf"), "regulating", p) == 0.4


def test_feed_is_sized_only_from_project_data() -> None:
    p = load_params(None)
    assert isinstance(pipes.pick_feed("Кв 1", None, p), str)
    no_noise = design.parse(
        {"schema": design.SCHEMA, "heating": {"supply_c": {"value": 80, "source": SRC}}}
    )
    why = pipes.pick_feed("Кв 1", no_noise, p)
    assert isinstance(why, str) and "noise_dba" in why
    pick = pipes.pick_feed("Кв 1", _design(node_zeta=15, node_valves="ball"), p)
    assert isinstance(pick, pipes.PipePick)
    # 6 кВт при 80/60: G ≈ 258 кг/ч; 16×2,2 — 0,74 м/с ≤ 1,2 → наименьшая труба ряда
    assert pick.label == "16×2,2" and pick.velocity_m_s <= pick.allowed_m_s == 1.2
    assert pick.basis["rule"] == pipes.RULE and pick.basis["load_w"] == SRC
    # без данных узла — столбец «до 30», вентили: 0,65 м/с → труба крупнее
    strict = pipes.pick_feed("Кв 1", _design(), p)
    assert isinstance(strict, pipes.PipePick) and strict.outer_mm > pick.outer_mm
    # нагрузки квартиры нет в проекте — не подбирается
    assert isinstance(pipes.pick_feed("Кв 9", _design(), p), str)


def test_device_length_rule() -> None:
    p = load_params(None)
    assert device_lengths(1550, p) == [1500.0]  # проём − 50 вниз до 100
    assert device_lengths(1640, p) == [1500.0]  # на 50–150 короче проёма
    assert device_lengths(500, p) == [600.0]  # не короче 0,6 м
    assert device_lengths(9000, p) == [4400.0, 4400.0]  # длиннее 6 м — два прибора с зазором


def test_ortho_simplify_never_makes_diagonals() -> None:
    stair = [(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (300.0, 50.0), (300.0, 400.0)]
    out = ortho_simplify(stair, 60)
    assert out == [(0.0, 0.0), (300.0, 0.0), (300.0, 400.0)]
    for a, b in pairwise(out):
        assert a[0] == b[0] or a[1] == b[1]
