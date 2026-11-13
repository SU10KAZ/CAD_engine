"""cad_mep.v15: Ø по умолчанию, марка и сечение стояков, оконечные приборы (type = terminal)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cad_mep import levels, routes3d
from cad_mep.params import Params, load_params
from cad_mep.result import Line3D, NodeMark, Result
from tests import synth
from tests.test_apt_wet import FOLDER, Run, _generate

PTS = [(0.0, 0.0, 2800.0), (1000.0, 0.0, 2800.0)]
RISER = [(0.0, 0.0, 0.0), (0.0, 0.0, 3000.0)]


@pytest.fixture(scope="module")
def params() -> Params:
    return load_params(None)


def _build(
    params: Params,
    lines: list[Line3D],
    nodes: list[NodeMark] | None = None,
    per_apt: dict[int, dict[str, object]] | None = None,
) -> routes3d.Routes3d:
    res = Result(lines=lines, nodes=nodes or [], per_apt=per_apt or {})
    lv = levels.compute(params, 0.0, 3000.0, None)
    return routes3d.build(res, (0.0, 0.0), lv, params)


# ---------- Ø по умолчанию
@pytest.mark.parametrize(
    ("layer", "kind", "part", "dn"),
    [
        ("M-OV-T1", "route", None, 16),
        ("M-OV-T2", "route", "feed", 20),
        ("M-OV-T1", "jumper", None, 20),
        ("M-OV-T1", "leadin", None, 20),
        ("M-OV-T2", "riser", None, 40),
        ("M-KV-FR", "route", None, 12),
        ("M-PT-VPV", "riser", None, 80),
        ("M-PT-VPV", "route", None, 50),
        ("M-PT-VPV", "leadin", None, 50),
        ("M-PT-AUP", "route", None, 25),
        ("M-PT-AUP", "riser", None, 100),
        ("M-VK-V1", "route", None, 32),
        ("M-VK-T3", "riser", None, 50),
        ("M-VK-T4", "route", None, 25),
        ("M-VK-T4", "riser", None, 32),
        ("M-VK-K1", "riser", None, 110),
        ("M-VK-K2", "riser", None, 110),
        ("M-VK-K4", "riser", None, 50),
        ("M-KV-DR", "route", None, 25),  # слоя нет в таблице — default_dn_mm
        ("M-VK-K1", "route", None, 25),  # у роли нет записи и у слоя нет route — default_dn_mm
    ],
)
def test_default_dn_by_layer_and_role(
    params: Params, layer: str, kind: str, part: str | None, dn: int
) -> None:
    pts = RISER if kind == "riser" else PTS
    r = _build(params, [Line3D(layer, pts, None, kind, part=part)])
    (p,) = r.polylines
    assert (p.shape, p.dn_mm, p.dn_source) == ("round", dn, "rule")


def test_dn_source_line_registry_rule(params: Params) -> None:
    r = _build(
        params,
        [
            Line3D("M-VK-K1", PTS, 1, "route", dn_mm=50),
            Line3D("M-VK-K1", RISER, None, "riser", stack_dn_mm=100),
            Line3D("M-VK-K1", RISER, None, "riser"),
        ],
        per_apt={1: {"number": "5"}},
    )
    assert [(p.dn_mm, p.dn_source) for p in r.polylines] == [
        (50, "line"),
        (100, "registry"),
        (110, "rule"),
    ]


def test_registry_dn_beats_default(params: Params) -> None:
    r = _build(params, [Line3D("M-OV-T1", RISER, None, "riser", stack_dn_mm=25)])
    assert r.polylines[0].dn_mm == 25 and r.polylines[0].dn_source == "registry"


def test_no_round_without_dn_for_every_layer(params: Params) -> None:
    from cad_mep.layers import ROUTE_LAYERS, SYSTEM_OF_LAYER

    lines = [
        Line3D(layer, RISER if kind == "riser" else PTS, None, kind)
        for layer in ROUTE_LAYERS
        for kind in ("route", "leadin", "jumper", "riser")
    ]
    r = _build(params, lines)
    for p in r.polylines:
        if p.shape == "round":
            assert p.dn_mm is not None and p.dn_source == "rule"
        else:
            assert SYSTEM_OF_LAYER[p.layer] in ("vent", "smoke")
            assert p.w_mm is not None and p.h_mm is not None


def test_default_dn_is_in_params_not_code(params: Params) -> None:
    table = params.nested_num_map("default_dn_by_layer")
    assert table["M-VK-K1"]["riser"] == 110 and params.count("default_dn_mm") == 25


def test_sleeves_for_default_dn(params: Params) -> None:
    """Труба с умолчанием Ø получает гильзу: Ø уже известен routes3d."""
    from cad_mep import sleeves3d

    r = _build(params, [Line3D("M-VK-K1", RISER, None, "riser")])
    lv = levels.compute(params, 0.0, 3000.0, None)
    out, issues = sleeves3d.build_sleeves(r.polylines, [], (0.0, 0.0), lv, params)
    assert issues == [] and [e.subtype for e in out] == ["slab"] and out[0].dn_mm == 120


# ---------- стояки: сечение и марка
def test_duct_riser_takes_registry_section(params: Params) -> None:
    r = _build(
        params,
        [
            Line3D("M-OV-VZH", RISER, None, "riser", stack_size="600x300", mark="В1"),
            Line3D("M-OV-MO", RISER, None, "riser", stack_size="Ø160"),
            Line3D("M-OV-VMOP", RISER, None, "riser"),
        ],
    )
    a, b, c = r.polylines
    assert (a.shape, a.w_mm, a.h_mm, a.dn_source) == ("rect", 600, 300, "registry")
    assert (b.shape, b.dn_mm, b.dn_source) == ("round", 160, "registry")
    # v16: ширина по слою (vent_duct_w_by_layer_mm: В-МОП 200) × vent_duct_h_mm
    assert (c.shape, c.w_mm, c.h_mm, c.dn_source) == ("rect", 200, 200, "rule")


def test_leadin_section_is_line_source(params: Params) -> None:
    r = _build(params, [Line3D("M-OV-VZH", PTS, None, "leadin", size="300x150")])
    assert (r.polylines[0].w_mm, r.polylines[0].dn_source) == (300, "line")


def test_mark_only_for_risers_and_clipped(params: Params) -> None:
    r = _build(
        params,
        [
            Line3D("M-VK-K1", RISER, None, "riser", mark="Ст К1-3"),
            Line3D("M-VK-K1", RISER, None, "riser"),
            Line3D("M-VK-K1", PTS, None, "route", mark="не стояк"),
            Line3D("M-VK-V1", RISER, None, "riser", mark="Я" * 40),
        ],
    )
    assert [p.mark for p in r.polylines] == ["Ст К1-3", None, None, "Я" * 32]


# ---------- оконечные приборы
def _node(kind: str, xy: tuple[float, float], z: float, **kw: Any) -> NodeMark:
    return NodeMark("M-NODE", kind, xy, z, kw.pop("apt", None), kw.pop("system", None), **kw)


def test_terminals_from_nodes(params: Params) -> None:
    lv = levels.compute(params, 0.0, 3000.0, None)
    ceiling = round(lv.ceiling_mm)
    nodes = [
        _node("fixture", (100.0, 200.0), 0.0, apt=1, system="water", label="wc"),
        _node("fixture", (300.0, 200.0), 0.0, apt=1, system="water", label="basin"),
        _node("fixture", (500.0, 200.0), 0.0, apt=1, system="water", label="bath"),
        _node("fixture", (700.0, 200.0), 0.0, apt=1, system="water", label="shower_tray"),
        _node("fixture", (900.0, 200.0), 0.0, apt=1, system="water", label="kitchen_sink"),
        _node("fixture", (1100.0, 200.0), 0.0, apt=1, system="water", label="washer"),
        _node("fixture", (1300.0, 200.0), 0.0, apt=1, label="hob"),  # не прибор контракта
        _node("fixture", (1500.0, 200.0), 0.0, apt=1, label="mop_sink"),  # нет подтипа
        _node("device", (0.0, 900.0), -55.0, apt=1, system="heating"),
        _node("sprinkler", (50.0, 50.0), 2700.0, system="fire"),
        _node("pk", (60.0, 60.0), 2500.0, system="fire"),
        _node("unit", (70.0, 70.0), 2450.0, apt=1, system="cooling"),
        _node("ac_inlet", (80.0, 80.0), 2450.0, apt=1, system="cooling"),
        _node("meter", (90.0, 90.0), 1000.0, apt=1, system="water"),
        _node("collector", (95.0, 95.0), -55.0, apt=1, system="heating"),
    ]
    r = _build(params, [Line3D("M-VK-K1", PTS, 1, "route", dn_mm=50)], nodes, {1: {"number": "7"}})
    terms = {(e.subtype, e.layer): e for e in r.elements if e.type == "terminal"}
    assert {s for s, _ in terms} == {
        "wc",
        "washbasin",
        "bath",
        "shower",
        "kitchen_sink",
        "washer",
        "convector",
        "sprinkler",
        "pk_cabinet",
        "ac_unit",
        "ac_inlet",
    }
    wc = terms[("wc", "M-SAN-WC")]
    assert (wc.pos, wc.w_mm, wc.length_mm, wc.h_mm, wc.axis, wc.apt) == (
        (100, 200, 200),
        380,
        650,
        400,
        (0, 0, 1000),
        "7",
    )
    assert terms[("washbasin", "M-SAN-BASIN")].pos == (300, 200, 800)
    assert terms[("shower", "M-SAN-SHOWER")].h_mm == 100
    assert terms[("bath", "M-SAN-BATH")].length_mm == 700
    # ось отопления в стяжке (z < 0) — внутрипольный конвектор
    conv = terms[("convector", "M-OV-T1")]
    assert (conv.w_mm, conv.length_mm, conv.h_mm, conv.pos[2]) == (300, 1200, 100, -50)
    sp = terms[("sprinkler", "M-PT-AUP")]
    assert (sp.dn_mm, sp.h_mm, sp.w_mm, sp.length_mm) == (15, 60, None, None)
    assert sp.pos[2] == ceiling - 80 and sp.apt is None
    assert terms[("pk_cabinet", "M-PT-VPV")].pos[2] == 1350
    assert terms[("ac_unit", "M-KV-FR")].h_mm == 300 and terms[("ac_inlet", "M-KV-FR")].w_mm == 150


def test_wall_convector_when_heating_above_floor(params: Params) -> None:
    r = _build(params, [], [_node("device", (0.0, 0.0), 300.0, system="heating")])
    (c,) = [e for e in r.elements if e.type == "terminal"]
    assert (c.subtype, c.w_mm, c.length_mm, c.h_mm, c.pos[2]) == ("convector", 100, 1000, 500, 400)


def test_grille_takes_layer_of_nearest_route(params: Params) -> None:
    lv = levels.compute(params, 0.0, 3000.0, None)
    lines = [
        Line3D("M-OV-VZH", [(0.0, 0.0, 2800.0), (1000.0, 0.0, 2800.0)], 1, "route"),
        Line3D("M-OV-MO", [(0.0, 5000.0, 2800.0), (1000.0, 5000.0, 2800.0)], 1, "route"),
        Line3D("M-PD-DU", [(8000.0, 0.0, 2800.0), (9000.0, 0.0, 2800.0)], None, "route"),
    ]
    nodes = [
        _node("grille", (900.0, 4800.0), 2800.0, apt=1, system="vent"),
        _node("grille", (100.0, 100.0), 2800.0, apt=1, system="vent"),
        _node("grille", (8500.0, 100.0), 2800.0, system="smoke"),
        _node("grille", (0.0, 0.0), 2800.0, system="smoke_unknown"),  # не система решёток
    ]
    r = routes3d.build(Result(lines=lines, nodes=nodes), (0.0, 0.0), lv, params)
    got = sorted((e.pos[:2], e.layer) for e in r.elements if e.subtype == "grille")
    assert got == [((100, 100), "M-OV-VZH"), ((900, 4800), "M-OV-MO"), ((8500, 100), "M-PD-DU")]
    g = next(e for e in r.elements if e.subtype == "grille")
    assert (g.w_mm, g.length_mm, g.h_mm) == (200, 200, 30)
    assert g.pos[2] == round(lv.ceiling_mm) - 15


def test_grille_without_route_uses_system_layer(params: Params) -> None:
    r = _build(
        params,
        [],
        [
            _node("grille", (0.0, 0.0), 2800.0, system="vent"),
            _node("grille", (9.0, 9.0), 2800.0, system="smoke"),
        ],
    )
    assert sorted(e.layer for e in r.elements) == ["M-OV-VZH", "M-PD-DU"]


def test_terminal_shift_and_json_fields(params: Params, tmp_path: Path) -> None:
    lv = levels.compute(params, 100.0, 3000.0, None)
    nodes = [_node("sprinkler", (10.0, 20.0), 100.0 + 2700.0, system="fire")]
    r = routes3d.build(Result(nodes=nodes), (1000.0, 2000.0), lv, params)
    path = tmp_path / "routes3d.json"
    routes3d.write(path, r)
    data = json.loads(path.read_text(encoding="utf-8"))
    (e,) = data["elements"]
    assert e["type"] == "terminal" and e["pos"][:2] == [1010, 2020] and e["mark"] is None
    assert e["dn_mm"] == 15 and e["h_mm"] == 60 and e["axis"] == [0, 0, 1000]


# ---------- синтетический этаж целиком
@pytest.fixture(scope="module")
def vector_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Run, Path]:
    mp = pytest.MonkeyPatch()
    try:
        tmp = tmp_path_factory.mktemp("v15")
        run = _generate(tmp, synth.build_floor(fixtures=True), mp)
        return run, tmp / "out" / "views" / FOLDER
    finally:
        mp.undo()


def test_floor_has_no_round_without_dn(vector_run: tuple[Run, Path]) -> None:
    _, folder = vector_run
    data: dict[str, Any] = json.loads((folder / "routes3d.json").read_text(encoding="utf-8"))
    rows = data["polylines"]
    assert rows
    for row in rows:
        assert row["dn_source"] in ("line", "registry", "rule")
        if row["shape"] == "round":
            assert isinstance(row["dn_mm"], int), row
        else:
            assert isinstance(row["w_mm"], int) and isinstance(row["h_mm"], int), row
        assert row["mark"] is None or row["kind"] == "riser"
    assert {r["dn_source"] for r in rows} >= {"line", "rule"}
    cand = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
    assert "sleeve_pipe_dn_unknown" not in {i["code"] for i in cand["issues"]}


def test_floor_terminals(vector_run: tuple[Run, Path]) -> None:
    _, folder = vector_run
    data: dict[str, Any] = json.loads((folder / "routes3d.json").read_text(encoding="utf-8"))
    terms = [e for e in data["elements"] if e["type"] == "terminal"]
    subtypes = {e["subtype"] for e in terms}
    assert {"wc", "washbasin", "bath"} <= subtypes
    assert subtypes <= {
        "wc",
        "washbasin",
        "bath",
        "shower",
        "kitchen_sink",
        "washer",
        "convector",
        "sprinkler",
        "pk_cabinet",
        "grille",
        "ac_unit",
        "ac_inlet",
    }
    for e in terms:
        assert all(isinstance(v, int) for v in e["pos"] + e["axis"])
        if e["subtype"] in ("wc", "washbasin", "bath"):
            assert e["layer"].startswith("M-SAN-") and e["apt"] is not None
