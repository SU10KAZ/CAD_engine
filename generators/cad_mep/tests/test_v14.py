"""cad_mep.v14: routes3d.v2 — сечения, уклон, изоляция, фасонина и элементы."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from cad_mep import levels, routes3d
from cad_mep.fittings3d import build_fittings
from cad_mep.params import Params, load_params
from cad_mep.result import Line3D, Result
from cad_mep.routes3d_types import Element, IPt3, RoutePolyline
from tests import synth
from tests.test_apt_wet import FOLDER, Run, _generate, _lines

V2_KEYS = [
    "layer",
    "pts",
    "kind",
    "shape",
    "dn_mm",
    "w_mm",
    "h_mm",
    "insulation_mm",
    "slope",
    "apt",
    "dn_source",
    "mark",
]


@pytest.fixture(scope="module")
def params() -> Params:
    return load_params(None)


def _build(
    params: Params, lines: list[Line3D], per_apt: dict[int, dict[str, object]] | None = None
) -> routes3d.Routes3d:
    res = Result(lines=lines, per_apt=per_apt or {})
    lv = levels.compute(params, 0.0, 3000.0, None)
    return routes3d.build(res, (0.0, 0.0), lv, params)


def _row(routes: routes3d.Routes3d, layer: str, kind: str) -> RoutePolyline:
    return next(p for p in routes.polylines if p.layer == layer and p.kind == kind)


# ---------- экспорт полей v2
def test_v2_fields_by_layer(params: Params) -> None:
    pts = [(0.0, 0.0, 2800.0), (1000.0, 0.0, 2800.0)]
    lines = [
        Line3D("M-OV-VZH", pts, None, "route", size="300x150"),
        Line3D("M-OV-MO", pts, None, "route"),
        Line3D("M-OV-VZH", pts, None, "leadin", size="300x150"),
        Line3D("M-OV-VMOP", [(0.0, 0.0, 0.0), (0.0, 0.0, 3000.0)], None, "riser"),
        Line3D("M-PD-DU", pts, None, "route", size="1000x500"),
        Line3D("M-PD-DP", pts, None, "route", size="Ø200"),
        Line3D("M-VK-T3", pts, 1, "route", dn_mm=20),
        Line3D("M-VK-T3", [(0.0, 0.0, 0.0), (0.0, 0.0, 3000.0)], None, "riser"),
        Line3D("M-VK-V1", pts, None, "route", dn_mm=25),
        Line3D("M-OV-T1", pts, 1, "route"),
        Line3D("M-KV-FR", pts, 1, "route"),
        Line3D("M-VK-K1", pts, 1, "route", dn_mm=110, slope=0.02),
        Line3D("M-PT-AUP", pts, None, "route", dn_mm=32),
    ]
    r = _build(params, lines, {1: {"number": "12"}})
    assert [(p.layer, p.kind) for p in r.polylines] == [(ln.layer, ln.kind) for ln in lines]
    # воздуховод: сечение из size «ШxВ»; нет сечения — ширина по слою (v16: vent_duct_w_by_layer_mm,
    # иначе vent_duct_w_mm) × vent_duct_h_mm
    assert _row(r, "M-OV-VZH", "route").shape == "rect"
    assert (_row(r, "M-OV-VZH", "route").w_mm, _row(r, "M-OV-VZH", "route").h_mm) == (300, 150)
    assert _row(r, "M-OV-VZH", "route").dn_mm is None
    mo = _row(r, "M-OV-MO", "route")
    assert (mo.shape, mo.w_mm, mo.h_mm) == ("rect", 200, 200)
    assert (params.num("vent_duct_w_mm"), params.num("vent_duct_h_mm")) == (400, 200)
    riser = _row(r, "M-OV-VMOP", "riser")
    assert (riser.shape, riser.w_mm, riser.h_mm) == ("rect", 200, 200)
    du = _row(r, "M-PD-DU", "route")
    assert (du.shape, du.w_mm, du.h_mm) == ("rect", 1000, 500)
    dp = _row(r, "M-PD-DP", "route")  # «ØD» — круглое сечение
    assert (dp.shape, dp.dn_mm, dp.w_mm, dp.h_mm) == ("round", 200, None, None)
    # трубы — круглые, dn как в движке
    t3 = _row(r, "M-VK-T3", "route")
    assert (t3.shape, t3.dn_mm, t3.w_mm, t3.h_mm) == ("round", 20, None, None)
    assert _row(r, "M-OV-T1", "route").dn_mm == 16  # v15: умолчание по слою и роли (rule)
    # квартира — номер из сведений планировщика
    assert t3.apt == "12" and _row(r, "M-VK-V1", "route").apt is None
    assert _row(r, "M-VK-K1", "route").slope == 0.02 and t3.slope is None


def test_vent_apartment_entry_is_round_110(params: Params) -> None:
    pts = [(0.0, 0.0, 2800.0), (1000.0, 0.0, 2800.0)]
    r = _build(
        params,
        [
            Line3D("M-OV-VZH", pts, 1, "route", net="A"),  # внутри квартиры (apt задан)
            Line3D("M-OV-MO", pts, 1, "route"),
        ],
        {1: {"number": "12"}},
    )
    for p in r.polylines:
        assert (p.shape, p.dn_mm, p.w_mm, p.h_mm) == ("round", 110, None, None)
        assert p.apt == "12"
    assert params.num("vent_leadin_dn_mm") == 110


def test_vent_leadin_from_riser_keeps_registry_section(params: Params) -> None:
    pts = [(0.0, 0.0, 2800.0), (1000.0, 0.0, 2800.0)]
    r = _build(
        params,
        [
            Line3D("M-OV-VZH", pts, None, "leadin", size="300x150"),
            Line3D("M-OV-MO", pts, None, "leadin", size="Ø160"),
            Line3D("M-OV-VMOP", pts, None, "leadin"),
        ],
    )
    a, b, c = r.polylines
    assert (a.shape, a.dn_mm, a.w_mm, a.h_mm) == ("rect", None, 300, 150)
    assert (b.shape, b.dn_mm, b.w_mm, b.h_mm) == ("round", 160, None, None)
    assert (c.shape, c.w_mm, c.h_mm) == ("rect", 200, 200)  # нет сечения — по слою (v16)


def test_vent_corridor_trunk_is_rect_default(params: Params) -> None:
    pts = [(0.0, 0.0, 2800.0), (1000.0, 0.0, 2800.0)]
    r = _build(params, [Line3D("M-OV-VZH", pts, None, "route", net="A")])
    p = r.polylines[0]
    assert (p.shape, p.dn_mm, p.w_mm, p.h_mm) == ("rect", None, 300, 200)  # VZH по слою (v16)


def test_insulation_by_layer(params: Params) -> None:
    pts = [(0.0, 0.0, 100.0), (1000.0, 0.0, 100.0)]
    want = {
        "M-VK-T3": 13,
        "M-VK-T4": 13,
        "M-VK-V1": 9,
        "M-OV-T1": 9,
        "M-OV-T2": 9,
        "M-KV-FR": 9,
        "M-VK-K1": 0,
        "M-VK-K2": 0,
        "M-VK-K4": 0,
        "M-KV-DR": 0,
        "M-PT-AUP": 0,
        "M-PT-VPV": 0,
        "M-OV-VZH": 0,
        "M-PD-DU": 0,
    }
    r = _build(params, [Line3D(layer, pts, None, "route") for layer in want])
    assert {p.layer: p.insulation_mm for p in r.polylines} == want
    # стояки сохраняют riser_insulation_mm
    stand = [(0.0, 0.0, 0.0), (0.0, 0.0, 3000.0)]
    rr = _build(
        params, [Line3D("M-VK-T3", stand, None, "riser"), Line3D("M-VK-K1", stand, None, "riser")]
    )
    assert [p.insulation_mm for p in rr.polylines] == [19, 0]


# ---------- уклон К1
@pytest.fixture(scope="module")
def vector_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Run, Path]:
    mp = pytest.MonkeyPatch()
    try:
        tmp = tmp_path_factory.mktemp("v14")
        run = _generate(tmp, synth.build_floor(fixtures=True), mp)
        return run, tmp / "out" / "views" / FOLDER / "routes3d.json"
    finally:
        mp.undo()


def test_k1_slope_in_z_and_export(vector_run: tuple[Run, Path]) -> None:
    """Z у К1 уже с уклоном (падает к стояку): Ø110 — 0,02, Ø50 — 0,03; slope уходит в routes3d."""
    (res, _fx, pl), path = vector_run
    sloped = [ln for ln in _lines(res, "M-VK-K1") if ln.slope is not None]
    assert sloped
    assert {ln.dn_mm for ln in sloped} == {50, 110}
    for ln in sloped:
        want = pl.p.num("k1apt_slope_110") if ln.dn_mm == 110 else pl.p.num("k1apt_slope_50")
        assert ln.slope == want
        run = sum(
            math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(ln.pts, ln.pts[1:], strict=False)
        )
        assert abs(ln.pts[-1][2] - ln.pts[0][2]) / run == pytest.approx(want, rel=1e-3)
        # нижний конец цепочки опирается на уже проложенную трубу выше по течению (к стояку)
        low = min((ln.pts[0], ln.pts[-1]), key=lambda p: p[2])
        others = [q for o in res.lines if o is not ln and o.layer == "M-VK-K1" for q in o.pts]
        at_riser = any(
            o.kind == "riser" and math.hypot(o.pts[0][0] - low[0], o.pts[0][1] - low[1]) < 1.0
            for o in res.lines
            if o.layer == "M-VK-K1"
        )
        assert at_riser or any(math.dist(low, q) < 1.0 for q in others)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    rows = [p for p in data["polylines"] if p["layer"] == "M-VK-K1" and p["slope"] is not None]
    assert {r["slope"] for r in rows} == {0.02, 0.03}
    for r in rows:
        assert r["shape"] == "round" and r["dn_mm"] in (50, 110) and r["insulation_mm"] == 0
        zs = [p[2] for p in r["pts"]]
        assert zs == sorted(zs) or zs == sorted(zs, reverse=True)  # монотонно


def test_routes3d_v2_file(vector_run: tuple[Run, Path]) -> None:
    _, path = vector_run
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "cad_mep_routes3d.v2" and data["frame"] == "view_dxf_mm"
    assert data["polylines"]
    for row in data["polylines"]:
        assert list(row) == V2_KEYS
        assert row["shape"] in ("round", "rect")
        assert isinstance(row["insulation_mm"], int)
    layers = {row["layer"] for row in data["polylines"]}
    assert {"M-VK-T3", "M-VK-V1"} <= layers
    assert {
        r["insulation_mm"]
        for r in data["polylines"]
        if r["layer"] == "M-VK-V1" and r["kind"] != "riser"
    } == {9}
    assert any(r["apt"] is not None for r in data["polylines"])
    subtypes = {e["subtype"] for e in data["elements"]}
    assert "cleanout" in subtypes or "elbow" in subtypes
    for e in data["elements"]:
        assert e["type"] in ("fitting", "valve", "sleeve", "terminal")
        assert all(isinstance(v, int) for v in e["pos"] + e["axis"])
    kinds = {(e["type"], e["subtype"]) for e in data["elements"]}
    assert {
        ("valve", "ball_valve"),
        ("valve", "filter"),
        ("valve", "pressure_reducer"),
        ("valve", "water_meter"),
        ("valve", "check_valve"),
        ("valve", "heat_meter"),
        ("valve", "balancing_valve"),
        ("valve", "pk_valve"),
        ("valve", "gate_valve"),
        ("valve", "flow_switch"),
    } <= kinds
    # Т4 цепочки ввода не имеет: счётчик воды — только на В1 и Т3
    assert {e["layer"] for e in data["elements"] if e["subtype"] == "water_meter"} == {
        "M-VK-V1",
        "M-VK-T3",
    }


# ---------- фасонина
def P(  # noqa: N802
    layer: str,
    pts: list[IPt3],
    dn: int | None = 50,
    *,
    kind: str = "route",
    w: int | None = None,
    h: int | None = None,
    apt: str | None = None,
) -> RoutePolyline:
    shape = "rect" if w is not None else "round"
    return RoutePolyline(
        layer, pts, kind, shape, dn if shape == "round" else None, w, h, 0, None, apt
    )


def _of(items: list[Element], subtype: str) -> list[Element]:
    return [e for e in items if e.subtype == subtype]


def test_elbow_on_inner_vertex() -> None:
    out = build_fittings([P("M-VK-V1", [(0, 0, 0), (1000, 0, 0), (1000, 800, 0)], 20)], 1000)
    assert [(e.subtype, e.pos, e.axis, e.dn_mm) for e in out] == [
        ("elbow", (1000, 0, 0), (1000, 0, 0), 20)
    ]
    assert out[0].type == "fitting" and out[0].layer == "M-VK-V1"


def test_no_elbow_for_small_turn_and_none_at_ends() -> None:
    # поворот 3° — не отвод; концы полилинии фасонины не дают
    x = round(1000 * math.cos(math.radians(3)))
    y = round(1000 * math.sin(math.radians(3)))
    assert build_fittings([P("M-VK-V1", [(0, 0, 0), (1000, 0, 0), (1000 + x, y, 0)])], 1000) == []


def test_elbow_in_3d_vertical_drop() -> None:
    out = build_fittings([P("M-VK-K1", [(0, 0, 100), (0, 0, 50), (300, 0, 50)], 50)], 1000)
    assert [e.subtype for e in out] == ["elbow"] and out[0].pos == (0, 0, 50)
    assert out[0].axis == (0, 0, -1000)  # входящий участок идёт вниз


def test_tee_end_on_interior_and_at_junction() -> None:
    main = P("M-VK-V1", [(0, 0, 0), (2000, 0, 0)], 25)
    branch = P("M-VK-V1", [(1000, 3, 0), (1000, 800, 0)], 16)  # допуск 5 мм: в 3 мм от оси
    out = build_fittings([main, branch], 1000)
    assert [(e.subtype, e.pos, e.dn_mm) for e in out] == [("tee", (1000, 3, 0), 25)]
    assert out[0].axis in ((1000, 0, 0), (-1000, 0, 0))  # ось магистрали
    # три участка сходятся в вершине
    a = P("M-VK-V1", [(0, 0, 0), (1000, 0, 0)], 25)
    b = P("M-VK-V1", [(1000, 0, 0), (2000, 0, 0)], 25)
    c = P("M-VK-V1", [(1000, 0, 0), (1000, 500, 0)], 16)
    assert [e.subtype for e in build_fittings([a, b, c], 1000)] == ["tee"]
    # не касается: 20 мм от оси — тройника нет
    far = P("M-VK-V1", [(1000, 20, 0), (1000, 800, 0)], 16)
    assert build_fittings([main, far], 1000) == []


def test_tee_only_within_layer() -> None:
    main = P("M-VK-V1", [(0, 0, 0), (2000, 0, 0)], 25)
    other = P("M-VK-T3", [(1000, 0, 0), (1000, 800, 0)], 25)
    assert build_fittings([main, other], 1000) == []


def test_cross_and_riser_leadin_tee() -> None:
    cross = [
        P("M-VK-V1", [(0, 0, 0), (1000, 0, 0)], 20),
        P("M-VK-V1", [(1000, 0, 0), (2000, 0, 0)], 20),
        P("M-VK-V1", [(1000, 0, 0), (1000, 900, 0)], 20),
        P("M-VK-V1", [(1000, -900, 0), (1000, 0, 0)], 20),
    ]
    assert [e.subtype for e in build_fittings(cross, 1000)] == ["cross"]
    # ввод в стояк: конец горизонтали лежит на вертикали
    riser = P("M-VK-V1", [(0, 0, 0), (0, 0, 3000)], 25, kind="riser")
    lead = P("M-VK-V1", [(0, 0, 2800), (1500, 0, 2800)], 25, kind="leadin")
    out = build_fittings([riser, lead], 1000)
    assert [(e.subtype, e.pos) for e in out] == [("tee", (0, 0, 2800))]


def test_reducer_on_dn_change() -> None:
    a = P("M-VK-K1", [(0, 0, 0), (1000, 0, 0)], 50)
    b = P("M-VK-K1", [(1000, 0, 0), (2000, 0, 0)], 110)
    out = build_fittings([a, b], 1000)
    assert [(e.subtype, e.dn_mm, e.pos) for e in out] == [("reducer", 110, (1000, 0, 0))]
    same = P("M-VK-K1", [(1000, 0, 0), (2000, 0, 0)], 50)
    assert build_fittings([a, same], 1000) == []


def test_rect_duct_fittings_use_section() -> None:
    a = P("M-OV-VZH", [(0, 0, 2800), (1000, 0, 2800)], w=400, h=200)
    b = P("M-OV-VZH", [(1000, 0, 2800), (2000, 0, 2800)], w=300, h=150)
    out = build_fittings([a, b], 1000)
    assert [(e.subtype, e.dn_mm, e.w_mm, e.h_mm) for e in out] == [("reducer", None, 400, 200)]
    bend = P("M-OV-VZH", [(0, 0, 2800), (1000, 0, 2800), (1000, 700, 2800)], w=400, h=200)
    out = build_fittings([bend], 1000)
    assert [(e.subtype, e.w_mm, e.h_mm) for e in out] == [("elbow", 400, 200)]


def test_cleanout_on_k1_riser() -> None:
    riser = P("M-VK-K1", [(500, 700, 0), (500, 700, 3000)], 110, kind="riser")
    short = P("M-VK-K1", [(900, 700, 0), (900, 700, 600)], 110, kind="riser")  # не достаёт до 1000
    other = P("M-VK-K2", [(100, 100, 0), (100, 100, 3000)], 110, kind="riser")  # только К1
    out = build_fittings([riser, short, other], 1000)
    assert [(e.subtype, e.pos, e.axis, e.dn_mm, e.layer) for e in out] == [
        ("cleanout", (500, 700, 1000), (0, 0, 1000), 110, "M-VK-K1")
    ]
    # Ø стояка не задан — наибольший Ø подключённого отвода
    bare = P("M-VK-K1", [(0, 0, 0), (0, 0, 3000)], None, kind="riser")
    lead = P("M-VK-K1", [(0, 0, 50), (800, 0, 50)], 110, kind="leadin")
    assert [e.dn_mm for e in _of(build_fittings([bare, lead], 1200), "cleanout")] == [110]
    assert _of(build_fittings([bare, lead], 3500), "cleanout") == []


def test_duplicates_collapse() -> None:
    bend = P("M-VK-V1", [(0, 0, 0), (1000, 0, 0), (1000, 800, 0)], 20)
    near = P("M-VK-V1", [(2, 1, 0), (1003, 0, 0), (1002, 802, 0)], 20)  # та же трасса со сдвигом
    out = build_fittings([bend, near], 1000)
    assert [e.subtype for e in out] == ["elbow"]
    r1 = P("M-VK-K1", [(500, 700, 0), (500, 700, 3000)], 110, kind="riser")
    r2 = P("M-VK-K1", [(503, 700, 0), (503, 700, 3000)], 110, kind="riser")
    assert len(_of(build_fittings([r1, r2], 1000), "cleanout")) == 1


# ---------- элементы в routes3d
def test_extra_elements_are_merged_and_written(params: Params, tmp_path: Path) -> None:
    pts = [(0.0, 0.0, 100.0), (1000.0, 0.0, 100.0), (1000.0, 500.0, 100.0)]
    res = Result(lines=[Line3D("M-VK-V1", pts, None, "route", dn_mm=20)])
    lv = levels.compute(params, 0.0, 3000.0, None)
    valve = Element("valve", "ball_valve", "M-VK-V1", (500, 0, 100), (1000, 0, 0), 20)
    r = routes3d.build(res, (0.0, 0.0), lv, params, [valve])
    assert [(e.type, e.subtype) for e in r.elements] == [
        ("fitting", "elbow"),
        ("valve", "ball_valve"),
    ]
    path = tmp_path / "routes3d.json"
    routes3d.write(path, r)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data["elements"][1]) == [
        "type",
        "subtype",
        "layer",
        "pos",
        "axis",
        "dn_mm",
        "w_mm",
        "h_mm",
        "length_mm",
        "outer_d_mm",
        "apt",
        "mark",
    ]
    assert data["elements"][0]["pos"] == [1000, 0, 100] and data["elements"][1]["dn_mm"] == 20
    assert routes3d.collect_elements([valve], [valve]) == [valve, valve]
