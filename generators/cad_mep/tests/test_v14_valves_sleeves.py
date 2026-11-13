"""cad_mep.v14: арматура (valve) и гильзы (sleeve) в routes3d.v2 — синтетика без плана."""

from __future__ import annotations

import pytest
from shapely.geometry import Point, Polygon, box

from cad_mep import levels, sleeves3d, valves3d
from cad_mep.params import Params, load_params
from cad_mep.result import NodeMark, Result
from cad_mep.routes3d_types import Element, IPt3, RoutePolyline

NO_SHIFT = (0.0, 0.0)


@pytest.fixture(scope="module")
def params() -> Params:
    return load_params(None)


@pytest.fixture(scope="module")
def lv(params: Params) -> levels.Levels:
    return levels.compute(params, 0.0, 3000.0, None)


def R(  # noqa: N802
    layer: str,
    pts: list[IPt3],
    dn: int | None = 25,
    *,
    kind: str = "route",
    apt: str | None = None,
    ins: int = 0,
    w: int | None = None,
    h: int | None = None,
) -> RoutePolyline:
    rect = w is not None
    return RoutePolyline(
        layer, pts, kind, "rect" if rect else "round", None if rect else dn, w, h, ins, None, apt
    )


def _valves(
    params: Params,
    lv: levels.Levels,
    polys: list[RoutePolyline],
    contours: list[Polygon] | None = None,
    res: Result | None = None,
    shift: tuple[float, float] = NO_SHIFT,
) -> list[Element]:
    out = valves3d.build_valves(res or Result(), polys, shift, lv, params, contours or [])
    return sorted(out, key=lambda e: (e.layer, e.pos))  # порядок в файле задаёт collect_elements


def _of(items: list[Element], subtype: str) -> list[Element]:
    return [e for e in items if e.subtype == subtype]


# ---------- арматура
def test_ball_valve_near_riser_on_water_leadins(params: Params, lv: levels.Levels) -> None:
    polys = [
        R("M-VK-V1", [(0, 0, 2600), (2000, 0, 2600)], 32, kind="leadin"),
        R("M-VK-T3", [(0, 100, 2600), (2000, 100, 2600)], 32, kind="leadin"),
        R("M-VK-T4", [(0, 200, 2600), (0, 200, 2500), (2000, 200, 2500)], 20, kind="leadin"),
        R("M-VK-V1", [(2000, 0, 2600), (4000, 0, 2600)], 32),  # магистраль — не подводка
        R("M-OV-T1", [(0, 300, 100), (2000, 300, 100)], None, kind="leadin"),  # отопление — нет
    ]
    out = _valves(params, lv, polys)
    assert [(e.subtype, e.layer, e.pos, e.axis, e.dn_mm) for e in out] == [
        ("ball_valve", "M-VK-T3", (150, 100, 2600), (1000, 0, 0), 32),
        ("ball_valve", "M-VK-T4", (150, 200, 2500), (1000, 0, 0), 20),  # вертикаль не считается
        ("ball_valve", "M-VK-V1", (150, 0, 2600), (1000, 0, 0), 32),
    ]
    assert all(e.type == "valve" for e in out)
    short = _valves(params, lv, [R("M-VK-V1", [(0, 0, 2600), (100, 0, 2600)], 32, kind="leadin")])
    assert [e.pos for e in short] == [(50, 0, 2600)]  # короче 150 мм — на середине


def _inlet(
    layer: str, flow_start: tuple[int, int], length: int = 3000, dn: int = 20
) -> list[RoutePolyline]:
    """Вертикаль ввода в (1000, 500) и магистраль квартиры от (1000, 540) по +Y."""
    x, y = flow_start
    return [
        R(layer, [(1000, 540, 300), (1000, 540 + length, 300)], dn, apt="12"),
        R(layer, [(1000, 500, 2000), (1000, 500, 300)], 25, apt="12"),
        R(layer, [(x, y, 300), (x + 100, y, 300), (x + 100, y, 900)], 15, apt="12"),  # отвод
    ]


def test_apartment_inlet_chain_water_order_and_step(params: Params, lv: levels.Levels) -> None:
    out = _valves(params, lv, _inlet("M-VK-V1", (1000, 2000)))
    chain = sorted((e for e in out if e.layer == "M-VK-V1"), key=lambda e: e.pos[1])
    assert [e.subtype for e in chain] == [
        "ball_valve",
        "filter",
        "pressure_reducer",
        "water_meter",
        "check_valve",
    ]
    assert [e.pos for e in chain] == [(1000, 540 + 150 * k, 300) for k in range(1, 6)]
    assert all(e.axis == (0, 1000, 0) and e.apt == "12" and e.dn_mm == 20 for e in chain)


def test_apartment_inlet_chain_compresses_on_short_run(params: Params, lv: levels.Levels) -> None:
    out = _valves(params, lv, _inlet("M-VK-T3", (1000, 2000), length=300))
    out = sorted(out, key=lambda e: e.pos[1])
    ys = [e.pos[1] - 540 for e in out]
    assert [e.subtype for e in out][:2] == ["ball_valve", "filter"] and len(out) == 5
    assert ys == [50, 100, 150, 200, 250]  # шаг 300 / 6; последний внутри участка


def test_apartment_inlet_follows_flow_from_entry(params: Params, lv: levels.Levels) -> None:
    """Участок нарисован от дальнего конца к вводу: ход воды — от конца, ближнего к вертикали."""
    polys = [
        R("M-VK-V1", [(1000, 3540, 300), (1000, 540, 300)], 20, apt="12"),
        R("M-VK-V1", [(1000, 500, 2000), (1000, 500, 300)], 25, apt="12"),
    ]
    out = _valves(params, lv, polys)
    out = sorted(out, key=lambda e: e.pos[1])
    assert [e.pos[1] for e in out] == [540 + 150 * k for k in range(1, 6)]
    assert out[0].subtype == "ball_valve" and out[0].axis == (0, 1000, 0)


def test_t4_has_no_apartment_inlet_chain(params: Params, lv: levels.Levels) -> None:
    assert _valves(params, lv, _inlet("M-VK-T4", (1000, 2000))) == []


def test_heating_node_t1_t2_on_first_line_of_apartment(params: Params, lv: levels.Levels) -> None:
    polys = [
        R("M-OV-T1", [(0, 0, 100), (3000, 0, 100)], None, apt="1"),
        R("M-OV-T2", [(0, 60, 100), (3000, 60, 100)], None, apt="1"),
        R("M-OV-T1", [(3000, 0, 100), (3000, 2000, 100)], None, apt="1"),  # луч — не начало
        R("M-OV-T1", [(0, 500, 100), (3000, 500, 100)], None, apt="2"),
        R("M-OV-T1", [(0, -500, 100), (3000, -500, 100)], None, apt=None),  # общая — не квартира
    ]
    out = _valves(params, lv, polys)
    t1 = [e for e in out if e.layer == "M-OV-T1" and e.apt == "1"]
    t2 = [e for e in out if e.layer == "M-OV-T2"]
    assert [(e.subtype, e.pos[0]) for e in t1] == [
        ("ball_valve", 150),
        ("filter", 300),
        ("heat_meter", 450),
    ]
    assert [(e.subtype, e.pos[0]) for e in t2] == [("ball_valve", 150), ("balancing_valve", 300)]
    assert len([e for e in out if e.apt == "2"]) == 3 and len(out) == 8


def test_vpv_pk_valve_at_branch_ends_and_aup_at_riser(params: Params, lv: levels.Levels) -> None:
    polys = [
        R("M-PT-VPV", [(0, 0, 2600), (1000, 0, 2600)], None, kind="leadin"),
        R("M-PT-VPV", [(1000, 0, 2600), (3000, 0, 2600)], None),
        R("M-PT-VPV", [(1000, 0, 2600), (1000, 2000, 2600)], None),
        R("M-PT-AUP", [(0, 900, 2700), (1500, 900, 2700)], 40, kind="leadin"),
        R("M-PT-AUP", [(1500, 900, 2700), (4000, 900, 2700)], 40),
    ]
    out = _valves(params, lv, polys)
    pk = sorted(e.pos for e in _of(out, "pk_valve"))
    assert pk == [(1000, 1850, 2600), (2850, 0, 2600)]
    assert [(e.subtype, e.pos, e.dn_mm) for e in out if e.layer == "M-PT-AUP"] == [
        ("gate_valve", (150, 900, 2700), 40),
        ("flow_switch", (300, 900, 2700), 40),
    ]
    assert len(out) == 4


# ---------- ОЗК и клапаны ДУ
def test_fire_damper_outside_shaft_contour(params: Params, lv: levels.Levels) -> None:
    # локальный кадр; вид сдвинут на (100, 200): контур в виде 100..600 x 200..700
    shaft = box(0, 0, 500, 500)
    shift = (100.0, 200.0)
    inside_start = R("M-OV-VZH", [(350, 450, 2700), (2000, 450, 2700)], w=400, h=200)
    ends_inside = R("M-OV-MO", [(2000, 600, 2700), (350, 600, 2700)], w=300, h=150)
    out = _valves(
        params,
        lv,
        [
            inside_start,
            ends_inside,
            R("M-OV-VMOP", [(1000, 900, 2700), (2000, 900, 2700)], w=300, h=200),
        ],
        [shaft],
        shift=shift,
    )
    # ось — от шахты наружу
    assert [(e.subtype, e.layer, e.pos, e.axis, e.w_mm, e.h_mm, e.length_mm) for e in out] == [
        ("fire_damper", "M-OV-MO", (725, 600, 2700), (1000, 0, 0), 300, 150, 250),
        ("fire_damper", "M-OV-VZH", (725, 450, 2700), (1000, 0, 0), 400, 200, 250),
    ]
    box_view = box(100, 200, 600, 700)
    assert all(not box_view.intersects(Point(e.pos[:2])) for e in out)
    assert all(e.pos[0] - 125 == 600 for e in out)  # вплотную: ближний к шахте край — на контуре


def test_fire_damper_not_on_smoke_or_risers(params: Params, lv: levels.Levels) -> None:
    shaft = box(0, 0, 500, 500)
    polys = [
        R("M-PD-DU", [(250, 250, 2700), (2000, 250, 2700)], w=400, h=200),
        R("M-OV-VZH", [(250, 250, 0), (250, 250, 3000)], w=400, h=200, kind="riser"),
    ]
    assert _of(_valves(params, lv, polys, [shaft]), "fire_damper") == []


def test_smoke_damper_at_engine_valve_position(params: Params) -> None:
    lv = levels.compute(params, 10000.0, 3000.0, None)
    res = Result(nodes=[NodeMark("M-NODE", "valve_nz", (400.0, 300.0), 12700.0, None, "smoke")])
    riser = R("M-PD-DU", [(500, 500, 0), (500, 500, 3000)], w=1000, h=500, kind="riser")
    out = valves3d.build_valves(res, [riser], (100.0, 200.0), lv, params, [])
    assert [(e.subtype, e.layer, e.pos, e.axis, e.w_mm, e.h_mm) for e in out] == [
        ("smoke_damper", "M-PD-DU", (500, 500, 2700), (0, 0, 1000), 1000, 500)
    ]


# ---------- гильзы
def _walls() -> list[Polygon]:
    return [box(1000, -500, 1120, 500)]  # перегородка 120 мм по X, локальный кадр


def _sleeves(
    params: Params,
    polys: list[RoutePolyline],
    walls: list[Polygon] | None = None,
    lv: levels.Levels | None = None,
    shift: tuple[float, float] = NO_SHIFT,
) -> tuple[list[Element], list[str]]:
    out, issues = sleeves3d.build_sleeves(
        polys, _walls() if walls is None else walls, shift, lv, params
    )
    return out, [i.code for i in issues]


def test_wall_sleeve_round_pipe_with_insulation(params: Params) -> None:
    pipe = R("M-VK-T3", [(0, 10, 2600), (3000, 10, 2600)], 50, ins=13, apt="7")
    out, issues = _sleeves(params, [pipe], shift=(10.0, 20.0))
    assert issues == []
    (e,) = out
    assert (e.type, e.subtype, e.layer, e.apt) == ("sleeve", "wall", "M-VK-T3", "7")
    assert e.pos == (1070, 10, 2600) and e.axis == (1000, 0, 0)  # середина стены (1010..1130)
    assert e.length_mm == 120 + 2 * 20
    assert e.dn_mm == 50 + 2 * 13 + 10 and e.outer_d_mm == e.dn_mm + 2 * 3
    assert e.w_mm is None and e.h_mm is None


def test_wall_sleeve_none_in_doorway(params: Params) -> None:
    jambs = [box(1000, -500, 1120, -100), box(1000, 100, 1120, 500)]  # проём 200 мм по Y
    through_door = R("M-VK-V1", [(0, 0, 2600), (3000, 0, 2600)], 25)
    through_wall = R("M-VK-V1", [(0, 300, 2600), (3000, 300, 2600)], 25)
    out, _ = _sleeves(params, [through_door], jambs)
    assert out == []
    out, _ = _sleeves(params, [through_wall], jambs)
    assert [e.pos for e in out] == [(1060, 300, 2600)]


def test_wall_sleeve_rect_duct_and_oblique_axis(params: Params) -> None:
    duct = R("M-OV-VZH", [(0, 0, 2700), (3000, 0, 2700)], w=400, h=200)
    (e,), _ = _sleeves(params, [duct])
    assert (e.w_mm, e.h_mm, e.dn_mm, e.outer_d_mm) == (450, 250, None, None)
    assert e.length_mm == 160 and e.axis == (1000, 0, 0)
    # падающий самотёк: ось с наклоном, длина по оси
    drain = R("M-VK-K1", [(0, 0, 2600), (3000, 0, 2200)], 110)
    (s,), _ = _sleeves(params, [drain])
    assert s.axis[2] < 0 and s.axis[0] > 900
    assert s.length_mm is not None and 160 < s.length_mm < 165


def test_wall_sleeve_skips_touching_vertical_and_unknown_dn(
    params: Params, lv: levels.Levels
) -> None:
    along_face = R("M-VK-V1", [(900, 500, 2600), (1300, 500, 2600)], 25)  # по грани стены
    along_end = R("M-VK-V1", [(1000, -900, 2600), (1000, 900, 2600)], 25)  # по торцу
    riser = R("M-VK-V1", [(1060, 0, 0), (1060, 0, 3000)], 25, kind="riser")
    out, issues = _sleeves(params, [along_face, along_end, riser], lv=lv)
    assert [e for e in out if e.subtype == "wall"] == [] and issues == []
    # Ø неизвестен — гильзу не вывести: замечание, элемента нет
    no_dn = R("M-OV-T1", [(0, 0, 100), (3000, 0, 100)], None)
    out, issues = _sleeves(params, [no_dn])
    assert out == [] and issues == ["sleeve_pipe_dn_unknown"]


def test_slab_sleeve_flush_with_ceiling_and_above_floor(params: Params, lv: levels.Levels) -> None:
    riser = R("M-VK-K1", [(500, 600, 0), (500, 600, 3000)], 110, kind="riser")
    duct_riser = R("M-OV-VZH", [(900, 600, 0), (900, 600, 3000)], w=400, h=200, kind="riser")
    out, issues = _sleeves(params, [riser, duct_riser], [], lv)
    assert issues == []
    (e,) = out  # стояк воздуховода — без гильзы
    thickness = round(3000 - lv.clear_height_mm)  # плита + пирог пола
    assert (e.subtype, e.axis, e.dn_mm, e.outer_d_mm) == ("slab", (0, 0, 1000), 120, 126)
    assert e.length_mm == thickness + 30 and e.pos[:2] == (500, 600)
    assert e.pos[2] - e.length_mm // 2 == -thickness  # низ — потолок нижнего этажа
    assert e.pos[2] + e.length_mm // 2 == 30  # верх — +30 над чистым полом


def test_slab_sleeve_without_levels_gives_issue(params: Params) -> None:
    riser = R("M-VK-K1", [(500, 600, 0), (500, 600, 3000)], 110, kind="riser")
    out, issues = _sleeves(params, [riser], [], None)
    assert out == [] and issues == ["sleeve_slab_levels_unknown"]
    no_dn = R("M-VK-V1", [(700, 600, 0), (700, 600, 3000)], None, kind="riser")
    lv = levels.compute(params, 0.0, 3000.0, None)
    out, issues = _sleeves(params, [no_dn], [], lv)
    assert out == [] and issues == ["sleeve_pipe_dn_unknown"]


def test_sleeve_duplicates_collapse(params: Params, lv: levels.Levels) -> None:
    a = R("M-VK-V1", [(0, 0, 2600), (3000, 0, 2600)], 25)
    b = R("M-VK-V1", [(0, 2, 2600), (3000, 2, 2600)], 25)  # та же труба со сдвигом 2 мм
    r1 = R("M-VK-K1", [(500, 600, 0), (500, 600, 3000)], 110, kind="riser")
    r2 = R("M-VK-K1", [(503, 600, 0), (503, 600, 3000)], 110, kind="riser")
    out, _ = _sleeves(params, [a, b, r1, r2], None, lv)
    assert sorted(e.subtype for e in out) == ["slab", "wall"]
