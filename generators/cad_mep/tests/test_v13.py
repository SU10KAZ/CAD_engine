"""cad_mep.v13: правки по аудиту стр. 82 (узлы учёта, отопление, ДП, НО, шахты, К1, зазоры)."""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import pytest
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from cad_mep import aptwater, clearance, levels, shaftlayout
from cad_mep.params import load_params
from cad_mep.result import Line3D, NodeMark, Result, len3, plan_len
from tests.test_generator import ELEVATION, SLAB_BOTTOM, TIER1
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
    # счётчик на трубе, опущенной уткой под короб, стоит на отметке утки
    assert meters and all(n.z <= ELEVATION + TIER1 for n in meters)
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
    # сброса на 1000 нет; вертикаль у ввода — одним отрезком с яруса 1 до разводки квартиры
    z_all = {
        round(p[2]) for ln in b.res.lines if ln.layer in ("M-VK-V1", "M-VK-T3") for p in ln.pts
    }
    assert ELEVATION + 1000 not in z_all
    z_apt = b.pl.z_wapt
    for layer in ("M-VK-V1", "M-VK-T3"):
        assert any(
            ln.layer == layer
            and len(ln.pts) == 2
            and ln.pts[0][2] == b.pl.z_tier1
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
    heat_lines = [ln for ln in b.res.lines if ln.layer in ("M-OV-T1", "M-OV-T2")]
    beams = [ln for ln in heat_lines if ln.kind != "riser"]
    assert beams and {p[2] for ln in beams for p in ln.pts} == {z_heat}
    # v13.2: стояк отопления начинается на уровне подводки и стыкуется с горизонталью
    risers = [ln for ln in heat_lines if ln.kind == "riser"]
    assert risers
    for r in risers:
        assert r.pts[0][2] == z_heat and r.pts[-1][2] == ELEVATION + b.pl.h
        assert any(
            math.hypot(ln.pts[0][0] - r.pts[0][0], ln.pts[0][1] - r.pts[0][1]) < 1.0
            and ln.pts[0][2] == r.pts[0][2]
            for ln in beams
        )
    nodes = [n for n in b.res.nodes if n.layer == "M-RISER" and n.system == "heating"]
    assert nodes and {n.z for n in nodes} == {z_heat}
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


# ---------- 5. раскладка стояков в шахте по диаметру
def test_layout_row_along_long_side_with_diameter_step() -> None:
    contour = box(0, 0, 1000, 300)
    pts = shaftlayout.layout(contour, [100, 150, 100], 50)
    assert pts is not None
    xs = [p[0] for p in pts]
    assert xs == sorted(xs) and {round(p[1]) for p in pts} == {150}
    assert [round(q - a) for a, q in pairwise(xs)] == [175, 175]
    assert round((xs[0] + xs[-1]) / 2) == 500  # ряд по центру контура
    one = shaftlayout.layout(contour, [100], 50)
    assert one is not None and one[0] == pytest.approx((500, 150))


def test_layout_follows_rotated_contour() -> None:
    contour = affinity.rotate(box(0, 0, 1000, 300), 90, origin=(0, 0))  # длинная сторона по Y
    pts = shaftlayout.layout(contour, [100, 100], 50)
    assert pts is not None
    assert abs(pts[1][1] - pts[0][1]) == pytest.approx(150) and pts[0][0] == pytest.approx(
        pts[1][0]
    )
    assert all(contour.contains(Point(p)) for p in pts)


def test_layout_second_row_when_no_room_in_length() -> None:
    contour = box(0, 0, 450, 400)
    pts = shaftlayout.layout(contour, [150, 150, 150], 50)
    assert pts is not None
    assert len({round(p[1]) for p in pts}) == 2  # два ряда по короткой стороне
    assert [round(p[0]) for p in pts][:2] != [round(p[0]) for p in pts][2:]
    for p, d in zip(pts, [150, 150, 150], strict=True):
        assert contour.contains(Point(p).buffer(d / 2))


def test_layout_none_when_it_does_not_fit() -> None:
    assert shaftlayout.layout(box(0, 0, 400, 250), [150, 150, 150], 50) is None
    assert shaftlayout.layout(Polygon([(0, 0), (10, 0), (10, 10)]), [], 50) is None


def test_shaft_risers_inside_contour_and_overfill_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    by_id = {s.id: s for s in b.pl.m.shafts}
    overfull = {
        i.message.split()[2].rstrip(":") for i in b.res.issues if i.code == "riser_shaft_overfill"
    }
    assert overfull == {"S02", "S04"}  # три воздуховода в шахте 375×250 / 400×250 не помещаются
    step = b.pl.p.num("riser_step_mm")
    by_shaft: dict[str, list[NodeMark]] = {}
    for n in b.res.nodes:
        if n.layer == "M-RISER":
            sh = min(
                by_id.values(),
                key=lambda s: math.hypot(s.centroid[0] - n.xy[0], s.centroid[1] - n.xy[1]),
            )
            by_shaft.setdefault(sh.id, []).append(n)
    for sid, nodes in by_shaft.items():
        contour = by_id[sid].contour
        assert contour is not None
        if sid in overfull:  # прежний шаг по X от центра
            xs = sorted(n.xy[0] for n in nodes)
            assert [round(q - a) for a, q in pairwise(xs)] == [round(step)] * (len(xs) - 1)
        else:
            assert all(contour.buffer(1).contains(Point(n.xy)) for n in nodes), sid
    assert len(by_shaft["S03"]) == 4 and len({round(n.xy[1]) for n in by_shaft["S03"]}) == 2


# ---------- 6. К1: стояк в каждой шахте ВК квартиры, вход в стояк по уклону
def test_k1_riser_in_every_apartment_vk_shaft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    apt_shafts = [
        s for s in b.pl.m.shafts if "ВК" in s.systems and s.place == "apartment" and s.has_contour
    ]
    assert apt_shafts
    for s in apt_shafts:
        assert "M-VK-K1" in b.res.shaft_use[s.id], s.id
    (note,) = b.issues("k1_risers_from_apt_shafts")
    assert "без приборов" not in note


def _k1_z(b: Built) -> list[float]:
    """Отметки входа К1 в стояк (начало подводки в квартире) над чистым полом."""
    return [
        ln.pts[0][2] - b.pl.zf
        for ln in b.res.lines
        if ln.layer == "M-VK-K1" and ln.kind == "leadin" and ln.apt is not None
    ]


def test_k1_inlet_follows_branch_slope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    inlet = b.pl.p.num("k1apt_inlet_above_floor_mm")
    zs = _k1_z(b)
    assert zs and all(z < inlet for z in zs)  # вход опущен по уклону ветки, ниже обычных +50
    finish = b.pl.p.num("floor_finish_mm")
    assert all(z >= -(finish - 110 / 2) - 0.5 for z in zs)  # труба остаётся в пироге пола
    assert b.issues("k1_apt_slope_insufficient") == []


def test_k1_inlet_stops_at_floor_pie_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outlet = dict.fromkeys(load_params(None).num_map("fix_outlet_z_mm"), 0.0)
    b = _build(tmp_path, monkeypatch, hall=True, overrides={"fix_outlet_z_mm": outlet})
    finish = b.pl.p.num("floor_finish_mm")
    zs = _k1_z(b)
    assert zs and all(z == pytest.approx(-(finish - 110 / 2)) for z in zs)  # упёрлись в низ пола
    assert b.issues("k1_apt_slope_insufficient")  # и этого не хватило — замечание


# ---------- 7. зазоры по высоте между системами
def _seg(
    layer: str,
    a: tuple[float, float],
    b: tuple[float, float],
    z: float,
    net: str | None = None,
    size: str | None = None,
    dn: int | None = None,
) -> Line3D:
    return Line3D(layer, [(a[0], a[1], z), (b[0], b[1], z)], None, "route", dn, size, net)


def _x(layer: str, x: float, z: float, net: str | None = None, **kw: str | int | None) -> Line3D:
    size = kw.get("size")
    dn = kw.get("dn")
    return _seg(
        layer,
        (x, -2000),
        (x, 2000),
        z,
        net,
        size if isinstance(size, str) else None,
        dn if isinstance(dn, int) else None,
    )


def _y(layer: str, z: float, net: str | None = None) -> Line3D:
    return _seg(layer, (-2000, 0), (2000, 0), z, net)


def test_vertical_clearance_clash_tight_and_ok() -> None:
    p = load_params(None)
    # В1 (габарит 58) и Т3 (70) на 50 мм друг над другом: зазор 50 − 64 < 0 — столкновение
    res = Result(lines=[_y("M-VK-V1", 2800), _x("M-VK-T3", 0, 2850)])
    block = clearance.vertical_clearance(res, p)
    assert (block["crossings_in_plan"], block["clashes"], block["tight"]) == (1, 1, 0)
    assert block["by_pair"] == {"M-VK-T3×M-VK-V1": 1} and block["status"] == "WARN"
    assert block["passed"] is True  # справка, не блокировка
    worst = block["worst"]
    assert isinstance(worst, list) and worst[0] == {
        "x": 0,
        "y": 0,
        "layers": ["M-VK-T3", "M-VK-V1"],
        "gap_mm": -14.0,
    }
    # АУП (48) на 100 мм выше В1 (58): зазор 100 − 53 = 47 < 50 — впритык
    tight = clearance.vertical_clearance(
        Result(lines=[_y("M-VK-V1", 2800), _x("M-PT-AUP", 0, 2900)]), p
    )
    assert (tight["clashes"], tight["tight"]) == (0, 1)
    # разнесены на 300 мм — зазор достаточный
    ok = clearance.vertical_clearance(
        Result(lines=[_y("M-VK-V1", 2500), _x("M-PT-AUP", 0, 2900)]), p
    )
    assert (ok["crossings_in_plan"], ok["clashes"], ok["tight"], ok["status"]) == (1, 0, 0, "PASS")
    assert ok["worst"] == [] and ok["by_pair"] == {}


def test_vertical_clearance_skips_same_layer_ends_and_risers() -> None:
    p = load_params(None)
    riser = Line3D("M-VK-T3", [(0.0, 0.0, 0.0), (0.0, 0.0, 3300.0)], None, "riser")
    same = [_y("M-VK-V1", 2800), _x("M-VK-V1", 0, 2800)]  # одна сеть слоя — считает topology
    end_touch = [_y("M-VK-V1", 2800), _seg("M-PT-AUP", (0, 0), (0, 2000), 2800)]  # конец на линии
    res = Result(lines=[riser, *same, *end_touch])
    block = clearance.vertical_clearance(res, p)
    assert block["crossings_in_plan"] == 0 and block["clashes"] == 0


def test_vertical_clearance_envelope_from_size_and_dn() -> None:
    p = load_params(None)
    # воздуховод 400x200 (высота 200) и труба dn 50 с изоляцией (50 + 38 = 88 у Т3) на 300 мм ниже:
    # зазор 300 − (200 + 88) / 2 = 156 — не столкновение
    duct = _x("M-OV-VZH", 0, 2850, size="400x200")
    pipe = _seg("M-VK-T3", (-2000, 0), (2000, 0), 2550, dn=50)
    block = clearance.vertical_clearance(Result(lines=[duct, pipe]), p)
    assert (block["clashes"], block["tight"]) == (0, 0)
    assert clearance.height_of_size("Ø250") == 250 and clearance.height_of_size("400x200") == 200
    assert clearance.height_of_size("?") is None


def test_vent_duct_crossing_reported() -> None:
    p = load_params(None)
    res = Result(
        lines=[_y("M-OV-VZH", 2850, "A"), _x("M-OV-MO", 0, 2850), _x("M-OV-VZH", 500, 2850, "B")]
    )
    block = clearance.vertical_clearance(res, p, (10.0, 20.0))
    ducts = block["vent_duct_crossings"]
    assert isinstance(ducts, dict) and ducts["count"] == 2
    assert ducts["points"] == [[10, 20], [510, 20]]
    codes = [i.code for i in clearance.issues(block)]
    assert "vent_duct_crossing" in codes and "route_vertical_clash" in codes
    # одна сеть слоя (net не различается) — самопересечение, не пересечение сетей
    self_x = clearance.vertical_clearance(
        Result(lines=[_y("M-OV-VZH", 2850, "A"), _x("M-OV-VZH", 0, 2850, "A")]), p
    )
    vd = self_x["vent_duct_crossings"]
    assert isinstance(vd, dict) and vd["count"] == 0


def test_candidate_has_vertical_clearance_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    checks = b.cand["checks"]
    assert isinstance(checks, dict)
    vc = checks["vertical_clearance"]
    assert isinstance(vc, dict)
    assert set(vc) >= {"crossings_in_plan", "clashes", "tight", "by_pair", "worst", "status"}
    assert vc["passed"] is True and vc["status"] in ("PASS", "WARN")
    worst = vc["worst"]
    assert isinstance(worst, list) and len(worst) <= 10
    codes = [i.code for i in b.res.issues]
    assert codes.count("route_vertical_clash") == (1 if vc["clashes"] or vc["tight"] else 0)


def test_duct_below_ceiling_issue() -> None:
    p = load_params(None)
    ok = levels.compute(p, 47600.0, 3300.0, 200.0)
    assert not [i for i in ok.issues() if i.code == "duct_below_ceiling"]
    thick = levels.compute(p, 47600.0, 3300.0, 240.0)  # низ воздуховода 2710 при потолке 2700
    below = [i for i in thick.issues() if i.code == "duct_below_ceiling"]
    assert len(below) == 1 and "воздуховода" in below[0].message


# ---------- 9. вода в квартире — в стяжке пола
def _apt_water(b: Built) -> list[Line3D]:
    return [ln for ln in b.res.lines if ln.layer in ("M-VK-V1", "M-VK-T3") and ln.apt is not None]


def test_apartment_water_in_screed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build(tmp_path, monkeypatch, overrides={"wapt_place": "screed"})
    z_screed = ELEVATION - 55
    assert b.pl.z_wapt == z_screed
    lines = _apt_water(b)
    horizontals = [ln for ln in lines if len({p[2] for p in ln.pts}) == 1 and len(ln.pts) >= 2]
    assert horizontals and {ln.pts[0][2] for ln in horizontals} == {z_screed}
    conn = b.pl.p.num_map("fix_conn_z_mm")
    z_conn = {round(ELEVATION + v) for v in conn.values()}
    tops = {
        round(p[2]) for ln in lines for p in ln.pts if p[2] > z_screed and p[2] < ELEVATION + 2000
    }
    assert tops and tops <= z_conn  # подъёмы из стяжки — только до fix_conn_z приборов
    # вертикаль у ввода: одним отрезком с яруса 1 вниз до стяжки
    for layer in ("M-VK-V1", "M-VK-T3"):
        assert any(
            ln.layer == layer
            and len(ln.pts) == 2
            and ln.pts[0][2] == b.pl.z_tier1
            and ln.pts[1][2] == z_screed
            for ln in lines
        )
    # 3D-длина включает вертикали: больше плановой
    assert sum(len3(ln.pts) for ln in lines) > sum(plan_len(ln.pts) for ln in lines)


def test_apartment_water_wall_mode_keeps_old_heights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, overrides={"wapt_place": "wall"})
    assert b.pl.z_wapt == ELEVATION + 300
    horizontals = [
        ln for ln in _apt_water(b) if len({p[2] for p in ln.pts}) == 1 and len(ln.pts) >= 2
    ]
    assert horizontals and {ln.pts[0][2] for ln in horizontals} == {ELEVATION + 300}


def test_screed_crossings_are_not_clashes() -> None:
    p = load_params(None)
    floor = 47600.0
    res = Result(
        lines=[
            _y("M-VK-V1", floor - 55),
            _x("M-VK-T3", 0, floor - 55),
            _x("M-OV-T1", 500, floor - 55),
        ]
    )
    block = clearance.vertical_clearance(res, p, floor_mm=floor)
    assert (block["clashes"], block["tight"], block["crossings_in_plan"]) == (0, 0, 0)
    assert block["screed_crossings"] == {
        "count": 2,
        "by_pair": {"M-OV-T1×M-VK-V1": 1, "M-VK-T3×M-VK-V1": 1},
    }
    assert block["status"] == "PASS"
    # К1 — не в списке стяжки: с водой считается по габаритам
    k1 = Line3D(
        "M-VK-K1", [(0.0, -2000.0, floor - 30), (0.0, 2000.0, floor - 30)], None, "route", 110
    )
    mixed = clearance.vertical_clearance(
        Result(lines=[_y("M-VK-V1", floor - 55), k1]), p, floor_mm=floor
    )
    assert mixed["clashes"] == 1 and mixed["screed_crossings"] == {"count": 0, "by_pair": {}}
    # вода над полом (режим wall) в стяжечную статистику не попадает
    up = clearance.vertical_clearance(
        Result(lines=[_y("M-VK-V1", floor + 300), _x("M-VK-T3", 0, floor + 300)]), p, floor_mm=floor
    )
    assert up["screed_crossings"] == {"count": 0, "by_pair": {}} and up["clashes"] == 1


# ---------- 9а. вода в квартире под потолком (по умолчанию), жилые комнаты
def test_apartment_water_under_slab_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch)
    z_ceiling = ELEVATION + SLAB_BOTTOM - 100
    assert b.pl.wapt_place == "ceiling" and b.pl.z_wapt == z_ceiling
    lines = _apt_water(b)
    horizontals = [ln for ln in lines if len({p[2] for p in ln.pts}) == 1 and len(ln.pts) >= 2]
    assert horizontals and {ln.pts[0][2] for ln in horizontals} == {z_ceiling}
    # опуски от потолочной отметки до подводок приборов
    conn = b.pl.p.num_map("fix_conn_z_mm")
    z_conn = {round(ELEVATION + v) for v in conn.values()}
    lows = {round(p[2]) for ln in lines for p in ln.pts if ELEVATION < p[2] < z_ceiling}
    assert lows and lows <= z_conn
    # у ввода — короткий вертикальный участок с яруса 1 коридора на отметку квартиры
    for layer in ("M-VK-V1", "M-VK-T3"):
        assert any(
            ln.layer == layer
            and len(ln.pts) == 2
            and ln.pts[0][2] == b.pl.z_tier1
            and ln.pts[1][2] == z_ceiling
            for ln in lines
        )
    assert sum(len3(ln.pts) for ln in lines) > sum(plan_len(ln.pts) for ln in lines)  # опуски


def test_water_transit_living_room_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    quiet = _build(tmp_path / "a", monkeypatch)
    assert (
        quiet.issues("water_transit_living_room") == []
    )  # на синтетике вода жилых комнат не пересекает
    # прихожая объявлена жилой: вода из неё в санузел и кухню — транзит через «жилую» комнату
    hall = _build(
        tmp_path / "b",
        monkeypatch,
        overrides={"living_room_regex": "прихож", "living_room_exclude_regex": "zzz"},
    )
    (note,) = hall.issues("water_transit_living_room")
    assert "п. 8.13" in note and "участков" in note and "Кв 101" in note


def test_living_rooms_are_penalised_in_water_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch)
    ap = next(a for a in b.pl.m.apts.values() if aptwater._living_comps(b.pl, a))
    living = aptwater._living_comps(b.pl, ap)
    extra = aptwater._avoid_living(b.pl, ap, living)
    penalty = b.pl.p.num("wapt_living_room_penalty")
    nodes = [n for n, c in enumerate(b.pl.node_comp.tolist()) if c in living]
    assert nodes and all(extra[n] == penalty for n in nodes)
    assert all(v == float("inf") for k, v in extra.items() if k not in set(nodes))
