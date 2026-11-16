"""cad_mep.v16.6: приоритет сетей над потолком МОП — нижняя по списку уходит уткой под верхнюю."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from shapely.geometry import LineString, Point

from cad_mep import clearance, cli, ductlanes, layering, levels
from cad_mep.errors import MepError
from cad_mep.issues import Issue
from cad_mep.params import Entry, JsonValue, Params, load_params
from cad_mep.result import Line3D, NodeMark, Pt, Result
from cad_mep.systems import Planner
from tests import synth
from tests.test_generator import FOLDER, _run, _sha

FLOOR = 10000.0
HEIGHT = 3300.0
GAP = 50.0


def _planner(
    lines: list[Line3D],
    ceiling_height_mm: float | None = None,
    nodes: list[NodeMark] | None = None,
) -> Planner:
    p = load_params(None)
    issues: list[Issue] = []

    def issue(code: str, message: str) -> None:
        issues.append(Issue(code, message))

    lv = levels.compute(p, FLOOR, HEIGHT, None, None, ceiling_height_mm)
    res = SimpleNamespace(lines=lines, issues=issues, nodes=nodes if nodes is not None else [])
    return cast("Planner", SimpleNamespace(p=p, res=res, levels=lv, issue=issue))


def _issues(pl: Planner) -> list[str]:
    return [i.code for i in pl.res.issues]


def _cross(layer: str, z: float, horizontal: bool, apt: int | None = None) -> Line3D:
    pts = (
        [(0.0, 1000.0, z), (4000.0, 1000.0, z)]
        if horizontal
        else [(2000.0, -1000.0, z), (2000.0, 3000.0, z)]
    )
    return Line3D(layer, pts, apt)


def _low(ln: Line3D) -> float:
    return min(z for _, _, z in ln.pts)


def test_layer_order_param() -> None:
    p = load_params(None)
    groups = p.text_groups("ceiling_layer_order")
    assert [g[0] for g in groups] == ["M-OV-VZH", "M-VK-V1", "M-PT-AUP", "M-KV-FR"]
    assert groups[0] == (
        "M-OV-VZH", "M-OV-MO", "M-OV-VMOP", "M-OV-PMOP", "M-OV-TR", "M-PD-DU", "M-PD-KDU", "M-PD-DP"
    )  # fmt: skip
    assert groups[1] == ("M-VK-V1", "M-VK-T3", "M-VK-T4")
    assert groups[2] == ("M-PT-AUP", "M-PT-VPV")
    assert groups[3] == ("M-KV-FR",)
    assert p.num("gap_vertical_mm") == GAP


def test_home_tiers_water_above_fire() -> None:
    p = load_params(None)
    lv = levels.compute(p, FLOOR, HEIGHT, None)
    assert lv.tier1_mm == lv.slab_bottom_mm - 75  # вода
    assert lv.tier2_mm == lv.slab_bottom_mm - 200  # АУП и ВПВ
    water_low = lv.tier1_mm - 35
    vpv_top = lv.tier2_mm + 38
    assert water_low - vpv_top >= GAP


def test_freon_goes_under_water_water_untouched() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.tier1_mm
    water = _cross("M-VK-V1", z, True)
    freon = _cross("M-KV-FR", z, False, apt=1)  # в реальности у фреона есть номер квартиры
    pl = _planner([water, freon])
    assert layering.resolve(pl) == 1
    assert water.pts == [(0.0, 1000.0, z), (4000.0, 1000.0, z)]
    r = ductlanes.lane_extent(freon, pl.p)[1]
    w_low = z - ductlanes.lane_extent(water, pl.p)[1]
    assert _low(freon) + r <= w_low - GAP + 1e-6  # верх фреона ниже низа воды на зазор
    assert "layer_dips" in _issues(pl)


def test_water_goes_under_vent_duct() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.slab_bottom_mm - 150
    duct = _cross("M-OV-VZH", z, True)
    water = _cross("M-VK-V1", lv.tier1_mm, False)
    pl = _planner([duct, water])
    assert layering.resolve(pl) == 1
    assert duct.pts == [(0.0, 1000.0, z), (4000.0, 1000.0, z)]
    d_low = z - ductlanes.lane_extent(duct, pl.p)[1]
    assert _low(water) + ductlanes.lane_extent(water, pl.p)[1] <= d_low - GAP + 1e-6


def test_fire_goes_under_water() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.tier1_mm
    water = _cross("M-VK-T3", z, True)
    fire = _cross("M-PT-AUP", z, False)
    pl = _planner([water, fire])
    assert layering.resolve(pl) == 1
    assert water.pts == [(0.0, 1000.0, z), (4000.0, 1000.0, z)]
    w_low = z - ductlanes.lane_extent(water, pl.p)[1]
    assert _low(fire) + ductlanes.lane_extent(fire, pl.p)[1] <= w_low - GAP + 1e-6


def test_same_group_and_apartment_lines_untouched() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.tier1_mm
    a = _cross("M-VK-V1", z, True)
    b = _cross("M-VK-T3", z, False)  # одна группа - не трогаем
    c = _cross("M-PT-AUP", z, False, apt=7)  # пожарка с квартирой - не МОП
    d = _cross("M-VK-T4", z, False, apt=7)  # вода с квартирой - не МОП
    pl = _planner([a, b, c, d])
    assert layering.resolve(pl) == 0
    assert _issues(pl) == []
    assert c.pts == [(2000.0, -1000.0, z), (2000.0, 3000.0, z)]


def test_freon_with_apartment_number_dips_under_water() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.tier1_mm
    water = _cross("M-VK-V1", z, True)
    freon = _cross("M-KV-FR", z, False, apt=7)
    pl = _planner([water, freon])
    assert layering.resolve(pl) == 1
    assert _low(freon) < z


def test_dip_below_ceiling_is_reported() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.slab_bottom_mm - 150
    duct = _cross("M-OV-VZH", z, True)
    water = _cross("M-VK-V1", lv.tier1_mm, False)
    low_ceiling = lv.slab_bottom_mm - FLOOR - 300  # потолок на 300 мм ниже плиты
    pl = _planner([duct, water], low_ceiling)
    assert layering.resolve(pl) == 1
    codes = _issues(pl)
    assert "layer_dip_below_ceiling" in codes and "layer_dips" in codes
    text = next(i.message for i in pl.res.issues if i.code == "layer_dip_below_ceiling")
    assert "вода — 1 участков" in text and "вентиляция и ДП —" not in text  # короб на месте


def test_no_ceiling_issue_with_high_space() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.slab_bottom_mm - 150
    duct = _cross("M-OV-VZH", z, True)
    water = _cross("M-VK-V1", lv.tier1_mm, False)
    pl = _planner([duct, water], 2000.0)
    layering.resolve(pl)
    assert "layer_dip_below_ceiling" not in _issues(pl)


def _duct(layer: str, z: float, y: float, size: str) -> Line3D:
    return Line3D(layer, [(0.0, y, z), (4000.0, y, z)], None, size=size)


def test_node_follows_dipped_pipe() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    duct = _duct("M-OV-VZH", lv.slab_bottom_mm - 150, 1000.0, "300x200")
    water = _cross("M-VK-V1", lv.tier1_mm, False)
    on_dip = NodeMark("M-NODE", "meter", (2000.0, 1000.0), lv.tier1_mm, None, "water")
    away = NodeMark("M-NODE", "meter", (2000.0, 2800.0), lv.tier1_mm, None, "water")
    in_apt = NodeMark("M-NODE", "meter", (2000.0, 1000.0), FLOOR + 1500, 3, "water")
    pl = _planner([duct, water], nodes=[on_dip, away, in_apt])
    layering.resolve(pl)
    assert on_dip.z == _low(water) < lv.tier1_mm
    assert away.z == lv.tier1_mm  # вне утки не двигается
    assert in_apt.z == FLOOR + 1500  # узел в квартире не двигается


def test_junction_ends_dip_to_same_level_without_vertical() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.tier1_mm
    duct = _duct("M-OV-VZH", lv.slab_bottom_mm - 150, 1000.0, "300x200")
    a = Line3D("M-VK-V1", [(2000.0, -500.0, z), (2000.0, 1000.0, z)], None)
    b = Line3D("M-VK-V1", [(2000.0, 1000.0, z), (2000.0, 2500.0, z)], None, dn_mm=40)
    pl = _planner([duct, a, b])
    layering.resolve(pl)
    assert a.pts[-1][2] == b.pts[0][2] < z  # стык на одной отметке
    assert a.pts[-1][:2] == b.pts[0][:2] == (2000.0, 1000.0)
    assert all(not (p[:2] == (2000.0, 1000.0) and p[2] == z) for ln in (a, b) for p in ln.pts)
    assert a.pts[0][2] == z and b.pts[-1][2] == z  # дальние концы на своей отметке


def test_short_home_hump_between_dips_is_merged() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.tier1_mm
    zd = lv.slab_bottom_mm - 150
    d1 = Line3D("M-OV-VZH", [(2000.0, -500.0, zd), (2000.0, 2500.0, zd)], None, size="300x200")
    d2 = Line3D("M-OV-MO", [(2750.0, -500.0, zd), (2750.0, 2500.0, zd)], None, size="300x200")
    water = Line3D("M-VK-V1", [(0.0, 1000.0, z), (5000.0, 1000.0, z)], None)
    pl = _planner([d1, d2, water])
    layering.resolve(pl)
    verticals = [1 for u, v in pairwise(water.pts) if u[2] != v[2]]
    assert len(verticals) == 2  # одна утка на два короба: спуск и подъём
    assert not any(p[2] == z and 2100.0 < p[0] < 2650.0 for p in water.pts)


def test_dip_clears_lowered_neighbour_box_with_vertical_outside() -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    mo = _duct("M-OV-MO", lv.slab_bottom_mm - 150, 1000.0, "300x200")
    du = _duct("M-PD-DU", lv.slab_bottom_mm - 250, 1450.0, "400x200")  # шире и ниже
    water = _cross("M-VK-V1", lv.tier1_mm, False)
    pl = _planner([mo, du, water])
    layering.resolve(pl)
    boxes = ductlanes.line_boxes(mo, pl.p) + ductlanes.line_boxes(du, pl.p)
    verticals = [(a, b) for a, b in pairwise(water.pts) if a[2] != b[2]]
    assert verticals
    for a, b in verticals:
        lo, hi = min(a[2], b[2]), max(a[2], b[2])
        for poly, blo, bhi in boxes:
            assert not (poly.contains(Point(a[:2])) and blo < hi and bhi > lo)
    low = min(z for _, _, z in water.pts)
    assert low + ductlanes.lane_extent(water, pl.p)[1] <= lv.slab_bottom_mm - 350 - GAP + 1e-6


@pytest.mark.parametrize(("layer", "reported"), [("M-OV-VZH", True), ("M-PD-DU", False)])
def test_du_valve_leadin_is_not_below_ceiling(layer: str, reported: bool) -> None:
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.slab_bottom_mm - 150
    pts = [
        (0.0, 0.0, z),
        (1000.0, 0.0, z),
        (1000.0, 0.0, FLOOR + 2700.0),
        (1000.0, 500.0, FLOOR + 2700.0),
    ]
    pl = _planner([Line3D(layer, pts, None)])
    layering.resolve(pl)
    assert ("layer_dip_below_ceiling" in _issues(pl)) is reported


def _params_with(value: JsonValue) -> Params:
    return Params({"x": Entry(value, "слои", "assumed", "")}, "")


def test_layer_order_validation() -> None:
    assert _params_with([["a"], ["b"]]).text_groups("x") == (("a",), ("b",))
    empty: JsonValue = [[]]
    twice: JsonValue = [["a"], ["a", "b"]]
    for bad in (empty, twice):
        with pytest.raises(MepError):
            _params_with(bad).text_groups("x")


def _write_registry(tmp_path: Path, name: str) -> Path:
    def row(system: str, mark: str, **extra: object) -> dict[str, object]:
        return {"system": system, "mark": mark, "role": "own", **extra}

    rows = [
        row("V1", "В1.1.1", dn_mm=50),
        row("T3", "Т3.1.1", dn_mm=50),
        row("DU", "ДУ-1", section_mm=[600, 400], floors=[2, 25], serves="corridor", ei="EI 150"),
        row("KDU", "КДУ-1", d_mm=400, valve="NZ"),
        row("DP", "ДП-1", section_mm=[500, 500], serves="lift", valve="NZ"),
        row("VZH", "ВЗ-1", d_mm=250, valve="NO", serves="apartments"),
        row("MO", "МО-1", section_mm=[300, 200]),
        row("VMOP", "ВМ-1", section_mm=[300, 200], valve="none"),
        row("PMOP", "ПМ-1", d_mm=200),
    ]
    reg = tmp_path / f"risers_{name}.json"
    reg.write_text(json.dumps({"schema": "cad_risers.v1", "risers": rows}), encoding="utf-8")
    return reg


def _inputs(tmp_path: Path) -> dict[str, Path]:
    labels = ("ДУ", "КДУ", "ОВ", "ВК", "ПД", "ВК")
    return synth.write_inputs(synth.build_floor(shaft_labels=labels), tmp_path / "in")


def test_registry_run_is_deterministic(tmp_path: Path) -> None:
    files = _inputs(tmp_path)
    reg = _write_registry(tmp_path, "r")
    outs: list[Path] = []
    for name in ("a", "b"):
        proc = _run(files, tmp_path / f"out_{name}", risers=reg)
        assert proc.returncode == 0, proc.stderr
        outs.append(tmp_path / f"out_{name}" / "views" / FOLDER)
    for name in ("mep_routes.dxf", "candidate.json", "preview.json", "routes3d.json"):
        assert _sha(outs[0] / name) == _sha(outs[1] / name), name


def test_registry_run_no_tight_between_groups_in_mop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """После утток пересечения МОП между группами порядка не «впритык» и не столкновения.

    Квартиры (вентиляция и вода под плитой на 100 и 150 мм) проверяет другой контур и сюда не
    входят.
    """
    files = _inputs(tmp_path)
    reg = _write_registry(tmp_path, "r")
    seen: list[tuple[Result, Params]] = []
    real = clearance.vertical_clearance

    def spy(
        res: Result, params: Params, shift: Pt = (0.0, 0.0), floor_mm: float = 0.0
    ) -> dict[str, object]:
        seen.append((res, params))
        return real(res, params, shift, floor_mm)

    monkeypatch.setattr(clearance, "vertical_clearance", spy)
    argv = [
        "--pdf", str(files["pdf"]), "--page-index", "0", "--view-dxf", str(files["dxf"]),
        "--scale", str(files["scale"]), "--preview", str(files["preview"]),
        "--out", str(tmp_path / "out"), "--view-folder", FOLDER, "--risers", str(reg),
    ]  # fmt: skip
    assert cli.main(argv) == 0
    res, params = seen[0]
    group_of = {
        layer: n for n, g in enumerate(params.text_groups("ceiling_layer_order")) for layer in g
    }
    gap = params.num("gap_vertical_mm")

    def mop_at(layer: str, p: Pt) -> bool:
        return any(
            ln.apt is None or ln.layer == "M-KV-FR"
            for ln in res.lines
            if ln.layer == layer
            and any(
                abs(a[2] - b[2]) <= 1.0 and LineString([a[:2], b[:2]]).distance(Point(p)) <= 2.0
                for a, b in pairwise(ln.pts)
            )
        )

    bad = [
        (c.layer_a, c.layer_b, round(c.p[0]), round(c.p[1]), round(c.gap_mm))
        for c in clearance.crossings(res, params)
        if c.layer_a in group_of
        and c.layer_b in group_of
        and group_of[c.layer_a] != group_of[c.layer_b]
        and c.gap_mm < gap
        and mop_at(c.layer_a, c.p)
        and mop_at(c.layer_b, c.p)
    ]
    assert bad == []


def test_dip_reaching_terminal_drop_keeps_home_before_drop() -> None:
    """Опуск к двери на конце линии - не утка: площадка опуска не сливается с пиком утки."""
    lv = levels.compute(load_params(None), FLOOR, HEIGHT, None)
    z = lv.slab_bottom_mm - 125
    door = FLOOR + 2570.0
    duct = _duct("M-OV-VZH", lv.slab_bottom_mm - 150, 1900.0, "300x200")
    pts = [
        (2000.0, -1000.0, z),
        (2000.0, 2000.0, z),
        (2000.0, 2000.0, door),
        (2300.0, 2000.0, door),
    ]
    freon = Line3D("M-KV-FR", pts, 1)
    pl = _planner([duct, freon])
    layering.resolve(pl)
    assert freon.pts[-1][2] == freon.pts[-2][2] == door
    assert freon.pts[-3][2] == z  # вертикаль опуска идёт от домашней отметки
    assert min(p[2] for p in freon.pts) < z  # а утка под коробом построена
