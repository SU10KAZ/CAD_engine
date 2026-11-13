"""cad_mep.v13.2: хвосты аудита ЖК Знаки (стр. 82) — стояки, дренаж ниши, АУП, вытяжка, ЛХ, роли."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from cad_mep import aircond, aup, checks, fire, fixtures, heatsrc, pipeline, riserplan_air
from cad_mep.issues import Issue
from cad_mep.params import DEFAULT_PARAMS_PATH, load_params
from cad_mep.result import Line3D, Result
from cad_mep.risers import RiserEntry
from cad_mep.rooms import Apartment
from cad_mep.systems import Planner
from tests import synth
from tests.test_generator import ELEVATION, FOLDER
from tests.test_vent_smoke import Built, _build, _info, _row

JsonObj = dict[str, object]


def _build_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    floor: synth.Floor,
    rows: list[JsonObj] | None,
    overrides: dict[str, object] | None = None,
) -> Built:
    """Прогон генератора в процессе; rows None — без реестра. Результат планировщика и кандидат."""
    files = synth.write_inputs(floor, tmp_path / "in")
    reg: Path | None = None
    if rows is not None:
        reg = tmp_path / "risers.json"
        reg.write_text(
            json.dumps({"schema": "cad_risers.v1", "risers": rows}, ensure_ascii=False),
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


def _entry(
    system: str, mark: str, role: str = "own", floors: tuple[int, int] | None = None
) -> RiserEntry:
    return RiserEntry(system, mark, None, role, 1, None, "ИОС (тест)", None, floors=floors)


def _stub(floor_no: int | None) -> tuple[Planner, list[Issue]]:
    issues: list[Issue] = []

    def issue(code: str, message: str, apt: object = None) -> None:
        issues.append(Issue(code, message, None))

    stub = SimpleNamespace(floor_no=floor_no, issue=issue)
    return cast(Planner, stub), issues


# ---------- A13. роль стояка по этажу
def test_role_on_floor_by_floors() -> None:
    vzh = _entry("VZH", "В-1", floors=(2, 14))
    assert riserplan_air.role_on_floor(vzh, 14) == "own"
    assert riserplan_air.role_on_floor(vzh, 15) == "transit"  # выброс на кровлю — выше диапазона
    assert riserplan_air.role_on_floor(vzh, 1) is None  # ниже диапазона стояка нет
    dp = _entry("DP", "ДП-1", floors=(2, 14))
    assert riserplan_air.role_on_floor(dp, 15) is None  # подпор: выше диапазона стояка нет
    assert riserplan_air.role_on_floor(_entry("VZH", "В-0"), 15) == "own"  # без floors — как есть


def test_resolve_roles_uses_floors_and_reports_mismatch() -> None:
    reg = [
        _entry("VZH", "В-1", "own", (2, 14)),  # этаж 15: по floors — транзит
        _entry("VZH", "В-3", "transit", (15, 28)),  # этаж 15: по floors — свой
        _entry("VZH", "В-4", "own", (2, 28)),  # совпадает
        _entry("MO", "МО-1", "own"),  # без floors — как есть
        _entry("V1", "В1.2.1", "transit", (16, 28)),  # трубный стояк: роль из реестра
    ]
    pl, issues = _stub(15)
    out = riserplan_air.resolve_roles(pl, reg)
    assert [e.role for e in out] == ["transit", "own", "own", "own", "transit"]
    assert [i.code for i in issues] == [riserplan_air.ROLE_MISMATCH] * 2
    assert "В-1" in issues[0].message and "В-3" in issues[1].message


def test_resolve_roles_out_of_range_keeps_role_with_remark() -> None:
    pl, issues = _stub(15)
    out = riserplan_air.resolve_roles(pl, [_entry("DP", "ДП-1", "own", (2, 14))])
    assert [e.role for e in out] == ["own"]  # стояк не убираем
    assert [i.code for i in issues] == [riserplan_air.ROLE_MISMATCH]


def test_resolve_roles_unknown_floor_is_noop() -> None:
    reg = [_entry("VZH", "В-1", "own", (2, 14))]
    pl, issues = _stub(None)
    assert riserplan_air.resolve_roles(pl, reg) is reg
    assert issues == []


# ---------- A1. дренаж ниши: стояк К4 «дренаж» принимается, «ДК (допущ.)» не создаётся
def _niche_rows(k4_mark: str) -> list[JsonObj]:
    return [
        _row("V1", "В1.1.1", dn_mm=50),
        _row("T3", "Т3.1.1", dn_mm=50),
        _row("K4", k4_mark, "transit", dn_mm=50),
    ]


def test_k4_drain_riser_replaces_assumed_dk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """К4 «дренаж» близко к нише (в пределах ac_drain_k4_max_dist_mm) — принят, ДК не создаётся."""
    floor = synth.build_floor(niche=True)
    rows = _niche_rows("К4 дренаж техбалкона")
    far = _build_floor(tmp_path / "far", monkeypatch, floor, rows)
    dist = _k4_dist(far)
    near = _build_floor(
        tmp_path / "near", monkeypatch, floor, rows, {"ac_drain_k4_max_dist_mm": dist + 100}
    )
    assert near.issues("ac_drain_riser_assumed") == []
    assert near.issues("ac_drain_registry_far") == []
    assert not [n for n in near.res.nodes if n.label == "ДК (допущ.)"]
    drain = near.lines("M-KV-DR")
    assert [ln for ln in drain if ln.kind == "leadin"]  # дренаж идёт к стояку К4
    assert not [ln for ln in drain if ln.kind == "riser"]  # своего вертикального стояка нет


def _k4_dist(b: Built) -> float:
    niche = aircond._find_niches(b.pl)[0]
    sid = next(sid for (sid, _k), lay in b.pl.slot_layer.items() if lay == "M-VK-K4")
    sh = next(s for s in b.pl.m.shafts if s.id == sid)
    shaft_niche = aircond.Niche(niche[0], niche[1], 0, niche[2])
    return aircond._niche_dist_mm(b.pl, shaft_niche, sh.centroid)


def test_k4_drain_far_from_niche_keeps_assumed_dk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """К4 «дренаж» дальше допуска: ДК в нише и замечание ac_drain_registry_far (марка, шахта)."""
    floor = synth.build_floor(niche=True)
    rows = _niche_rows("К4 дренаж техбалкона")
    probe = _build_floor(tmp_path / "probe", monkeypatch, floor, rows)
    dist = _k4_dist(probe)
    assert dist > 0
    b = _build_floor(
        tmp_path / "far", monkeypatch, floor, rows, {"ac_drain_k4_max_dist_mm": dist - 100}
    )
    assert len(b.issues("ac_drain_riser_assumed")) == 1
    far = b.issues("ac_drain_registry_far")
    assert len(far) == 1 and "К4 дренаж техбалкона" in far[0] and "шахта S" in far[0]
    assert [n for n in b.res.nodes if n.label == "ДК (допущ.)"]


def test_k4_without_drain_word_keeps_assumed_dk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build_floor(tmp_path, monkeypatch, synth.build_floor(niche=True), _niche_rows("К4-1"))
    assert len(b.issues("ac_drain_riser_assumed")) == 1
    assert [n for n in b.res.nodes if n.label == "ДК (допущ.)"]


# ---------- A7. АУП: оросители, СПЖ, Ø ветки
def _aup_build(tmp_path: Path, mp: pytest.MonkeyPatch, **over: object) -> Built:
    return _build_floor(tmp_path, mp, synth.build_floor(hall=True), None, over or None)


def test_aup_sprinklers_step_and_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _aup_build(tmp_path, monkeypatch)
    step = b.pl.p.num("aup_step_mm")
    sprinklers = [n for n in b.res.nodes if n.kind == "sprinkler"]
    assert sprinklers and {n.system for n in sprinklers} == {"fire"}
    assert {n.z for n in sprinklers} == {b.pl.z_tier1}
    routes = [ln for ln in b.lines("M-PT-AUP") if ln.kind == "route"]
    total = 0
    for ln in routes:
        length = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in pairwise(ln.pts))
        on = [
            n
            for n in sprinklers
            if min(_dist_to_segment(n.xy, p, q) for p, q in pairwise(ln.pts)) < 1.0
        ]
        total += len(on)
        assert len(on) >= math.ceil(length / step) - 1  # узлы стыков могут числиться за соседней
        assert length / max(math.ceil(length / step), 1) <= step + 1e-6
    assert total >= len(sprinklers)


def _dist_to_segment(pt: tuple[float, float], a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = (
        0.0
        if dx == dy == 0
        else max(0.0, min(1.0, ((pt[0] - ax) * dx + (pt[1] - ay) * dy) / (dx * dx + dy * dy)))
    )
    return math.hypot(pt[0] - (ax + t * dx), pt[1] - (ay + t * dy))


def test_aup_spzh_at_branch_start_and_dn_by_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _aup_build(tmp_path, monkeypatch)
    n_spr = len([n for n in b.res.nodes if n.kind == "sprinkler"])
    valves = [n for n in b.res.nodes if n.kind == "spzh_valve"]
    assert len(valves) == 1 and valves[0].z == b.pl.z_tier1
    leads = [ln for ln in b.lines("M-PT-AUP") if ln.kind == "leadin"]
    assert leads and (leads[0].pts[-1][0], leads[0].pts[-1][1]) == valves[0].xy  # у начала ветки
    expect = 50 if n_spr >= 6 else 40 if n_spr >= 4 else 32 if n_spr >= 2 else 25
    assert {ln.dn_mm for ln in b.lines("M-PT-AUP") if ln.kind != "riser"} == {expect}
    routes = b.cand["routes"]
    assert isinstance(routes, dict) and isinstance(routes["fire"], dict)
    assert routes["fire"]["aup_sprinklers"] == n_spr and routes["fire"]["aup_dn_mm"] == expect


def test_aup_dn_table() -> None:
    pl = cast(Planner, SimpleNamespace(p=load_params()))
    assert [fire.aup_dn_by_count(pl, k) for k in (1, 2, 3, 4, 5, 6, 8)] == [
        25,
        32,
        32,
        40,
        40,
        50,
        50,
    ]


def test_aup_no_ends_no_sprinklers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _aup_build(tmp_path, monkeypatch, aup_end_clearance_mm=5000)
    assert not [n for n in b.res.nodes if n.kind in ("sprinkler", "spzh_valve")]


def test_aup_skips_excluded_rooms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ПБ1 п. 11.5.3: без АУП лифтовые холлы, ПБЗ, тамбуры, лестничные клетки, санузлы."""
    excluded = (
        "Лифтовой холл",
        "Лифтовый холл (ПБЗ)",
        "Пожаробезопасная зона",
        "Зона ПБЗ",
        "Тамбур",
        "Тамбур-шлюз",
        "Лестничная клетка Н2",
        "Санузел",
        "С/У",
    )
    # все слова исключений добавлены и в защищаемые: исключение главнее
    wide = ["коридор", "лифтов", "пожаробезопас", "пбз", "тамбур", "лестничн", "санузел", "с/у"]
    b = _aup_build(tmp_path, monkeypatch, aup_room_words=wide)
    pl = b.pl
    hall_id = next(k for k, r in pl.expl.items() if r.name == "Лифтовой холл")
    hall = pl.expl[hall_id]

    def names(room_name: str) -> list[str]:
        expl = {**pl.expl, hall_id: replace(hall, name=room_name)}
        return [n for r in aup.regions(pl.rg, pl.m, expl, pl.p) for n in r.names]

    assert "Коридор" in names("Лифтовой холл")
    for name in excluded:
        assert name not in names(name)
    # по умолчанию: оросителей только в коридоре, лифтовой холл за стеной x < HALL_X пуст
    default = _aup_build(tmp_path / "default", monkeypatch)
    assert _aup_names(default) == ["Коридор"]
    assert all(n.xy[0] > synth.HALL_X for n in default.res.nodes if n.kind == "sprinkler")
    assert _aup_names(b) == ["Коридор"]
    # без исключений холл защищается (дело именно в параметре)
    raw = _aup_build(
        tmp_path / "raw", monkeypatch, aup_room_words=wide, aup_exclude_room_words=[]
    )
    assert _aup_names(raw) == ["Коридор", "Лифтовой холл"]


def _aup_names(b: Built) -> list[str]:
    routes = b.cand["routes"]
    assert isinstance(routes, dict) and isinstance(routes["fire"], dict)
    rows = cast(list[JsonObj], routes["fire"]["aup_coverage"])
    return sorted(str(n) for r in rows for n in cast(list[object], r["names"]))


# ---------- A8. арматура вытяжки: дроссель-клапан у коллектора, КПР над входом в квартиру
def test_vzh_throttle_per_system_and_kpr_per_apartment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    rows = _info(b, "vent_vzh")
    systems = {(str(r["shaft"]), str(r["mark"])) for r in rows}
    throttles = [n for n in b.res.nodes if n.kind == "throttle"]
    kprs = [n for n in b.res.nodes if n.kind == "kpr"]
    assert len(throttles) == len(systems) and len(kprs) == len(rows) == 4
    axis = b.pl.levels.slab_bottom_mm - b.pl.p.num("vent_axis_below_slab_mm")
    for n in [*throttles, *kprs]:
        assert n.layer == "M-NODE" and n.system == "vent" and n.z == axis
    for n in kprs:  # над дверью своей квартиры
        assert n.apt is not None
        door = b.pl.m.apts[n.apt].entry_door
        assert door is not None and n.xy == door.mid
    # дроссель — на горизонтали своей системы (у начала коллектора)
    route_pts = [(p[0], p[1]) for ln in b.lines("M-OV-VZH") if ln.kind == "route" for p in ln.pts]
    for n in throttles:
        assert min(math.hypot(n.xy[0] - x, n.xy[1] - y) for x, y in route_pts) < 300


def test_mo_has_no_throttle_or_kpr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [_row("V1", "В1.1.1", dn_mm=50), _row("MO", "МО-1")]
    b = _build(tmp_path, monkeypatch, rows=rows)
    assert not [n for n in b.res.nodes if n.kind in ("throttle", "kpr")]


# ---------- A10. коллектор отопления: комната с ванной или поддоном предпочтительнее
def _fixture(comp: int, cls: str) -> fixtures.Fixture:
    return fixtures.Fixture(1, "комната", f"1/{comp}", cls, (0.0, 0.0), "vector", comp, None)


def test_bath_rooms_prefers_rooms_with_bath_or_tray(monkeypatch: pytest.MonkeyPatch) -> None:
    wet = [(10, "1/10"), (11, "1/11"), (12, "1/12")]
    placed = [
        _fixture(10, "wc"),
        _fixture(10, "basin"),
        _fixture(11, "bath"),
        _fixture(12, "shower_tray"),
    ]
    monkeypatch.setattr(fixtures, "of", lambda _pl, _apt: placed)
    ap = cast(Apartment, SimpleNamespace(idx=1))
    pl = cast(Planner, SimpleNamespace())
    assert heatsrc._bath_rooms(pl, ap, wet) == [(11, "1/11"), (12, "1/12")]
    monkeypatch.setattr(fixtures, "of", lambda _pl, _apt: [_fixture(10, "wc")])
    assert heatsrc._bath_rooms(pl, ap, wet) == []  # ванн нет — прежнее правило


def test_collector_is_in_room_with_bath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build_floor(tmp_path, monkeypatch, synth.build_floor(fixtures=True), None)
    assert b.pl.coll_room
    for ai, room_id in b.pl.coll_room.items():
        rooms = {f.room_id for f in fixtures.of(b.pl, ai) if f.cls in heatsrc.BATH_CLASSES}
        assert room_id in rooms, (ai, room_id)


# ---------- A12. вытяжка через ЛХ/ПБЗ: замечание, трассировка не меняется
def test_vent_through_hall_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build(tmp_path, monkeypatch, hall=True)
    m, p = b.pl.m, b.pl.p
    hall = next(
        c
        for c in m.comps.values()
        if any("лифтов" in b.pl.expl[rl.room_id].name.lower() for rl in c.room_labels)
    )
    corridor = next(c for c in m.comps.values() if c.kind == "mop" and c.id != hall.id)
    (hx, hy), (cx, cy) = hall.centroid, corridor.centroid
    z = 2850.0
    net = "S03|M-OV-VZH|0.0"
    through = Result(lines=[Line3D("M-OV-VZH", [(cx, cy, z), (hx, hy, z)], None, "route", net=net)])
    marks = {net: "В-1"}
    issues = checks.vent_through_rooms(m, through, b.pl.expl, p, (10.0, 20.0), marks)
    assert [i.code for i in issues] == ["vent_through_pbz"]
    assert "В-1" in issues[0].message and "Лифтовой холл" in issues[0].message
    assert "bbox" in issues[0].message and " м; " in issues[0].message
    clean = Result(lines=[Line3D("M-OV-VZH", [(cx, cy, z), (cx + 500, cy, z)], None, "route")])
    assert checks.vent_through_rooms(m, clean, b.pl.expl, p, (0.0, 0.0), {}) == []
    other = Result(lines=[Line3D("M-VK-V1", [(cx, cy, z), (hx, hy, z)], None, "route")])
    assert checks.vent_through_rooms(m, other, b.pl.expl, p, (0.0, 0.0), {}) == []  # не вытяжка


def test_vent_through_rooms_not_reported_on_ordinary_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build(tmp_path, monkeypatch, hall=False)
    assert b.issues("vent_through_pbz") == []
    issues = b.cand["issues"]
    assert isinstance(issues, list)
    assert not [i for i in issues if i["code"] == "vent_through_pbz"]


# ---------- A2. фасадная сторона ниши и шаг блоков
def test_niche_facade_side_by_outside_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build_floor(
        tmp_path,
        monkeypatch,
        synth.build_floor(niche=True),
        None,
        {"ac_facade_tol_mm": 100000},  # все стороны «равны» по edist, как на вогнутом фасаде
    )
    comp, _label, door, _sign = aircond._find_niches(b.pl)[0]
    run = aircond._run(b.pl, comp, door)
    assert run is not None and run.axis == "y"  # западная стена: за ней нет помещений
    west_x = run.fixed
    # признак «снаружи» подменён: наружной объявлена восточная сторона — она и выбирается
    monkeypatch.setattr(
        aircond,
        "_faces_outside",
        lambda _pl, _a, _f, _lo, _hi, nrm: 1.0 if nrm == (1.0, 0.0) else 0.0,
    )
    east = aircond._run(b.pl, comp, door)
    assert east is not None and east.axis == "y" and east.fixed > west_x
    # наружной нет ни у одной стороны — прежнее правило: дальняя от двери (западная)
    monkeypatch.setattr(aircond, "_faces_outside", lambda *_a: 0.0)
    plain = aircond._run(b.pl, comp, door)
    assert plain is not None and plain.fixed == west_x


def test_niche_outside_probe_sees_only_the_exterior_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build_floor(tmp_path, monkeypatch, synth.build_floor(niche=True), None)
    comp, _label, _door, _sign = aircond._find_niches(b.pl)[0]
    gr = b.pl.m.gr
    ys, xs = np.nonzero(b.pl.m.lab == comp)
    x0, x1 = float(xs.min()) * gr.step, float(xs.max() + 1) * gr.step
    y0, y1 = float(ys.min()) * gr.step, float(ys.max() + 1) * gr.step
    assert aircond._faces_outside(b.pl, "y", x0, y0, y1, (-1.0, 0.0)) >= 0.9  # запад — фасад
    assert aircond._faces_outside(b.pl, "y", x1, y0, y1, (1.0, 0.0)) < 0.1  # восток — коридор


def test_niche_units_keep_minimum_spacing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build_floor(tmp_path, monkeypatch, synth.build_floor(niche=True), None)
    spacing = b.pl.p.num("ac_unit_spacing_min_mm")
    units = [n for n in b.res.nodes if n.layer == "M-NODE" and n.kind == "unit"]
    assert units
    for a, c in pairwise(units):
        assert math.hypot(a.xy[0] - c.xy[0], a.xy[1] - c.xy[1]) >= 0.9 * spacing  # привязка к сетке
    crowded = b.issues("ac_niche_crowded")
    dropped = [m for m in b.issues("ac_no_path") if "не хватило места" in m]
    assert len(units) == 4 - len(dropped)  # блоки без места не ставятся, квартиры названы
    assert bool(crowded) == bool(dropped)
