"""А4: приборы мокрых помещений, вода В1/Т3 и К1 внутри квартир (fixtures, aptwater, aptsewer)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from cad_mep import fixtures, fixvec, pipeline
from cad_mep.params import load_params
from cad_mep.result import Line3D, Result
from cad_mep.systems import Planner
from tests import synth

FOLDER = "p001_v01"
Z_FLOOR = 47600  # отметка пола плана в синтетике (из заголовка листа)

Run = tuple[Result, dict[int, list[fixtures.Fixture]], Planner]


def _generate(tmp_path: Path, floor: synth.Floor, monkeypatch: pytest.MonkeyPatch) -> Run:
    """Конвейер в процессе: результат планировщика и приборы по квартирам."""
    files = synth.write_inputs(floor, tmp_path / "in")
    captured: dict[str, object] = {}
    real_run = Planner.run

    def run(self: Planner) -> Result:
        res = real_run(self)
        captured["res"] = res
        captured["pl"] = self
        captured["fx"] = {ap.idx: list(fixtures.of(self, ap.idx)) for ap in self.m.apts.values()}
        return res

    monkeypatch.setattr(Planner, "run", run)
    args = pipeline.Args(
        files["pdf"],
        0,
        files["dxf"],
        files["scale"],
        files["preview"],
        None,
        tmp_path / "out",
        FOLDER,
    )
    pipeline.generate(args)
    res, fx, pl = captured["res"], captured["fx"], captured["pl"]
    assert isinstance(res, Result) and isinstance(fx, dict) and isinstance(pl, Planner)
    return res, fx, pl


@pytest.fixture(scope="module")
def vector_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    mp = pytest.MonkeyPatch()
    try:
        return _generate(tmp_path_factory.mktemp("vec"), synth.build_floor(fixtures=True), mp)
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def default_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    mp = pytest.MonkeyPatch()
    try:
        return _generate(tmp_path_factory.mktemp("dflt"), synth.build_floor(), mp)
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def dark_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """УГО приборов нарисованы тёмными штрихами: по цвету оборудования не берутся."""
    floor = synth.build_floor()
    for _cls, (x0, y0, x1, y1), in_wet in synth.FIXTURE_RECTS:
        if in_wet:
            floor.outlines.append((x0, y0, x1, y1))
            floor.lines += [(x0 + 5, y0 + 10 * k, x0 + 15, y0 + 10 * k) for k in range(1, 40)]
    mp = pytest.MonkeyPatch()
    try:
        return _generate(tmp_path_factory.mktemp("dark"), floor, mp)
    finally:
        mp.undo()


def _lines(res: Result, layer: str, apt: int | None = None) -> list[Line3D]:
    return [
        ln
        for ln in res.lines
        if ln.layer == layer and ln.kind != "riser" and (apt is None or ln.apt == apt)
    ]


def _codes(res: Result) -> Counter[str]:
    return Counter(i.code for i in res.issues)


def test_vector_fixtures_recognized(vector_run: Run) -> None:
    """В санузле — ванна, унитаз, умывальник; в кухне — мойка; всё найдено по штрихам PDF."""
    _, fx, _ = vector_run
    assert len(fx) == 4
    for items in fx.values():
        assert sorted(f.cls for f in items) == ["basin", "bath", "kitchen_sink", "wc"]
        assert {f.source for f in items} == {"vector"}
        assert all(f.node is not None for f in items)
    room = {f.cls: f.room for f in fx[next(iter(fx))]}
    assert room["wc"] == "Санузел" and room["kitchen_sink"] == "Кухня"


def test_vector_fixtures_have_no_room_type_note(vector_run: Run) -> None:
    res, _, _ = vector_run
    assert "fixtures_by_room_type" not in _codes(res)


def test_dark_strokes_are_not_fixtures(dark_run: Run) -> None:
    """Тёмные штрихи того же габарита — не приборы: набор по типу помещения."""
    _, fx, _ = dark_run
    assert {f.source for items in fx.values() for f in items} == {"room_type"}


def test_fixture_classes_by_dims_and_paths() -> None:
    """Класс — по габариту и числу путей: унитаз с инсталляцией 802×736, поддон 802×802."""
    p = load_params()
    allowed = ["bath", "shower_tray", "wc", "basin"]
    assert fixvec.classify(p, 802, 736, 40, allowed) == "wc"
    assert fixvec.classify(p, 802, 802, 44, allowed) == "shower_tray"
    assert fixvec.classify(p, 601, 451, 49, allowed) == "basin"
    assert fixvec.classify(p, 601, 451, 5, allowed) is None  # у умывальника путей не меньше 25
    assert fixvec.classify(p, 1703, 701, 100, allowed) == "bath"


def test_default_set_by_room_type(default_run: Run) -> None:
    """Без УГО на плане — набор по типу помещения и замечание-справка по каждому помещению."""
    res, fx, _ = default_run
    for items in fx.values():
        assert sorted(f.cls for f in items) == ["basin", "bath", "kitchen_sink", "wc"]
        assert {f.source for f in items} == {"room_type"}
    assert _codes(res)["fixtures_by_room_type"] == 8  # санузел и кухня в 4 квартирах
    msg = next(i for i in res.issues if i.code == "fixtures_by_room_type").message
    assert msg.startswith("справка:") and "по типу помещения" in msg


def test_default_fixtures_keep_spacing(default_run: Run) -> None:
    _, fx, pl = default_run
    spacing = pl.p.num("fix_default_spacing_mm")
    for items in fx.values():
        wet = [f for f in items if f.room == "Санузел"]
        for i, a in enumerate(wet):
            for b in wet[i + 1 :]:
                d = ((a.xy[0] - b.xy[0]) ** 2 + (a.xy[1] - b.xy[1]) ** 2) ** 0.5
                assert d >= spacing - 1


def test_water_reaches_every_fixture(vector_run: Run) -> None:
    """В1 и Т3 доходят до приборов (высота подводки), Т3 не идёт к унитазу; Ø труб."""
    res, fx, pl = vector_run
    conn = pl.p.num_map("fix_conn_z_mm")
    for apt, items in fx.items():
        for layer, has_t3 in (("M-VK-V1", False), ("M-VK-T3", True)):
            ends = Counter(round(ln.pts[-1][2] - pl.zf) for ln in _lines(res, layer, apt))
            for f in items:
                z = round(conn[f.cls])
                if f.cls == "wc" and has_t3:
                    continue
                assert ends[z] >= 1, (apt, layer, f.cls)
        t3_z = {round(ln.pts[-1][2] - pl.zf) for ln in _lines(res, "M-VK-T3", apt)}
        assert round(conn["wc"]) not in t3_z
    dns = {ln.dn_mm for ln in _lines(res, "M-VK-V1") if ln.apt is not None}
    assert dns <= {16, 20} and 16 in dns


def test_water_runs_above_floor_from_meter(vector_run: Run) -> None:
    """У ввода — одна вертикаль от отметки ввода (ярус 2 или узел) до горизонтали квартиры."""
    res, fx, pl = vector_run
    z_apt = pl.zf + pl.p.num("wapt_z_above_floor_mm")
    for apt in fx:
        for layer in ("M-VK-V1", "M-VK-T3"):
            lines = _lines(res, layer, apt)
            assert any(
                len(ln.pts) == 2 and ln.pts[0][2] == pl.z_entry and ln.pts[1][2] == z_apt
                for ln in lines
            )
            assert any(all(p[2] == z_apt for p in ln.pts) and len(ln.pts) >= 2 for ln in lines)


def test_water_lines_are_inside_own_apartment(vector_run: Run) -> None:
    res, fx, pl = vector_run
    for apt in fx:
        for layer in ("M-VK-V1", "M-VK-T3"):
            for ln in _lines(res, layer, apt):
                for x, y, _ in ln.pts:
                    iy, ix = pl.m.gr.ij(x, y)
                    comp = pl.m.comps.get(int(pl.m.lab[iy, ix]))
                    assert comp is None or comp.apt in (None, apt)


def test_k1_falls_to_riser(vector_run: Run) -> None:
    """У квартиры 1 есть стояк К1 в шахте: z убывает к стояку, Ø110 после унитаза, Ø50 прочие."""
    res, fx, pl = vector_run
    sh = next(s for s in pl.m.shafts if "ВК" in s.systems and s.place == "apartment")
    apt = sh.apt
    assert apt is not None
    z_in = pl.zf + pl.p.num("k1apt_inlet_above_floor_mm")
    lines = _lines(res, "M-VK-K1", apt)
    assert lines
    zs = [p[2] for ln in lines for p in ln.pts]
    # вход в стояк по уклону ветки: не выше обычного, труба остаётся в пироге пола (Ø110: D/2 = 55)
    assert min(zs) <= z_in
    assert min(zs) >= pl.zf - (pl.p.num("floor_finish_mm") - 55)
    # z растёт при удалении от стояка: на цепочках дерева (kind route, горизонтальные)
    trunk = [ln for ln in lines if ln.kind == "route" and len({p[2] for p in ln.pts}) > 1]
    assert trunk
    for ln in trunk:
        a, b = ln.pts[0], ln.pts[-1]
        assert a[2] != b[2]
    assert {ln.dn_mm for ln in lines} >= {50, 110}
    wc = next(f for f in fx[apt] if f.cls == "wc")
    stub = next(
        ln
        for ln in lines
        if ln.dn_mm == 110 and ln.pts[-1][2] == pl.zf + pl.p.num_map("fix_outlet_z_mm")["wc"]
    )
    assert wc.node is not None and stub.pts[0][:2] == pytest.approx(pl.node_xy(wc.node))


def test_k1_slopes_match_params(vector_run: Run) -> None:
    """На прямом участке Ø50 уклон 0,03, на Ø110 — 0,02."""
    res, _, pl = vector_run
    apt = next(s.apt for s in pl.m.shafts if "ВК" in s.systems and s.place == "apartment")
    p = pl.p
    for ln in _lines(res, "M-VK-K1", apt):
        if ln.kind != "route":
            continue
        for a, b in zip(ln.pts, ln.pts[1:], strict=False):
            run = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            if run < 1.0:
                continue  # вертикаль у прибора
            slope = abs(b[2] - a[2]) / run
            want = p.num("k1apt_slope_110") if ln.dn_mm == 110 else p.num("k1apt_slope_50")
            assert slope == pytest.approx(want, rel=1e-3) or slope == 0.0


def test_apartments_without_riser_have_issue(vector_run: Run) -> None:
    res, fx, pl = vector_run
    sh_apt = next(s.apt for s in pl.m.shafts if "ВК" in s.systems and s.place == "apartment")
    no_riser = [i for i in res.issues if i.code == "k1_apt_no_riser"]
    assert len(no_riser) == len(fx) - 1
    for apt in fx:
        has = bool(_lines(res, "M-VK-K1", apt))
        assert has == (apt == sh_apt)


def test_fixture_nodes_per_system(vector_run: Run) -> None:
    """Один узел на прибор: системы — вода (кроме приборов без воды) и канализация."""
    res, fx, _ = vector_run
    marks = [n for n in res.nodes if n.kind == "fixture"]
    water = [n for n in marks if "water" in n.systems]
    sewer = [n for n in marks if "sewer" in n.systems]
    total = sum(len(v) for v in fx.values())
    assert len(marks) == total and len(sewer) == total and len(water) == total
    assert all(n.system == n.systems[0] for n in marks)
    assert len({(n.xy, n.apt, n.label) for n in marks}) == total  # дублей в одной точке нет
    assert {n.label for n in marks} == {"wc", "basin", "bath", "kitchen_sink"}


def test_per_apt_summary_lists_fixtures(vector_run: Run) -> None:
    res, fx, _ = vector_run
    for apt, items in fx.items():
        rows = res.per_apt[apt]["fixtures"]
        assert isinstance(rows, list) and len(rows) == len(items)


def test_params_are_registered_with_source() -> None:
    p = load_params()
    for key in ("fix_water", "fix_conn_z_mm", "wapt_dn_main_mm", "k1apt_slope_50"):
        assert p.dump()[key]["source"] == "assumed"


def test_gray_stroke_params_observed() -> None:
    dump = load_params().dump()
    assert dump["fix_stroke_gray"]["value"] == [0.667, 0.824]
    assert dump["fix_stroke_gray"]["source"] == "observed"
    assert "fix_stroke_dark_max" not in dump
