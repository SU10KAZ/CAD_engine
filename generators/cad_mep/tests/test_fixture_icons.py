"""Значки приборов санузлов и кухонь: слои M-SAN-* в DXF и превью, поле fixtures в кандидате."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from ezdxf.entities.lwpolyline import LWPolyline
from ezdxf.filemanagement import readfile

from cad_mep import fixicons
from cad_mep.layers import SAN_LAYERS
from cad_mep.result import Result
from tests import synth
from tests.test_apt_wet import FOLDER, Run, _generate

RunDir = tuple[Run, Path]


@pytest.fixture(scope="module")
def vector_dir(tmp_path_factory: pytest.TempPathFactory) -> RunDir:
    mp = pytest.MonkeyPatch()
    try:
        tmp = tmp_path_factory.mktemp("icons")
        run = _generate(tmp, synth.build_floor(fixtures=True), mp)
        return run, tmp / "out" / "views" / FOLDER
    finally:
        mp.undo()


def _candidate(folder: Path) -> dict[str, object]:
    data = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_dxf_has_one_figure_per_fixture_on_class_layer(vector_dir: RunDir) -> None:
    (res, fx, _), folder = vector_dir
    doc = readfile(str(folder / "mep_routes.dxf"))
    on_layer = Counter(e.dxf.layer for e in doc.modelspace() if e.dxf.layer in SAN_LAYERS.values())
    expected = Counter(SAN_LAYERS[f.cls] for items in fx.values() for f in items)
    assert expected and on_layer == expected
    assert all(name in doc.layers for name in SAN_LAYERS.values())
    colors = {doc.layers.get(name).dxf.color for name in SAN_LAYERS.values()}
    assert len(colors) == 1
    for e in doc.modelspace():
        if e.dxf.layer in SAN_LAYERS.values() and isinstance(e, LWPolyline):
            assert e.closed
    assert not [n for n in res.nodes if n.kind == "fixture" and n.label not in SAN_LAYERS]


def test_fixture_circles_left_m_node(vector_dir: RunDir) -> None:
    """Прибор не рисуется кружком M-NODE: остаются узлы других видов."""
    (_, _, _), folder = vector_dir
    doc = readfile(str(folder / "mep_routes.dxf"))
    m_node = [e for e in doc.modelspace() if e.dxf.layer == "M-NODE"]
    assert m_node  # коллекторы, приборы отопления и пр. на месте
    totals = sum(len(v) for v in vector_dir[0][1].values())
    all_nodes = sum(1 for n in vector_dir[0][0].nodes if n.layer == "M-NODE")
    assert len(m_node) == all_nodes - totals


def test_candidate_fixtures_match_totals_and_icons(vector_dir: RunDir) -> None:
    (res, _, _), folder = vector_dir
    cand = _candidate(folder)
    rows = cand["fixtures"]
    totals = cand["fixtures_totals"]
    assert isinstance(rows, list) and isinstance(totals, dict)
    assert Counter(r["cls"] for r in rows) == Counter(totals)
    assert set(rows[0]) == {"apt", "room", "cls", "source", "x_mm", "y_mm", "layer"}
    assert all(r["layer"] == SAN_LAYERS[r["cls"]] for r in rows)
    assert {r["source"] for r in rows} == {"vector"}
    # те же координаты, что у значков в DXF: центр прямоугольника значка
    doc = readfile(str(folder / "mep_routes.dxf"))
    centers = set()
    for e in doc.modelspace():
        if e.dxf.layer in SAN_LAYERS.values() and isinstance(e, LWPolyline):
            pts = list(e.get_points())
            centers.add(
                (
                    round(sum(p[0] for p in pts) / len(pts), 1),
                    round(sum(p[1] for p in pts) / len(pts), 1),
                )
            )
    assert {(r["x_mm"], r["y_mm"]) for r in rows if r["cls"] != "mop_sink"} == centers
    assert cand["fixtures_per_apt"]
    assert len(rows) == len(fixicons.icons(res))


def test_preview_lists_sanitary_layers(vector_dir: RunDir) -> None:
    (_, fx, _), folder = vector_dir
    preview = json.loads((folder / "preview.json").read_text(encoding="utf-8"))
    layers = preview["layers"]
    used = {SAN_LAYERS[f.cls] for items in fx.values() for f in items}
    assert used <= set(layers)
    count = Counter(layers[p["layer"]] for p in preview["paths"] if layers[p["layer"]] in used)
    assert count == Counter(SAN_LAYERS[f.cls] for items in fx.values() for f in items)
    for p in preview["paths"]:
        if layers[p["layer"]] in used:
            assert p["closed"] and p["points"][:2] == p["points"][-2:]


def test_default_set_also_gets_icons(tmp_path: Path) -> None:
    """Приборы «по типу помещения» тоже получают значки; источник в candidate — room_type."""
    mp = pytest.MonkeyPatch()
    try:
        run = _generate(tmp_path, synth.build_floor(), mp)
    finally:
        mp.undo()
    cand = _candidate(tmp_path / "out" / "views" / FOLDER)
    rows = cand["fixtures"]
    assert isinstance(rows, list) and rows
    assert {r["source"] for r in rows} == {"room_type"}
    totals = cand["fixtures_totals"]
    assert isinstance(totals, dict) and Counter(r["cls"] for r in rows) == Counter(totals)
    assert len(fixicons.icons(run[0])) == len(rows)


def test_icon_shapes_and_mop_sink_circle() -> None:
    res = Result()
    res.per_apt[1] = {
        "fixtures": [
            {"cls": c, "room": "r", "source": "vector", "xy": [100.0, 200.0]}
            for c in ("bath", "wc", "mop_sink")
        ]
    }
    bath, wc, mop = fixicons.icons(res)
    xs = [p[0] for p in bath.ring()]
    ys = [p[1] for p in bath.ring()]
    assert (max(xs) - min(xs), max(ys) - min(ys)) == (1700.0, 700.0)
    assert (max(p[0] for p in wc.ring()) - min(p[0] for p in wc.ring())) == 400.0
    assert mop.layer == "M-SAN-MOPSINK" and mop.size is None
    assert all(abs(((x - 100) ** 2 + (y - 200) ** 2) ** 0.5 - 150) < 1e-6 for x, y in mop.ring())
