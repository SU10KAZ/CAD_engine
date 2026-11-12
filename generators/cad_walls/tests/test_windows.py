"""Окна плана АР: слой 04_ОКНА -> проёмы kind window (ok по разрыву, no_data по пролёту)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from ezdxf.document import Drawing
from ezdxf.layouts.layout import Modelspace

from tests import synth

Doc = dict[str, object]
Obj = dict[str, object]
WINDOWS = "04_ОКНА"


def _add_bay(
    doc: Drawing,
    msp: Modelspace,
    bay_id: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    length: int | None = None,
) -> str:
    if WINDOWS not in doc.layers:
        doc.layers.add(WINDOWS)
    if "AR_PLAN_PASS" not in doc.appids:
        doc.appids.new("AR_PLAN_PASS")
    line = msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True)
    line.dxf.layer = WINDOWS
    size = round(max(x1 - x0, y1 - y0)) if length is None else length
    line.set_xdata(
        "AR_PLAN_PASS",
        [(1000, "window_bay"), (1071, 82), (1000, f"bay_id={bay_id}"), (1000, f"length_mm={size}")],
    )
    return str(line.dxf.handle)


def _ops(doc: Doc, kind: str | None = None) -> list[Obj]:
    items = cast(list[Obj], doc["openings"])
    return [o for o in items if kind is None or o["kind"] == kind]


def _f(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def _codes(doc: Doc) -> list[str]:
    checks = cast(Obj, doc["checks"])
    return [str(w["code"]) for w in cast(list[Obj], checks["warnings"])]


def test_gap_covered_by_bay_becomes_window_ok(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 3500, 0, 5500, 100)
    handle = _add_bay(doc, msp, "GLAZING_BAY_003", 2000, 0, 3500, 100)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    assert (op["kind"], op["status"], op["width_source"]) == ("window", "ok", "gap")
    assert _f(op["width_mm"]) == pytest.approx(1500, abs=2)
    assert op["handle"] == handle
    assert op["window"] == {"bay_id": "GLAZING_BAY_003"}
    assert op["leaf"] is None
    assert op["block_name"] is None
    assert op["lintel"] is not None
    assert op["opening_height_mm"] is None
    assert op["opening_height_status"] == "unknown"
    assert len(cast(list[str], op["adjacent_ids"])) == 2
    assert "door_without_gap" not in _codes(out)


def test_bay_overlapping_gap_by_half_is_window_ok(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 3500, 0, 5500, 100)
    # пролёт 2750..4250 (1500): разрыв 2000..3500 перекрывает его ровно наполовину
    _add_bay(doc, msp, "GLAZING_BAY_001", 2750, 0, 4250, 100)
    out = synth.run(tmp_path, doc)
    assert [(o["kind"], o["status"]) for o in _ops(out)] == [("window", "ok")]


def test_bay_without_gap_is_window_no_data_with_lintel(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 100)
    handle = _add_bay(doc, msp, "GLAZING_BAY_007", 1000, 0, 2000, 100)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    cons = {str(c["id"]): c for c in cast(list[Obj], out["constructions"])}
    assert (op["kind"], op["status"], op["width_source"]) == ("window", "no_data", "window_bay")
    assert _f(op["width_mm"]) == pytest.approx(1000, abs=1)
    assert op["thickness_mm"] == 100
    assert op["host_id"] in cons
    assert op["adjacent_ids"] == [op["host_id"]]
    assert op["handle"] == handle
    assert op["window"] == {"bay_id": "GLAZING_BAY_007"}
    assert op["leaf"] is None
    assert op["block_name"] is None
    assert op["opening_height_mm"] is None
    assert op["opening_height_status"] == "unknown"
    lintel = cast(list[list[float]], op["lintel"])
    assert len(lintel) == 4
    xs = [p[0] for p in lintel]
    ys = [p[1] for p in lintel]
    assert (min(xs), max(xs)) == pytest.approx((1000, 2000), abs=1)
    assert (min(ys), max(ys)) == pytest.approx((0, 100), abs=1)
    area = sum(
        lintel[i][0] * lintel[(i + 1) % 4][1] - lintel[(i + 1) % 4][0] * lintel[i][1]
        for i in range(4)
    )
    assert area > 0  # против часовой, как перемычка двери


def test_small_overlap_keeps_gap_and_bay_is_no_data(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 3500, 0, 6500, 100)
    # пролёт 3200..4700: разрыв 2000..3500 перекрывает его на 300 из 1500 (20 %)
    _add_bay(doc, msp, "GLAZING_BAY_002", 3200, 0, 4700, 100)
    out = synth.run(tmp_path, doc)
    assert [(o["kind"], o["status"]) for o in _ops(out)] == [
        ("gap", "no_data"),
        ("window", "no_data"),
    ]
    gap, window = _ops(out)
    assert gap["handle"] is None
    assert gap["width_source"] == "gap"
    assert window["width_source"] == "window_bay"
    assert "window" not in gap


def _door_bay_doc(
    doc: Drawing, msp: Modelspace, door_x0: float, door_x1: float, bay: tuple[float, float]
) -> None:
    """Стена с дверным разрывом [door_x0, door_x1] и пролёт окна bay вдоль неё."""
    synth.add_rect(msp, synth.MASONRY, 0, 0, door_x0, 100)
    synth.add_rect(msp, synth.MASONRY, door_x1, 0, 6000, 100)
    synth.add_door(doc, msp, "AR_DOOR_BLOCK_W", door_x0, -400, door_x1, 500)
    _add_bay(doc, msp, "GLAZING_BAY_011", bay[0], 0, bay[1], 100)


def test_door_in_bay_leaves_window_on_larger_rest(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _door_bay_doc(doc, msp, 1050, 1950, (0, 3300))
    out = synth.run(tmp_path, doc)
    (door,) = _ops(out, "door")
    (window,) = _ops(out, "window")
    assert door["status"] == "ok"
    assert _f(door["width_mm"]) == pytest.approx(900, abs=2)
    assert (window["status"], window["width_source"]) == ("no_data", "window_bay")
    assert _f(window["width_mm"]) == pytest.approx(1350, abs=2)
    assert window["window"] == {"bay_id": "GLAZING_BAY_011"}
    centre = cast(list[float], window["center"])
    assert centre[0] == pytest.approx(2625, abs=2)
    xs = [p[0] for p in cast(list[list[float]], window["lintel"])]
    assert (min(xs), max(xs)) == pytest.approx((1950, 3300), abs=2)
    warnings = cast(list[Obj], cast(Obj, out["checks"])["warnings"])
    (item,) = [w for w in warnings if w["code"] == "window_bay_door_overlap"]
    assert "GLAZING_BAY_011" in str(item["message"])
    assert str(door["id"]) in str(item["message"])


def test_door_covering_bay_removes_window(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    # дверь 1000..2800 в пролёте 900..3000: остатки 100 и 200 мм — меньше 300
    _door_bay_doc(doc, msp, 1000, 2800, (900, 3000))
    out = synth.run(tmp_path, doc)
    assert [o["kind"] for o in _ops(out)] == ["door"]
    assert _codes(out).count("window_bay_door_overlap") == 1


def test_door_beside_bay_keeps_window(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    # дверь 3000..3900 рядом с пролётом 800..2300, без перекрытия
    _door_bay_doc(doc, msp, 3000, 3900, (800, 2300))
    out = synth.run(tmp_path, doc)
    assert sorted(str(o["kind"]) for o in _ops(out)) == ["door", "window"]
    (window,) = _ops(out, "window")
    assert _f(window["width_mm"]) == pytest.approx(1500, abs=2)
    assert "window_bay_door_overlap" not in _codes(out)


def test_door_slightly_inside_bay_is_not_in_bay(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    # дверь 2000..2900, пролёт 2800..4300: перекрытие 100 из 900 мм ширины двери
    _door_bay_doc(doc, msp, 2000, 2900, (2800, 4300))
    out = synth.run(tmp_path, doc)
    (window,) = _ops(out, "window")
    assert _f(window["width_mm"]) == pytest.approx(1500, abs=2)
    assert "window_bay_door_overlap" not in _codes(out)


def test_dxf_without_window_layer_is_unchanged(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 3500, 0, 5500, 100)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    assert (op["kind"], op["status"], op["width_source"]) == ("gap", "no_data", "gap")
    assert not {"window", "opening_height_mm", "opening_height_status"} & set(op)


def test_bay_without_host_is_skipped_with_warning(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 100)
    _add_bay(doc, msp, "GLAZING_BAY_009", 1000, 4000, 2000, 4100)
    out = synth.run(tmp_path, doc)
    assert _ops(out) == []
    assert "window_bay_without_host" in _codes(out)


def test_polyline_without_window_xdata_is_not_a_bay(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 100)
    doc.layers.add(WINDOWS)
    line = msp.add_lwpolyline([(1000, 0), (2000, 0), (2000, 100), (1000, 100)], close=True)
    line.dxf.layer = WINDOWS
    assert _ops(synth.run(tmp_path, doc)) == []
