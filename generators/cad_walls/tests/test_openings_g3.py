"""Проёмы v1.10: хозяин проёма, дубли и двустворчатые двери, перемычка в осях хозяина (ревью G3)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pytest
from shapely.affinity import rotate
from shapely.geometry import Polygon, box

from cad_walls.dxfin import Door
from cad_walls.openings import _bbox_gap
from tests import synth

Doc = dict[str, object]
Obj = dict[str, object]
Pt = list[float]


def _ops(doc: Doc, kind: str | None = None) -> list[Obj]:
    items = cast(list[Obj], doc["openings"])
    return [o for o in items if kind is None or o["kind"] == kind]


def _cons(doc: Doc) -> dict[str, Obj]:
    return {str(c["id"]): c for c in cast(list[Obj], doc["constructions"])}


def _f(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def _lintel(op: Obj) -> Polygon:
    return Polygon([(_f(p[0]), _f(p[1])) for p in cast(list[Pt], op["lintel"])])


def test_host_is_coaxial_partition_not_thick_perpendicular_monolith(tmp_path: Path) -> None:
    """Перегородка 100 у монолита 250 (Т-примыкание): хозяин и толщина перемычки — перегородка."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, -3000, 250, 3000)
    synth.add_rect(msp, synth.MASONRY, 1100, -50, 4000, 50)
    synth.add_door(doc, msp, "AR_DOOR_T", 250, -400, 1100, 450)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out, "door")
    cons = _cons(out)
    host = cons[str(op["host_id"])]
    assert host["kind"] == "masonry"
    assert op["thickness_mm"] == 100
    x0, y0, x1, y1 = _lintel(op).bounds
    assert (x0, x1) == pytest.approx((250, 1100), abs=2)
    assert (y0, y1) == pytest.approx((-50, 50), abs=2)


def test_host_falls_back_to_thicker_when_nothing_is_coaxial() -> None:
    """Без направления (старый вызов) хозяин — более толстая стена, как в v1.8."""
    from cad_walls.constructions import Construction
    from cad_walls.openings import _host

    def con(cid: str, t: float) -> Construction:
        return Construction(
            id=cid,
            kind="masonry",
            family="masonry",
            polygon=box(0, 0, 10, 10),
            axis=[[(0.0, 0.0), (10.0, 0.0)]],
            thickness_measured=t,
            thickness_nominal=t,
            length_axis=10.0,
        )

    cons = [con("a", 100), con("b", 250)]
    assert _host(cons, [0, 1]).id == "b"


def test_duplicate_door_inserts_make_one_opening(tmp_path: Path) -> None:
    """Два INSERT одной двери (почти та же позиция и размер) — один проём, один объём перемычки."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 2900, 0, 5000, 100)
    synth.add_door(doc, msp, "AR_DOOR_A", 2000, -400, 2900, 500)
    synth.add_door(doc, msp, "AR_DOOR_B", 2020, -390, 2920, 510)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    assert (op["kind"], op["status"]) == ("door", "ok")
    assert _lintel(op).area == pytest.approx(900 * 100, rel=0.01)


def test_second_door_on_taken_gap_does_not_double_lintel(tmp_path: Path) -> None:
    """Блок, смещённый дальше допуска дубля, не занимает разрыв повторно: перемычка одна."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 2900, 0, 5000, 100)
    synth.add_door(doc, msp, "AR_DOOR_A", 2000, -400, 2900, 500)
    synth.add_door(doc, msp, "AR_DOOR_B", 2150, -300, 3050, 600)
    out = synth.run(tmp_path, doc)
    ok = [o for o in _ops(out, "door") if o["status"] == "ok"]
    assert len(ok) == 1
    lintels = [_lintel(o) for o in _ops(out) if o["lintel"]]
    assert len(lintels) == 1


def test_double_door_from_two_inserts_is_one_opening(tmp_path: Path) -> None:
    """Две створки рядом на одном разрыве 1800: один проём с суммарной шириной."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 200)
    synth.add_rect(msp, synth.MASONRY, 3800, 0, 6000, 200)
    synth.add_door(doc, msp, "AR_DOOR_L1", 2000, -300, 2900, 600)
    synth.add_door(doc, msp, "AR_DOOR_L2", 2900, -300, 3800, 600)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    assert (op["kind"], op["status"], op["width_source"]) == ("door", "ok", "gap")
    assert _f(op["width_mm"]) == pytest.approx(1800, abs=2)
    x0, _, x1, _ = _lintel(op).bounds
    assert (x0, x1) == pytest.approx((2000, 3800), abs=2)
    warnings = cast(Obj, out["checks"])["warnings"]
    assert not [w for w in cast(list[Obj], warnings) if w["code"] == "door_without_gap"]


def test_overlapping_blocks_are_not_leaf_pair() -> None:
    """Блоки, вдавленные друг в друга по обеим осям, — разные двери в перпендикулярных стенах."""
    a = Door("A", "1", (0.0, 0.0), 1270.0, 1080.0)
    b = Door("B", "2", (525.0, -575.0), 1080.0, 1270.0)
    assert _bbox_gap(a, b) is None
    c = Door("C", "3", (1175.0, 0.0), 1080.0, 1080.0)
    assert _bbox_gap(a, c) == pytest.approx(0.0, abs=1e-6)


def _assert_rect_along(op: Obj) -> None:
    pts = [(_f(p[0]), _f(p[1])) for p in cast(list[Pt], op["lintel"])]
    dx, dy = (_f(v) for v in cast(Pt, op["direction"]))
    assert len(pts) == 4
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1], strict=True):
        length = math.hypot(x1 - x0, y1 - y0)
        cos_d = abs((x1 - x0) * dx + (y1 - y0) * dy) / length
        cos_n = abs((x1 - x0) * -dy + (y1 - y0) * dx) / length
        assert max(cos_d, cos_n) == pytest.approx(1.0, abs=1e-6)


def test_rotated_wall_lintel_has_full_thickness(tmp_path: Path) -> None:
    """Стена под 30°: перемычка — прямоугольник вдоль оси на всю толщину 200, с торца до торца."""
    doc, msp = synth.new_doc()
    origin = (0.0, 0.0)
    for x0, x1 in ((0, 2000), (2900, 5000)):
        synth.add_poly(msp, synth.MASONRY, rotate(box(x0, 0, x1, 200), 30, origin=origin))
    gap = rotate(box(2000, -300, 2900, 500), 30, origin=origin)
    bx0, by0, bx1, by1 = gap.bounds
    synth.add_door(doc, msp, "AR_DOOR_ROT", bx0, by0, bx1, by1)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    assert (op["kind"], op["status"]) == ("door", "ok")
    assert _f(op["width_mm"]) == pytest.approx(900, abs=3)
    _assert_rect_along(op)
    lintel = _lintel(op)
    assert lintel.area == pytest.approx(900 * 200, rel=0.02)
    want = rotate(box(2000, 0, 2900, 200), 30, origin=origin)
    assert lintel.symmetric_difference(want).area < 0.03 * want.area


def test_gap_lintel_between_skew_ends_stays_in_axis_and_off_walls(tmp_path: Path) -> None:
    """Разрыв без блока между косыми торцами: прямоугольник по оси, на стены не заходит."""
    doc, msp = synth.new_doc()
    left = Polygon([(0, 0), (2000, 0), (2200, 200), (0, 200)])
    right = Polygon([(3000, 0), (5000, 0), (5000, 200), (3200, 200)])
    synth.add_poly(msp, synth.MASONRY, left)
    synth.add_poly(msp, synth.MASONRY, right)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out, "gap")
    assert op["lintel"] is not None
    _assert_rect_along(op)
    lintel = _lintel(op)
    assert lintel.intersection(left).area < 25
    assert lintel.intersection(right).area < 25
    x0, y0, x1, y1 = lintel.bounds
    assert (y0, y1) == pytest.approx((0, 200), abs=2)
    assert 2100 <= x0 <= 2210 and 2990 <= x1 <= 3110


def test_lintel_uses_actual_jamb_faces_when_axis_is_offset(tmp_path: Path) -> None:
    """Грани торцов смещены от оси хозяина: перемычка закрывает обе грани, а не стоит по оси."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 200)
    synth.add_rect(msp, synth.MASONRY, 2900, 40, 5000, 240)
    synth.add_door(doc, msp, "AR_DOOR_OFF", 2000, -400, 2900, 500)
    out = synth.run(tmp_path, doc)
    (op,) = _ops(out)
    x0, y0, x1, y1 = _lintel(op).bounds
    assert (x0, y0, x1, y1) == pytest.approx((2000, 0, 2900, 240), abs=2)
