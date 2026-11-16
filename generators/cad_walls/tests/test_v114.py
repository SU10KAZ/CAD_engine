"""cad_walls v1.14: шахты по перемычкам, Т-колонны, допуск монолита, контроль классов, перемычки."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from ezdxf.document import Drawing
from ezdxf.layouts.layout import Modelspace
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from cad_walls.constructions import Construction
from cad_walls.openings import (
    End,
    Opening,
    _is_jamb_pair,
    _jamb_face_width,
    _pick_cut,
    lintel_issues,
)
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from tests import synth

Doc = dict[str, object]
Obj = dict[str, object]
Pt = list[float]

T = 200.0


def _f(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def _outer(msp: Modelspace) -> None:
    add = synth.add_rect
    layer = synth.MASONRY
    add(msp, layer, 0, 8000 - T, 10000, 8000)
    add(msp, layer, 0, 0, T, 8000)
    add(msp, layer, 10000 - T, 0, 10000, 8000)
    add(msp, layer, 0, 0, 10000, T)


def _build(
    tmp_path: Path,
    doc: Drawing,
    zones: Path | None = None,
    control: Path | None = None,
) -> Doc:
    path = tmp_path / "plan.dxf"
    doc.saveas(str(path))
    args = Args(dxf=path, params=None, out=tmp_path / "walls.json", zones=zones, control=control)
    return build(args).document


def _shaft_doc() -> Drawing:
    """Шахта 1 x 1 м в свету: южная стена прервана дверью 800 мм (разрыв), остальное замкнуто."""
    doc, msp = synth.new_doc()
    _outer(msp)
    layer = synth.MASONRY
    synth.add_rect(msp, layer, 4000, 3000, 4200, 4400)
    synth.add_rect(msp, layer, 5200, 3000, 5400, 4400)
    synth.add_rect(msp, layer, 4200, 4200, 5200, 4400)
    synth.add_rect(msp, layer, 4200, 3000, 4500, 3200)
    synth.add_rect(msp, layer, 5000, 3000, 5200, 3200)
    synth.add_door(doc, msp, "AR_DOOR_BLOCK_020", 4500, 2800, 5000, 3400)
    return doc


def _zones(tmp_path: Path, items: Sequence[Mapping[str, object]]) -> Path:
    path = tmp_path / "zones.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path


# квартира в стороне от шахты: зоны переданы, шахта в них не входит
APARTMENT = {
    "kind": "room_apartment",
    "shell": [[6000, 400], [9800, 400], [9800, 7600], [6000, 7600]],
}


def _holes(doc: Doc) -> list[Obj]:
    return cast(list[Obj], doc["slab_holes"])


def test_lintel_closed_shaft_is_slab_hole_with_zones(tmp_path: Path) -> None:
    out = _build(tmp_path, _shaft_doc(), zones=_zones(tmp_path, [APARTMENT]))
    (hole,) = _holes(out)
    assert hole["id"] == "h1"
    assert hole["source"] == "lintel_closed"
    assert hole["status"] == "candidate"
    assert _f(hole["area_mm2"]) == pytest.approx(1_000_000, rel=0.02)
    ring = Polygon([(p[0], p[1]) for p in cast(list[Pt], hole["shell"])])
    assert ring.contains(Polygon([(4300, 3300), (5100, 3300), (5100, 4100), (4300, 4100)]))


def test_no_lintel_holes_without_zones(tmp_path: Path) -> None:
    assert _holes(_build(tmp_path, _shaft_doc())) == []


def test_zone_over_shaft_removes_hole(tmp_path: Path) -> None:
    room = {
        "kind": "room_apartment",
        "shell": [[4200, 3200], [5200, 3200], [5200, 4200], [4200, 4200]],
    }
    out = _build(tmp_path, _shaft_doc(), zones=_zones(tmp_path, [APARTMENT, room]))
    assert _holes(out) == []


def test_small_zone_overlap_below_ratio_keeps_hole(tmp_path: Path) -> None:
    # зона заходит в шахту на 2 % её площади: отверстие остаётся
    edge = {"kind": "room_mop", "shell": [[4200, 4180], [5200, 4180], [5200, 4400], [4200, 4400]]}
    out = _build(tmp_path, _shaft_doc(), zones=_zones(tmp_path, [APARTMENT, edge]))
    assert len(_holes(out)) == 1


def test_stair_zone_removes_hole(tmp_path: Path) -> None:
    stair = {
        "kind": "door",
        "name": "Лестничная клетка",
        "shell": [[4100, 3100], [5300, 3100], [5300, 4300], [4100, 4300]],
    }
    out = _build(tmp_path, _shaft_doc(), zones=_zones(tmp_path, [APARTMENT, stair]))
    assert _holes(out) == []


def test_wall_ring_hole_keeps_id_and_lintel_holes_follow(tmp_path: Path) -> None:
    doc = _shaft_doc()
    # глухая шахта без двери: отверстие по стенам (h1), шахта с дверью идёт после него (h2)
    synth.add_poly(
        doc.modelspace(),
        synth.MONOLITH,
        Polygon(
            [(1000, 5000), (2400, 5000), (2400, 6400), (1000, 6400)],
            [[(1200, 5200), (2200, 5200), (2200, 6200), (1200, 6200)]],
        ),
    )
    out = _build(tmp_path, doc, zones=_zones(tmp_path, [APARTMENT]))
    holes = _holes(out)
    assert [h["id"] for h in holes] == ["h1", "h2"]
    assert holes[0]["reason"] == "enclosed_no_door"
    assert "source" not in holes[0]
    assert holes[1]["source"] == "lintel_closed"


def _cons(doc: Doc) -> list[Obj]:
    return cast(list[Obj], doc["constructions"])


def test_t_shaped_facade_column_is_monolith_column(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_union(msp, synth.MONOLITH, (0, 0, 500, 250), (125, 250, 375, 500))
    out = _build(tmp_path, doc)
    (con,) = _cons(out)
    assert con["kind"] == "monolith_column"
    assert _f(con["thickness_measured_mm"]) == pytest.approx(500, abs=1)
    assert con["thickness_nominal_mm"] == 500
    # объём по формуле портала: длина x номинал = площадь
    assert _f(con["length_axis_mm"]) * 500 == pytest.approx(_f(con["area_plan_mm2"]), rel=1e-3)


def test_large_or_rectangular_non_column_shapes_unchanged(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    # Г-образный пилон с габаритом больше 600 мм: остаётся пилоном/стеной
    synth.add_union(msp, synth.MONOLITH, (0, 0, 1500, 250), (0, 250, 250, 1000))
    # прямоугольный пилон 250 x 900 (не-Т): прежний вид
    synth.add_rect(msp, synth.MONOLITH, 4000, 0, 4250, 900)
    out = _build(tmp_path, doc)
    kinds = sorted(str(c["kind"]) for c in _cons(out))
    assert "monolith_column" not in kinds
    assert "monolith_pylon" in kinds


def test_monolith_tolerance_is_half_step(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 5000, 262)  # 12 мм от номинала 250: не совпадает
    synth.add_rect(msp, synth.MONOLITH, 0, 3000, 5000, 3258)  # 8 мм от номинала 250: совпадает
    out = _build(tmp_path, doc)
    by_t = sorted(_cons(out), key=lambda c: _f(c["thickness_measured_mm"]))
    assert by_t[0]["thickness_nominal_mm"] == 250
    assert by_t[1]["thickness_nominal_mm"] is None
    assert by_t[1]["thickness_status"] == "check"


def _control(tmp_path: Path, classes: dict[str, float]) -> Path:
    """Контроль движка: классы 80/100/200 — диапазоны толщины по радиусам раскрытия."""
    names = {"80": 80, "100": 100, "200": 200, "undetermined": None}
    body = {
        "masonry_by_thickness": {
            "open_radii_mm": [45.0, 75.0, 125.0],
            "classes": {
                k: {"area_m2": classes.get(k, 0.0), "nominal_thickness_mm": nominal}
                for k, nominal in names.items()
            },
        }
    }
    path = tmp_path / "control.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _wall_doc() -> Drawing:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 200)  # 1,0 м² кладки 200
    return doc


def _warnings(doc: Doc) -> list[Obj]:
    checks = cast(Obj, doc["checks"])
    return cast(list[Obj], checks["warnings"])


def test_class_area_gate_silent_without_control(tmp_path: Path) -> None:
    out = _build(tmp_path, _wall_doc())
    assert not [w for w in _warnings(out) if str(w["code"]).startswith("class_area")]


def test_class_area_gate_passes_within_tolerance(tmp_path: Path) -> None:
    out = _build(tmp_path, _wall_doc(), control=_control(tmp_path, {"200": 1.015}))
    assert not [w for w in _warnings(out) if str(w["code"]).startswith("class_area")]


def test_class_area_gate_warns_on_deviation(tmp_path: Path) -> None:
    out = _build(tmp_path, _wall_doc(), control=_control(tmp_path, {"200": 1.05, "100": 0.5}))
    found = [w for w in _warnings(out) if w["code"] == "class_area_mismatch"]
    assert len(found) == 2
    text = " ".join(str(w["message"]) for w in found)
    assert "класс 200 (150–250 мм)" in text and "класс 100 (90–150 мм)" in text
    assert "-4.76%" in text and "-100.00%" in text


def test_class_area_gate_unreadable_control(tmp_path: Path) -> None:
    bad = tmp_path / "control.json"
    bad.write_text("{}", encoding="utf-8")
    out = _build(tmp_path, _wall_doc(), control=bad)
    assert "class_area_control_unreadable" in [w["code"] for w in _warnings(out)]


def _lintel_ok(op: Obj) -> None:
    """Перемычка покрывает ширину проёма (недокрытие <= 10 мм) и параллельна проёму."""
    ring = [(_f(p[0]), _f(p[1])) for p in cast(list[Pt], op["lintel"])]
    dx, dy = (_f(v) for v in cast(Pt, op["direction"]))
    along = [x * dx + y * dy for x, y in ring]
    assert max(along) - min(along) >= _f(op["width_mm"]) - 10
    edge = (ring[1][0] - ring[0][0], ring[1][1] - ring[0][1])
    cross = abs(edge[0] * dy - edge[1] * dx) / math.hypot(*edge)
    assert math.degrees(math.asin(min(cross, 1.0))) <= 0.5


@pytest.mark.parametrize("stagger", [0.0, 50.0])
def test_lintel_covers_gap_and_is_parallel(tmp_path: Path, stagger: float) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 3000, 200)
    synth.add_rect(msp, synth.MONOLITH, 4950, stagger, 8000, 200 + stagger)
    out = _build(tmp_path, doc)
    ops = cast(list[Obj], out["openings"])
    assert ops
    for op in ops:
        if op["lintel"] is not None:
            _lintel_ok(op)


def test_abutting_partition_cuts_lintel_thickness_not_length(tmp_path: Path) -> None:
    """Стены разрыва смещены на 50 мм, перегородка 80 мм упирается в грань и заходит в проём."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 3000, 200)
    synth.add_rect(msp, synth.MONOLITH, 4950, 50, 8000, 250)
    synth.add_rect(msp, synth.MASONRY, 4900, -700, 4980, 50)
    out = _build(tmp_path, doc)
    (op,) = [o for o in cast(list[Obj], out["openings"]) if o["kind"] == "gap"]
    ring = [(_f(p[0]), _f(p[1])) for p in cast(list[Pt], op["lintel"])]
    xs, ys = [x for x, _ in ring], [y for _, y in ring]
    assert min(xs) == pytest.approx(3000, abs=1)
    assert max(xs) == pytest.approx(4950, abs=1)  # во всю ширину проёма
    assert max(ys) - min(ys) == pytest.approx(200, abs=1)  # по толщине уже 250 мм
    _lintel_ok(op)
    codes = [w["code"] for w in _warnings(out)]
    assert "lintel_short" not in codes


def test_pick_cut_prefers_thickness_unless_it_halves_the_lintel() -> None:
    options = [(12500.0, "s1", 4900.0), (97500.0, "u0", 50.0)]
    # из толщины 250 остаётся 200 (80 %): режется толщина, хотя потеря площади больше
    assert _pick_cut(options, (0.0, 250.0), 250.0, 0.5, True) == (97500.0, "u0", 50.0)
    # остаётся 100 из 250 (40 %): прежнее поведение, режется длина
    low = [(12500.0, "s1", 4900.0), (97500.0, "u0", 150.0)]
    assert _pick_cut(low, (0.0, 250.0), 250.0, 0.5, True) == (12500.0, "s1", 4900.0)
    # клин косого торца (не прямоугольный заход): прежнее поведение
    assert _pick_cut(options, (0.0, 250.0), 250.0, 0.5, False) == (12500.0, "s1", 4900.0)


def test_lintel_short_warning_names_opening_and_shortfall() -> None:
    op = Opening(
        id="gap-x",
        kind="gap",
        status="no_data",
        host_id=None,
        adjacent_ids=[],
        width=1950.0,
        width_source="gap",
        thickness=200.0,
        block_name=None,
        handle=None,
        center=(0.0, 0.0),
        direction=(1.0, 0.0),
        lintel=[(0.0, 0.0), (1900.0, 0.0), (1900.0, 200.0), (0.0, 200.0)],
    )
    (issue,) = lintel_issues([op], load_params(None))
    assert issue.code == "lintel_short"
    assert "gap-x" in issue.message and "50 мм" in issue.message
    op.lintel = [(0.0, 0.0), (1945.0, 0.0), (1945.0, 200.0), (0.0, 200.0)]
    assert lintel_issues([op], load_params(None)) == []


def _wall(cid: str, polygon: Polygon) -> Construction:
    return Construction(
        id=cid,
        kind="monolith_wall",
        family="monolith",
        polygon=polygon,
        axis=[],
        thickness_measured=200.0,
        thickness_nominal=200.0,
        length_axis=0.0,
    )


def _end(owner: int, x: float, y: float, dx: float) -> End:
    return End(owner, np.array([x, y], dtype=np.float64), np.array([dx, 0.0], dtype=np.float64))


def test_gap_between_corner_faces_is_not_jamb_pair() -> None:
    """Торцы — углы обстройки соседних шахт (грань 700 мм при толщине 200): разрыв не проём."""
    left = _wall("l", unary_union([box(0, 0, 2000, 200), box(1800, 0, 2000, 700)]))
    right = _wall("r", unary_union([box(3500, 0, 5500, 200), box(3500, 0, 3700, 700)]))
    assert not _is_jamb_pair([left, right], _end(0, 2000, 100, 1.0), _end(1, 3500, 100, -1.0))
    assert _jamb_face_width(left, _end(0, 2000, 100, 1.0)) == pytest.approx(700, abs=1)


def test_gap_between_straight_jambs_is_jamb_pair() -> None:
    left = _wall("l", box(0, 0, 2000, 200))
    right = _wall("r", box(3500, 0, 5500, 200))
    assert _is_jamb_pair([left, right], _end(0, 2000, 100, 1.0), _end(1, 3500, 100, -1.0))
    # одна сторона — угол: пара отбрасывается
    corner = _wall("r", unary_union([box(3500, 0, 5500, 200), box(3500, 0, 3700, 700)]))
    assert not _is_jamb_pair([left, corner], _end(0, 2000, 100, 1.0), _end(1, 3500, 100, -1.0))


def test_masonry_corner_faces_are_not_checked() -> None:
    """Кладка с углом у проёма-портала проверку граней не проходит: правило только для монолита."""
    left = _wall("l", unary_union([box(0, 0, 2000, 200), box(1800, 0, 2000, 700)]))
    right = _wall("r", unary_union([box(3500, 0, 5500, 200), box(3500, 0, 3700, 700)]))
    left.family = right.family = "masonry"
    assert _is_jamb_pair([left, right], _end(0, 2000, 100, 1.0), _end(1, 3500, 100, -1.0))


def test_gap_between_straight_jambs_stays_opening(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_rect(msp, synth.MASONRY, 3500, 0, 5500, 100)
    out = synth.run(tmp_path, doc)
    (gap,) = cast(list[Obj], out["openings"])
    assert gap["kind"] == "gap" and gap["lintel"] is not None
