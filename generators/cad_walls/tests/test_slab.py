"""Данные 3D-вида: контур плиты, отверстия-кандидаты, перемычки проёмов (ADR-0039)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pytest
from ezdxf.layouts.layout import Modelspace
from shapely.geometry import Polygon

from cad_walls.pipeline import Args, build
from tests import synth

Doc = dict[str, object]
Obj = dict[str, object]
Pt = list[float]

T = 200.0  # толщина стен синтетического этажа


def _f(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def _poly(ring: object) -> Polygon:
    return Polygon([(_f(p[0]), _f(p[1])) for p in cast(list[Pt], ring)])


def _outer_walls(msp: Modelspace, gap: tuple[float, float] | None = None) -> None:
    """Прямоугольный этаж 10 x 8 м; в южной стене по желанию разрыв `gap` (x0, x1)."""
    add = synth.add_rect
    layer = synth.MASONRY
    add(msp, layer, 0, 8000 - T, 10000, 8000)  # север
    add(msp, layer, 0, 0, T, 8000)  # запад
    add(msp, layer, 10000 - T, 0, 10000, 8000)  # восток
    if gap is None:
        add(msp, layer, 0, 0, 10000, T)
    else:
        add(msp, layer, 0, 0, gap[0], T)
        add(msp, layer, gap[1], 0, 10000, T)


def _slab(doc: Doc) -> Obj:
    slab = doc["slab"]
    assert isinstance(slab, dict)
    # Плита — конструкция листа (v1.7): адрес и вид для API конструкций.
    assert slab["id"] == "slab"
    assert slab["kind"] == "floor_slab"
    return cast(Obj, slab)


def _holes(doc: Doc) -> list[Obj]:
    return cast(list[Obj], doc["slab_holes"])


def test_slab_closes_facade_gap(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp, gap=(4000, 5200))  # разрыв 1200 мм
    out = synth.run(tmp_path, doc)
    slab = _slab(out)
    shell = _poly(slab["shell"])
    assert shell.is_valid
    assert _f(slab["area_mm2"]) == pytest.approx(10000 * 8000, rel=1e-3)
    assert _f(slab["close_radius_mm"]) == 1500
    assert shell.area == pytest.approx(_f(slab["area_mm2"]), abs=1.0)
    assert _holes(out) == []


def test_slab_has_no_inner_rings_and_is_ccw(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp)
    out = synth.run(tmp_path, doc)
    shell = _poly(_slab(out)["shell"])
    assert shell.exterior.is_ccw
    assert not list(shell.interiors)


def test_enclosed_shaft_is_one_hole(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp)
    # шахта 1 x 1 м в свету, стены 200 мм, замкнутая без двери
    synth.add_poly(
        msp,
        synth.MONOLITH,
        Polygon(
            [(4000, 3000), (5400, 3000), (5400, 4400), (4000, 4400)],
            [[(4200, 3200), (5200, 3200), (5200, 4200), (4200, 4200)]],
        ),
    )
    out = synth.run(tmp_path, doc)
    (hole,) = _holes(out)
    assert hole["id"] == "h1"
    assert hole["status"] == "candidate"
    assert hole["reason"] == "enclosed_no_door"
    assert _f(hole["area_mm2"]) == pytest.approx(1_000_000, rel=1e-3)
    assert _poly(hole["shell"]).within(_poly(_slab(out)["shell"]))
    # внешний контур плиты не получает отверстий
    assert not list(_poly(_slab(out)["shell"]).interiors)


def test_room_with_door_is_not_hole(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp)
    # комната 1 x 1 м в свету: южная стена комнаты прервана дверью 800 мм
    layer = synth.MASONRY
    synth.add_rect(msp, layer, 4000, 3000, 4200, 4400)
    synth.add_rect(msp, layer, 5200, 3000, 5400, 4400)
    synth.add_rect(msp, layer, 4200, 4200, 5200, 4400)
    synth.add_rect(msp, layer, 4200, 3000, 4500, 3200)
    synth.add_rect(msp, layer, 5000, 3000, 5200, 3200)
    synth.add_door(doc, msp, "AR_DOOR_BLOCK_020", 4500, 2800, 5000, 3400)
    out = synth.run(tmp_path, doc)
    assert _holes(out) == []


def test_no_walls_gives_null_slab_and_warning(tmp_path: Path) -> None:
    doc, _ = synth.new_doc()
    out = synth.run(tmp_path, doc)
    assert out["slab"] is None
    assert out["slab_holes"] == []
    checks = cast(Obj, out["checks"])
    codes = [w["code"] for w in cast(list[Obj], checks["warnings"])]
    assert "slab_missing" in codes


def _door_doc(tmp_path: Path, *, vertical: bool) -> Obj:
    doc, msp = synth.new_doc()
    if vertical:
        synth.add_rect(msp, synth.MASONRY, 0, 0, 100, 2000)
        synth.add_rect(msp, synth.MASONRY, 0, 2900, 100, 5000)
        synth.add_door(doc, msp, "AR_DOOR_BLOCK_030", -400, 2000, 500, 2900)
    else:
        synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
        synth.add_rect(msp, synth.MASONRY, 2900, 0, 5000, 100)
        synth.add_door(doc, msp, "AR_DOOR_BLOCK_030", 2000, -400, 2900, 500)
    out = synth.run(tmp_path, doc)
    (op,) = cast(list[Obj], out["openings"])
    return op


@pytest.mark.parametrize("vertical", [False, True])
def test_lintel_matches_width_and_thickness(tmp_path: Path, vertical: bool) -> None:
    op = _door_doc(tmp_path, vertical=vertical)
    dx, dy = (_f(v) for v in cast(Pt, op["direction"]))
    assert math.hypot(dx, dy) == pytest.approx(1.0, abs=1e-5)
    assert dx > 0 or (dx == 0 and dy > 0)
    expected = (0.0, 1.0) if vertical else (1.0, 0.0)
    assert (dx, dy) == pytest.approx(expected, abs=1e-5)
    pts = [(_f(p[0]), _f(p[1])) for p in cast(list[Pt], op["lintel"])]
    assert len(pts) == 4
    width, thick = _f(op["width_mm"]), _f(op["thickness_mm"])
    along = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    across = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    assert along == pytest.approx(width, abs=0.2)
    assert across == pytest.approx(thick, abs=0.2)
    cx, cy = (_f(v) for v in cast(Pt, op["center"]))
    assert sum(p[0] for p in pts) / 4 == pytest.approx(cx, abs=0.2)
    assert sum(p[1] for p in pts) / 4 == pytest.approx(cy, abs=0.2)
    assert Polygon(pts).exterior.is_ccw


def test_lintel_null_without_thickness(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 100)
    synth.add_door(doc, msp, "AR_DOOR_BLOCK_031", 9000, 9000, 9900, 9900)  # вдали от стен
    out = synth.run(tmp_path, doc)
    (op,) = cast(list[Obj], out["openings"])
    assert op["thickness_mm"] is None
    assert op["lintel"] is None


def test_slab_output_is_deterministic(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp, gap=(4000, 5200))
    synth.add_poly(
        msp,
        synth.MONOLITH,
        Polygon(
            [(6000, 3000), (7400, 3000), (7400, 4400), (6000, 4400)],
            [[(6200, 3200), (7200, 3200), (7200, 4200), (6200, 4200)]],
        ),
    )
    path = tmp_path / "plan.dxf"
    doc.saveas(str(path))
    texts = [
        json.dumps(build(Args(dxf=path, params=None, out=tmp_path / "w.json")).document)
        for _ in range(2)
    ]
    assert texts[0] == texts[1]
    assert '"slab_holes":[{"id":"h1"' in texts[0].replace(" ", "")


def _warning_codes(doc: Doc) -> list[str]:
    checks = cast(Obj, doc["checks"])
    return [str(w["code"]) for w in cast(list[Obj], checks["warnings"])]


def test_slab_steps_radius_for_wide_perimeter_gaps(tmp_path: Path) -> None:
    # Здание 40 x 30 м, в южной стене два проезда по 5 м: радиус 1500 даёт рваный контур.
    doc, msp = synth.new_doc()
    add, layer = synth.add_rect, synth.MASONRY
    add(msp, layer, 0, 30000 - T, 40000, 30000)  # север
    add(msp, layer, 0, 0, T, 30000)  # запад
    add(msp, layer, 40000 - T, 0, 40000, 30000)  # восток
    add(msp, layer, 0, 0, 8000, T)
    add(msp, layer, 13000, 0, 25000, T)
    add(msp, layer, 30000, 0, 40000, T)
    out = synth.run(tmp_path, doc)
    slab = _slab(out)
    assert 2500 <= _f(slab["close_radius_mm"]) <= 3000  # разрыв 5 м смыкается при радиусе >= 2500
    assert _f(slab["area_mm2"]) == pytest.approx(40000 * 30000, rel=0.02)
    assert "slab_close_radius_stepped" in _warning_codes(out)


def test_slab_compact_building_keeps_default_radius(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp, gap=(4000, 5200))
    out = synth.run(tmp_path, doc)
    assert _f(_slab(out)["close_radius_mm"]) == 1500
    assert "slab_close_radius_stepped" not in _warning_codes(out)


def _box_walls(msp: Modelspace, x0: float, y0: float, x1: float, y1: float) -> None:
    """Замкнутая коробка из четырёх стен кладки по габариту (x0, y0)-(x1, y1)."""
    add, layer = synth.add_rect, synth.MASONRY
    add(msp, layer, x0, y1 - T, x1, y1)
    add(msp, layer, x0, y0, x1, y0 + T)
    add(msp, layer, x0, y0, x0 + T, y1)
    add(msp, layer, x1 - T, y0, x1, y1)


def _parts(slab: Obj) -> list[Obj]:
    return cast(list[Obj], slab["parts"])


def test_slab_single_part_has_one_item_in_parts(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp)
    slab = _slab(synth.run(tmp_path, doc))
    (part,) = _parts(slab)
    assert part["shell"] == slab["shell"]
    assert part["area_mm2"] == slab["area_mm2"]


def test_slab_keeps_two_separate_buildings(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _box_walls(msp, 0, 0, 10000, 8000)  # 80 м2
    _box_walls(msp, 30000, 0, 38000, 6000)  # 48 м2, в 20 м от первого
    # шахта в меньшей части: замкнутая, без двери
    synth.add_poly(
        msp,
        synth.MONOLITH,
        Polygon(
            [(33000, 2000), (33800, 2000), (33800, 2800), (33000, 2800)],
            [[(33200, 2200), (33600, 2200), (33600, 2600), (33200, 2600)]],
        ),
    )
    out = synth.run(tmp_path, doc)
    slab = _slab(out)
    parts = _parts(slab)
    assert len(parts) == 2
    areas = [_f(p["area_mm2"]) for p in parts]
    assert areas[0] == pytest.approx(80_000_000, rel=1e-3)
    assert areas[1] == pytest.approx(48_000_000, rel=1e-3)
    assert areas[0] >= areas[1]
    assert _f(slab["area_mm2"]) == pytest.approx(sum(areas), abs=2.0)
    # shell — самая большая часть, как раньше
    assert slab["shell"] == parts[0]["shell"]
    assert _poly(slab["shell"]).area == pytest.approx(80_000_000, rel=1e-3)
    # отверстие меньшей части попало в slab_holes и лежит внутри второй части
    (hole,) = _holes(out)
    assert _poly(hole["shell"]).within(_poly(parts[1]["shell"]))
    # многочастность — норма, предупреждений о плите нет
    assert "slab_close_radius_stepped" not in _warning_codes(out)
    assert [c for c in _warning_codes(out) if c.startswith("slab_")] == ["slab_without_zones"]


def test_slab_radius_choice_matches_single_shell_metric(tmp_path: Path) -> None:
    # Регрессия к e854aae: радиус замыкания выбирается по компактности самой большой части
    # (площадь контура / выпуклая оболочка всех стен), многочастность — только после выбора радиуса.
    doc, msp = synth.new_doc()
    add, layer = synth.add_rect, synth.MASONRY
    add(msp, layer, 0, 30000 - T, 40000, 30000)
    add(msp, layer, 0, 0, T, 30000)
    add(msp, layer, 40000 - T, 0, 40000, 30000)
    add(msp, layer, 0, 0, 8000, T)
    add(msp, layer, 13000, 0, 25000, T)
    add(msp, layer, 30000, 0, 40000, T)
    slab = _slab(synth.run(tmp_path, doc))
    assert _f(slab["close_radius_mm"]) == 2500  # значение e854aae
    assert _f(slab["area_mm2"]) == 1_200_000_000  # значение e854aae
    assert len(_parts(slab)) == 1


def test_slab_two_buildings_keep_default_radius_like_before(tmp_path: Path) -> None:
    # Два корпуса в 20 м друг от друга: радиус остаётся 1500, как в e854aae (новая метрика его
    # меняла); большая часть и её контур те же, меньшая добавлена в parts.
    doc, msp = synth.new_doc()
    _box_walls(msp, 0, 0, 10000, 8000)
    _box_walls(msp, 30000, 0, 38000, 6000)
    out = synth.run(tmp_path, doc)
    slab = _slab(out)
    assert _f(slab["close_radius_mm"]) == 1500
    assert "slab_close_radius_stepped" not in _warning_codes(out)
    assert _poly(slab["shell"]).area == pytest.approx(80_000_000, rel=1e-3)
    assert len(_parts(slab)) == 2


def test_slab_drops_small_debris_part(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _box_walls(msp, 0, 0, 10000, 8000)
    _box_walls(msp, 30000, 0, 32000, 1000)  # 2 м2 — мусор
    slab = _slab(synth.run(tmp_path, doc))
    assert len(_parts(slab)) == 1
    assert _f(slab["area_mm2"]) == pytest.approx(80_000_000, rel=1e-3)


def test_slab_drops_part_below_min_area_even_above_ratio(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _box_walls(msp, 0, 0, 10000, 8000)  # 80 м2
    _box_walls(msp, 30000, 0, 34000, 3000)  # 12 м2 = 15 % от большой, но меньше 20 м2
    slab = _slab(synth.run(tmp_path, doc))
    assert len(_parts(slab)) == 1
    assert _f(slab["area_mm2"]) == pytest.approx(80_000_000, rel=1e-3)


def test_closed_double_shaft_8_5_m2_is_slab_hole(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    _outer_walls(msp)
    # замкнутая шахта 2,9 x 2,93 м в свету (8,5 м2) без двери: раньше (предел 6 м2) не отверстие
    layer = synth.MASONRY
    synth.add_rect(msp, layer, 3000, 2000, 3000 + T, 5330)
    synth.add_rect(msp, layer, 3000 + T + 2900, 2000, 3000 + 2 * T + 2900, 5330)
    synth.add_rect(msp, layer, 3000, 2000, 6300 + T, 2000 + T)
    synth.add_rect(msp, layer, 3000, 5130, 6300 + T, 5330)
    out = synth.run(tmp_path, doc)
    (hole,) = _holes(out)
    assert _f(hole["area_mm2"]) == pytest.approx(2900 * 2930, rel=1e-3)
    assert hole["reason"] == "enclosed_no_door"
