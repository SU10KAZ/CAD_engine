"""cad_walls.v1.17 (ревью обводки 2026-11-16): триангуляция, обрезки, колонны, двери, разрывы.

Доводка триангуляции до ограниченной Делоне, клинья и остатки стены у колонны, толщина по сторонам
описанного прямоугольника и габарит сечения монолита, номинал кладки вне легенды по измерению,
проём двери по контуру и откосу из её блока, разрывы между колоннами, предел пролёта окна, слои
каркасных перегородок `AUX_C112_*`, устойчивость блока уровней к сбою GEOS.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import shapely
from ezdxf.document import Drawing
from shapely import affinity
from shapely.errors import GEOSException
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls import cat, levels, openings
from cad_walls.constructions import _jagged_side, build_constructions
from cad_walls.errors import Issue
from cad_walls.fill import Fill
from cad_walls.framed import extract_frame_partitions
from cad_walls.params import load_params
from cad_walls.pipeline import Args, build
from tests import synth
from tests.test_legend import HEADING, Item, make_page
from tests.test_windows import _add_bay

Obj = dict[str, object]
P = load_params(None)
LEGEND_80_200: list[Item] = [
    (400, 300, HEADING, None),
    (430, 330, "Перегородки из гипсовых блоков 80 мм", None),
    (430, 360, "Стены из газобетонных блоков 200 мм", None),
]


def _f(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def _cons(doc: Obj) -> list[Obj]:
    return cast(list[Obj], doc["constructions"])


def _ops(doc: Obj, kind: str) -> list[Obj]:
    return [o for o in cast(list[Obj], doc["openings"]) if o["kind"] == kind]


def _codes(doc: Obj) -> list[str]:
    checks = cast(Obj, doc["checks"])
    return [str(w["code"]) for w in cast(list[Obj], checks["warnings"])]


def _ring_area(ring: object) -> float:
    return float(Polygon([(_f(pt[0]), _f(pt[1])) for pt in cast(list[list[float]], ring)]).area)


def _build(tmp_path: Path, doc: Drawing, legend: list[Item] | None = None) -> Obj:
    if legend is None:
        return synth.run(tmp_path, doc)
    return synth.run(tmp_path, doc, make_page(tmp_path / "legend.pdf", legend), 0)


# --- доводка триангуляции до ограниченной Делоне ------------------------------------------------


Tri = tuple[int, int, int]


def _fan(length: float, thick: float, step: float) -> tuple[list[cat.Pt], list[Tri]]:
    """Прямоугольник стены, разбитый «веером» из одной вершины, как после GEOS на большом куске."""
    n = round(length / step)
    bottom = [(i * step, 0.0) for i in range(n + 1)]
    top = [(i * step, thick) for i in range(n, -1, -1)]
    xy = [*bottom, *top]
    return xy, [(0, k, k + 1) for k in range(1, len(xy) - 1)]


def test_legalize_removes_fan_and_keeps_area() -> None:
    xy, tris = _fan(3000.0, 200.0, 25.0)
    before = max(math.dist(xy[a], xy[b]) for t in tris for a, b in ((t[0], t[1]), (t[1], t[2])))
    assert before > 2900  # веер: рёбра длиной во всю стену
    flips = cat._legalize(xy, tris)
    assert flips > 0
    area = 0.0
    longest = 0.0
    for a, b, c in tris:
        (ax, ay), (bx, by), (cx, cy) = xy[a], xy[b], xy[c]
        signed = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
        assert signed > 0  # ориентация сохранена, вырожденных нет
        area += signed
        longest = max(longest, math.dist(xy[a], xy[b]), math.dist(xy[b], xy[c]))
    assert area == pytest.approx(3000.0 * 200.0, rel=1e-9)
    assert longest < 2 * 200.0  # хорды поперёк стены, а не вдоль
    assert cat._legalize(xy, tris) == 0  # неподвижная точка: повторный проход ничего не меняет


def test_cocircular_grid_is_not_flipped() -> None:
    """Четыре точки на одной окружности (квадрат) не переворачиваются: зацикливания нет."""
    xy = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    tris = [(0, 1, 2), (0, 2, 3)]
    assert cat._legalize(xy, tris) == 0


def _fan_triangulation(poly: Polygon, step: float) -> BaseGeometry:
    """Худший случай GEOS: «веер» из одной вершины по сегментированному выпуклому контуру."""
    ring = np.asarray(shapely.segmentize(poly, step).exterior.coords)[:-1]
    xy = [(float(x), float(y)) for x, y in ring]
    return shapely.GeometryCollection(
        [Polygon([xy[0], xy[k], xy[k + 1]]) for k in range(1, len(xy) - 1)]
    )


@pytest.mark.parametrize("legalize", [True, False])
def test_fan_triangulation_is_legalized_in_decompose(
    monkeypatch: pytest.MonkeyPatch, legalize: bool
) -> None:
    """Веер на стене 200 x 6000: без доводки хорды идут вдоль стены (ширина «6000»), с ней — 200."""
    wall = box(0, 0, 6000, 200)
    monkeypatch.setattr(cat, "_triangulate", _fan_triangulation)
    if not legalize:
        monkeypatch.setattr(cat, "_legalize", lambda xy, tris: 0)
    pieces = cat.decompose(wall, (200.0,), 12.0, P)
    assert sum(pc.polygon.area for pc in pieces) == pytest.approx(wall.area, rel=1e-9)
    widths = [w for pc in pieces for w in pc.widths]
    if legalize:
        assert len(pieces) == 1
        assert float(np.median(widths)) == pytest.approx(200, abs=2)
    else:
        assert float(np.median(widths)) > 1000  # веер читается как «стена» поперёк


# --- клинья, полоски и остаток стены у колонны -------------------------------------------------


def test_wedge_at_column_corner_joins_neighbour(tmp_path: Path) -> None:
    """Колонна 600 x 900 на стене 200: треугольные обрезки у угла колонны уходят в колонну."""
    doc, msp = synth.new_doc()
    cross = synth.add_union(msp, synth.MONOLITH, (0, 0, 600, 900), (-4440, 550, 5040, 750))
    out = _build(tmp_path, doc)
    cons = _cons(out)
    assert sorted((str(c["kind"]), c["thickness_nominal_mm"]) for c in cons) == [
        ("monolith_column", 600),
        ("monolith_wall", 200),
        ("monolith_wall", 200),
    ]
    column = next(c for c in cons if c["kind"] == "monolith_column")
    assert _f(column["area_plan_mm2"]) == pytest.approx(600 * 900, rel=1e-6)
    assert sum(_f(c["area_plan_mm2"]) for c in cons) == pytest.approx(cross.area, rel=1e-6)


def test_wedge_shape_test() -> None:
    triangle = Polygon([(0, 0), (880, 0), (0, 42)])
    strip = box(0, 0, 880, 42)
    corner = box(0, 0, 500, 50).union(box(0, 0, 50, 500))  # Г-образный обрезок: не клин
    assert cat._is_wedge(triangle, P)
    assert not cat._is_wedge(strip, P)
    assert not cat._is_wedge(corner, P)


def test_masonry_residue_along_column_keeps_wall_nominal(tmp_path: Path) -> None:
    """Колонна закрыла 30 мм толщины перегородки 80: полоса 50 мм остаётся частью стены 80."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 80, 4000)
    synth.add_rect(msp, synth.MONOLITH, -370, 1800, 30, 2200)  # колонна 400 x 400 заходит на 30 мм
    out = _build(tmp_path, doc, LEGEND_80_200)
    masonry = [c for c in _cons(out) if c["kind"] == "masonry"]
    (wall,) = masonry
    assert (wall["thickness_nominal_mm"], wall["thickness_status"]) == (80, "matched")
    assert _f(wall["area_plan_mm2"]) == pytest.approx(80 * 4000 - 30 * 400, rel=1e-6)
    checks = cast(Obj, out["checks"])
    assert _f(checks["residue_ratio"]) <= 1e-3


def test_thin_strip_far_from_monolith_stays_on_check(tmp_path: Path) -> None:
    """Такое же сужение без колонны рядом — не остаток у монолита: участок остаётся на проверке."""
    doc, msp = synth.new_doc()
    wall = Polygon(
        [(0, 0), (80, 0), (80, 4000), (0, 4000), (0, 2200), (30, 2200), (30, 1800), (0, 1800)]
    )
    synth.add_poly(msp, synth.MASONRY, wall)
    out = _build(tmp_path, doc, LEGEND_80_200)
    statuses = sorted(str(c["thickness_status"]) for c in _cons(out))
    assert "check" in statuses
    assert sum(_f(c["area_plan_mm2"]) for c in _cons(out)) == pytest.approx(wall.area, rel=1e-6)


def test_sliver_fin_joins_wall(tmp_path: Path) -> None:
    """Полоска 25 x 800 мм на грани стены — не стена 25 мм: уходит в стену 200."""
    doc, msp = synth.new_doc()
    wall = synth.add_union(msp, synth.MASONRY, (0, 0, 3000, 200), (1500, 200, 1525, 1000))
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert c["thickness_nominal_mm"] == 200
    assert _f(c["area_plan_mm2"]) == pytest.approx(wall.area, rel=1e-6)


# --- толщина по сторонам прямоугольника, колонны вне сетки, габарит сечения --------------------


def test_notched_column_takes_side_of_bounding_rectangle(tmp_path: Path) -> None:
    """Колонна 400 x 600 с надрезом: по площади и периметру 380, по стороне — номинал 400."""
    doc, msp = synth.new_doc()
    column = Polygon(
        [(0, 0), (400, 0), (400, 600), (0, 600), (0, 330), (25, 330), (25, 270), (0, 270)]
    )
    synth.add_poly(msp, synth.MONOLITH, column)
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert (c["kind"], c["thickness_nominal_mm"]) == ("monolith_column", 400)
    assert c["section_mm"] == [400.0, 600.0]


def test_column_500x412_takes_long_side(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 500, 412)
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert (c["kind"], c["thickness_nominal_mm"], c["thickness_status"]) == (
        "monolith_column",
        500,
        "matched",
    )
    # длина по оси x номинал = площадь: объём потребителя точный
    assert _f(c["length_axis_mm"]) * 500 == pytest.approx(500 * 412, rel=1e-6)
    assert c["section_mm"] == [412.0, 500.0]


def test_wall_stub_shorter_than_thickness_takes_legend_nominal(tmp_path: Path) -> None:
    """Обрубок стены 200 длиной 156 мм под колонной: торец у колонны, грани свободны — 200."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 200, 156)
    synth.add_rect(msp, synth.MONOLITH, -100, 156, 300, 556)  # колонна 400 над обрубком
    synth.add_rect(msp, synth.MASONRY, 0, 556, 200, 4000)  # стена 200 продолжается за колонной
    out = _build(tmp_path, doc, LEGEND_80_200)
    stub = min(_cons(out), key=lambda c: _f(c["area_plan_mm2"]))
    assert (stub["thickness_nominal_mm"], stub["thickness_status"]) == (200, "matched")
    assert _f(stub["length_axis_mm"]) == pytest.approx(156, abs=1)


def test_free_short_piece_is_not_a_stub(tmp_path: Path) -> None:
    """Отдельный кусок 170 x 250 без легенды — не обрубок стены 250: толщина 170 на проверке."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 250, 170)
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert (c["thickness_nominal_mm"], c["thickness_status"]) == (None, "check")
    assert _f(c["thickness_measured_mm"]) == pytest.approx(170, abs=1)


def test_partition_off_legend_is_not_a_stub_of_legend_wall(tmp_path: Path) -> None:
    """Перегородка 100 x 200 при легенде 80/200: 100 — номинал общего списка, «стеной 200» не
    становится, даже прижатая торцом к стене (как в v1.16: 100, check)."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 100, 200)
    synth.add_rect(msp, synth.MASONRY, -1000, 200, 1100, 400)  # стена 200 у торца перегородки
    out = _build(tmp_path, doc, LEGEND_80_200)
    piece = min(_cons(out), key=lambda c: _f(c["area_plan_mm2"]))
    assert (piece["thickness_nominal_mm"], piece["thickness_status"]) == (None, "check")
    assert _f(piece["thickness_measured_mm"]) == pytest.approx(100, abs=1)


def test_monolith_235x600_stays_pylon_on_check(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 235, 600)
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert (c["kind"], c["thickness_nominal_mm"], c["thickness_status"]) == (
        "monolith_pylon",
        None,
        "check",
    )


def test_long_thin_rectangle_is_not_a_stub(tmp_path: Path) -> None:
    """Полоса 40 x 200 (длиннее четырёх толщин) обрубком стены 200 не считается."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 200, 40)
    out = _build(tmp_path, doc, LEGEND_80_200)
    (c,) = _cons(out)
    assert (c["thickness_nominal_mm"], c["thickness_status"]) == (None, "check")
    assert P.num("stub_max_aspect") == 4


def test_columns_700x900_and_800_get_nominal(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 700, 900)
    synth.add_rect(msp, synth.MONOLITH, 5000, 0, 5800, 800)
    out = _build(tmp_path, doc)
    by_nominal = {c["thickness_nominal_mm"]: c for c in _cons(out)}
    assert set(by_nominal) == {700, 800}
    assert by_nominal[700]["section_mm"] == [700.0, 900.0]
    assert {c["kind"] for c in _cons(out)} == {"monolith_column"}


def test_off_grid_column_carries_measured_section(tmp_path: Path) -> None:
    """Колонна 650 x 650 вне сетки: статус прежний (check), но стороны сечения измерены."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 650, 650)
    synth.add_rect(msp, synth.MONOLITH, 3000, 0, 14250, 16800)  # область 189 м² — не колонна
    synth.add_rect(msp, synth.MONOLITH, 20000, 0, 26000, 200)  # стена
    out = _build(tmp_path, doc)
    by_area = sorted(_cons(out), key=lambda c: _f(c["area_plan_mm2"]))
    column, wall, block = by_area
    assert (column["thickness_nominal_mm"], column["thickness_status"]) == (None, "check")
    assert column["section_mm"] == [650.0, 650.0]
    assert _f(column["thickness_measured_mm"]) == pytest.approx(650, abs=1)
    assert "section_mm" not in block  # больше предела колонны
    assert wall["thickness_nominal_mm"] == 200 and wall["section_mm"] == [200.0, 6000.0]


def test_small_t_column_is_one_construction(tmp_path: Path) -> None:
    """Т-образная колонна 600 x 375 — одна конструкция с габаритом, без обрезков разбиения."""
    doc, msp = synth.new_doc()
    column = synth.add_union(msp, synth.MONOLITH, (160, 0, 600, 375), (0, 100, 160, 300))
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert c["kind"] == "monolith_column"
    assert c["section_mm"] == [375.0, 600.0]
    assert _f(c["area_plan_mm2"]) == pytest.approx(column.area, rel=1e-6)


def _stepped(poly: Polygon, cell: float) -> Polygon:
    """Повёрнутый контур, сведённый к ступенькам сетки `cell` (заливка подземного этажа)."""
    x0, y0, x1, y1 = poly.bounds
    cells = [
        box(x, y, x + cell, y + cell)
        for x in np.arange(x0, x1 + cell, cell)
        for y in np.arange(y0, y1 + cell, cell)
        if poly.contains(box(x, y, x + cell, y + cell).centroid)
    ]
    out = shapely.union_all(cells)
    assert isinstance(out, Polygon)
    return out


def test_stepped_rotated_pylon_takes_mean_width(tmp_path: Path) -> None:
    """Пилон 400 x 1000 под 30°, ступеньки 10 мм: заполнение 0,955, сторона 413, по периметру 239.

    Толщина — средняя ширина (площадь / длинная сторона) 395 → номинал 400; площадь та же.
    """
    pylon = _stepped(affinity.rotate(box(0, 0, 1000, 400), 30, origin=(0, 0)), 10.0)
    short, _, rect_area = cat.min_rect_sides(pylon)
    assert P.num("jagged_fill_min") <= pylon.area / rect_area < P.num("rect_fill_ratio")
    assert short > 410  # сторона описанного прямоугольника номинала 400 не даёт
    doc, msp = synth.new_doc()
    synth.add_poly(msp, synth.MONOLITH, pylon)
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert (c["thickness_nominal_mm"], c["thickness_status"]) == (400, "matched")
    assert _f(c["thickness_measured_mm"]) == pytest.approx(395, abs=3)
    assert _f(c["area_plan_mm2"]) == pytest.approx(pylon.area, rel=1e-6)


def test_jagged_rule_keeps_thickness_without_nominal() -> None:
    """Средняя ширина вне номиналов — толщина прежняя; номинал по периметру не перебивается."""
    teeth = _stepped(affinity.rotate(box(0, 0, 1000, 400), 30, origin=(0, 0)), 10.0)
    short, long_side, rect_area = cat.min_rect_sides(teeth)
    sides, fill = (short, long_side), teeth.area / rect_area
    mean = teeth.area / long_side
    assert _jagged_side(teeth, 239.0, sides, fill, (300.0, 450.0), 10.0, P) == 239.0
    assert _jagged_side(teeth, 300.0, sides, fill, (300.0, 400.0), 10.0, P) == 300.0
    assert _jagged_side(teeth, 239.0, sides, 0.90, (400.0,), 10.0, P) == 239.0  # мало заполнение
    assert _jagged_side(teeth, 239.0, sides, fill, (400.0,), 10.0, P) == pytest.approx(mean)


def test_chamfered_block_is_not_jagged(tmp_path: Path) -> None:
    """Блок 950 x 4800 со срезанными углами (заполнение 0,95): средняя ширина 905 — не «900»."""
    block = Polygon(
        [(0, 0), (4400, 0), (4400, 5), (4800, 5), (4800, 490), (4325, 950), (450, 950), (0, 483)]
    )
    doc, msp = synth.new_doc()
    synth.add_poly(msp, synth.MONOLITH, block)
    out = _build(tmp_path, doc)
    (c,) = _cons(out)
    assert (c["thickness_nominal_mm"], c["thickness_status"]) == (None, "check")


# --- номинал кладки вне легенды -----------------------------------------------------------------


def test_off_legend_wall_by_measurement_and_scraps_on_check(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 250)  # наружная стена 250: в легенде нет
    synth.add_rect(msp, synth.MASONRY, 0, 1000, 3000, 1065)  # 65 мм: «75» не возвращается
    synth.add_rect(msp, synth.MASONRY, 0, 2000, 600, 2300)  # блок 300 x 600 у окна
    out = _build(tmp_path, doc, LEGEND_80_200)
    by_t = {round(_f(c["thickness_measured_mm"])): c for c in _cons(out)}
    assert (by_t[250]["thickness_nominal_mm"], by_t[250]["thickness_status"]) == (250, "matched")
    hint = cast(Obj, by_t[250]["material_hint"])
    assert hint["status"] == "not_in_legend"
    assert (by_t[65]["thickness_nominal_mm"], by_t[65]["thickness_status"]) == (None, "check")
    assert (by_t[300]["thickness_nominal_mm"], by_t[300]["thickness_status"]) == (None, "check")
    assert _codes(out).count("thickness_not_in_legend") == 1


# --- двери: контур проёма и откос из блока двери ------------------------------------------------


def _corner_door_doc(with_void: bool, void_y: tuple[float, float] = (0, 80)) -> Drawing:
    """Дверь в углу: проём 830 мм поперёк осей двух параллельных стен, от стен — зубцы 80 x 80."""
    doc, msp = synth.new_doc()
    synth.add_union(msp, synth.MASONRY, (0, 0, 80, 3000), (80, 0, 160, 80))
    synth.add_union(msp, synth.MASONRY, (1070, -3000, 1150, 80), (990, 0, 1070, 80))
    y0, y1 = void_y
    void = [(160, y0), (990, y0), (990, y1), (160, y1)] if with_void else None
    synth.add_engine_door(doc, msp, "AR_DOOR_BLOCK_001", (160, 0, 990, 830), void=void)
    return doc


def test_corner_door_found_by_void_outline(tmp_path: Path) -> None:
    out = _build(tmp_path, _corner_door_doc(with_void=True))
    (op,) = _ops(out, "door")
    assert (op["status"], op["width_source"]) == ("ok", "gap")
    assert _f(op["width_mm"]) == pytest.approx(830, abs=1)
    assert op["direction"] == [1.0, 0.0]
    assert _ring_area(op["lintel"]) == pytest.approx(830 * 80, rel=1e-6)
    assert op["leaf"] is not None
    assert len(cast(list[str], op["adjacent_ids"])) == 2
    assert "door_without_gap" not in _codes(out)


def test_void_lintel_takes_wall_thickness_not_frame_depth(tmp_path: Path) -> None:
    """Контур проёма по коробке 830 x 40 в стене 80: перемычка — 830 x 80 на стене."""
    out = _build(tmp_path, _corner_door_doc(with_void=True, void_y=(20, 60)))
    (op,) = _ops(out, "door")
    assert (op["status"], op["width_source"]) == ("ok", "gap")
    lintel = Polygon([(_f(x), _f(y)) for x, y in cast(list[list[float]], op["lintel"])])
    assert lintel.area == pytest.approx(830 * 80, rel=1e-6)
    assert lintel.intersection(box(160, 0, 990, 80)).area == pytest.approx(lintel.area, rel=1e-6)


def test_corner_door_without_void_outline_has_no_gap(tmp_path: Path) -> None:
    out = _build(tmp_path, _corner_door_doc(with_void=False))
    (op,) = _ops(out, "door")
    assert op["status"] == "no_data"


def _pier_gap_door_doc(gap: float) -> Drawing:
    """Дверь 830 мм: простенки у косяков не обведены, торцы стен в `gap` от контура."""
    doc, msp = synth.new_doc()
    synth.add_union(msp, synth.MASONRY, (0, 0, 80, 3000), (80, 0, 500 - gap, 80))
    right = 1330 + gap
    synth.add_union(
        msp, synth.MASONRY, (right + 220, -3000, right + 300, 80), (right, 0, right + 220, 80)
    )
    void = [(500, 0), (1330, 0), (1330, 80), (500, 80)]
    synth.add_engine_door(doc, msp, "AR_DOOR_BLOCK_001", (500, 0, 1330, 830), void=void)
    return doc


def test_void_outline_found_with_wide_contact_before_giving_up(tmp_path: Path) -> None:
    """Торцы стен в 200 мм от контура проёма: широкое прижатие - последняя попытка."""
    out = _build(tmp_path, _pier_gap_door_doc(200))
    (op,) = _ops(out, "door")
    assert (op["status"], op["width_source"]) == ("ok", "gap")
    assert _f(op["width_mm"]) == pytest.approx(830, abs=1)
    assert "door_without_gap" not in _codes(out)


def test_wide_contact_is_the_last_attempt_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Без широкого прижатия та же дверь остаётся без разрыва."""
    monkeypatch.setattr(openings, "VOID_RELAXED_CONTACT_MM", 0.0)
    out = _build(tmp_path, _pier_gap_door_doc(200))
    (op,) = _ops(out, "door")
    assert op["status"] == "no_data"
    assert _codes(out).count("door_without_gap") == 1


def test_void_outline_further_than_wide_contact_gives_no_gap(tmp_path: Path) -> None:
    out = _build(tmp_path, _pier_gap_door_doc(350))
    (op,) = _ops(out, "door")
    assert op["status"] == "no_data"


def test_void_outline_not_touching_walls_is_ignored(tmp_path: Path) -> None:
    """Контур проёма в остеклении (стен у торцов нет) проёма не даёт."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 80, 3000)
    synth.add_engine_door(
        doc,
        msp,
        "AR_DOOR_BLOCK_001",
        (1000, 0, 1830, 830),
        void=[(1000, 0), (1830, 0), (1830, 80), (1000, 80)],
    )
    out = _build(tmp_path, doc)
    (op,) = _ops(out, "door")
    assert op["status"] == "no_data"


def test_void_outline_overrides_wrong_gap_and_frees_it(tmp_path: Path) -> None:
    """Дверь с контуром проёма не берёт чужой разрыв рядом; разрыв достаётся своей двери."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 80)
    synth.add_rect(msp, synth.MASONRY, 2800, 0, 5000, 80)  # разрыв 800: дверь B
    synth.add_union(msp, synth.MASONRY, (1900, 900, 1980, 3000), (1980, 900, 2060, 980))
    synth.add_union(msp, synth.MASONRY, (2890, 900, 2970, 3000), (2810, 900, 2890, 980))
    # дверь A в верхнем проёме (поперёк осей): её блок ближе к нижнему разрыву
    synth.add_engine_door(
        doc,
        msp,
        "AR_DOOR_BLOCK_00A",
        (2060, 150, 2810, 980),
        void=[(2060, 900), (2810, 900), (2810, 980), (2060, 980)],
    )
    synth.add_engine_door(
        doc,
        msp,
        "AR_DOOR_BLOCK_00B",
        (2000, -800, 2800, 80),
        void=[(2000, 0), (2800, 0), (2800, 80), (2000, 80)],
    )
    out = _build(tmp_path, doc)
    doors = {str(o["block_name"]): o for o in _ops(out, "door")}
    assert {o["status"] for o in doors.values()} == {"ok"}
    assert _f(doors["AR_DOOR_BLOCK_00A"]["width_mm"]) == pytest.approx(750, abs=1)
    assert _f(doors["AR_DOOR_BLOCK_00B"]["width_mm"]) == pytest.approx(800, abs=1)
    assert _ops(out, "gap") == []


def _stair_door_doc(with_jamb: bool) -> Drawing:
    """Дверь лестницы: проём 1450 между торцом стены и гранью перпендикулярной, блок 1022 x 1140."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 2000, 200)
    synth.add_rect(msp, synth.MONOLITH, 3450, -2000, 3650, 2000)
    jambs = [[(3450.0, 200.0), (3450.0, 0.0)]] if with_jamb else []
    synth.add_engine_door(doc, msp, "AR_DOOR_BLOCK_009", (2428, 0, 3450, 1140), jambs=jambs)
    return doc


def test_stair_door_gap_confirmed_by_jamb_face(tmp_path: Path) -> None:
    out = _build(tmp_path, _stair_door_doc(with_jamb=True))
    (op,) = _ops(out, "door")
    assert (op["status"], op["width_source"]) == ("ok", "gap")
    assert _f(op["width_mm"]) == pytest.approx(1450, abs=2)
    assert P.num("door_jamb_gap_ratio") == 2


def test_stair_door_without_jamb_face_stays_without_gap(tmp_path: Path) -> None:
    """Без грани откоса край проёма в 428 мм от блока (допуск 300): разрыв не подтверждён."""
    out = _build(tmp_path, _stair_door_doc(with_jamb=False))
    (op,) = _ops(out, "door")
    assert op["status"] == "no_data"


def _insulated_wall_door_doc(gap_top: float) -> Drawing:
    """Дверь в утеплённой стене: коробка 1022 у грани утеплителя, кладка 200 в 317 мм за ней.

    Утеплитель конструкцией не считается (в DXF его нет): торцы контура проёма ни к чему не
    прижаты, центр блока в 560 мм от кладки, разрыв кладки 1100 (3650 … `gap_top`).
    """
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 8320, 0, 8520, 3650)
    synth.add_rect(msp, synth.MASONRY, 8320, gap_top, 8520, 9000)
    void = [(8095, 3689), (8111, 3689), (8111, 4711), (8095, 4711)]
    synth.add_engine_door(doc, msp, "AR_DOOR_BLOCK_028", (6972, 3665, 8111, 4742), void=void)
    return doc


def test_door_behind_insulation_takes_gap_on_void_ends(tmp_path: Path) -> None:
    out = _build(tmp_path, _insulated_wall_door_doc(4750))
    (op,) = _ops(out, "door")
    assert (op["status"], op["width_source"]) == ("ok", "gap")
    assert _f(op["width_mm"]) == pytest.approx(1100, abs=1)
    assert _ops(out, "gap") == []  # разрыв занят дверью
    assert P.num("door_void_reach_mm") == 600


def test_door_behind_insulation_rejects_gap_off_void_ends(tmp_path: Path) -> None:
    """Разрыв кладки 1600 не совпадает с коробкой 1022: дверь без разрыва, разрыв — отдельно."""
    out = _build(tmp_path, _insulated_wall_door_doc(5250))
    (op,) = _ops(out, "door")
    assert op["status"] == "no_data"
    assert len(_ops(out, "gap")) == 1


def test_door_does_not_take_slit_in_wall_joint(tmp_path: Path) -> None:
    """Щель 80 мм в узле стен под блоком двери — не проём двери (до v1.17 — дверь шириной 80)."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 200)
    synth.add_rect(msp, synth.MASONRY, 3080, 0, 6000, 200)  # щель 3000..3080
    synth.add_door(doc, msp, "AR_DOOR_BLOCK_T", 2600, -700, 3500, 200)
    out = _build(tmp_path, doc)
    (op,) = _ops(out, "door")
    assert (op["status"], op["width_source"]) == ("no_data", "block_bbox")
    assert P.num("min_gap_mm") == 300


# --- разрывы без двери --------------------------------------------------------------------------


def test_no_gap_between_free_standing_columns(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 600, 400)  # ось колонны вдоль ряда: торцы соосны
    synth.add_rect(msp, synth.MONOLITH, 3300, 0, 3900, 400)
    out = _build(tmp_path, doc)
    assert {c["kind"] for c in _cons(out)} == {"monolith_column"}
    assert _ops(out, "gap") == []


def test_gap_between_column_and_wall_end_is_kept(tmp_path: Path) -> None:
    """Портал «колонна — торец стены» остаётся проёмом."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 600, 400)
    synth.add_rect(msp, synth.MONOLITH, 2200, 0, 6000, 400)
    out = _build(tmp_path, doc)
    (gap,) = _ops(out, "gap")
    assert _f(gap["width_mm"]) == pytest.approx(1600, abs=2)


def test_gap_between_columns_with_window_bay_stays_window(tmp_path: Path) -> None:
    """Пролёт окна движка между колоннами: окно по разрыву остаётся, как в v1.16."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 600, 400)
    synth.add_rect(msp, synth.MONOLITH, 2600, 0, 3200, 400)
    _add_bay(doc, msp, "GLAZING_BAY_001", 600, 0, 2600, 400)
    out = _build(tmp_path, doc)
    (window,) = _ops(out, "window")
    assert (window["status"], window["width_source"]) == ("ok", "gap")
    assert _ops(out, "gap") == []


def test_wall_along_face_blocks_gap_between_pylons(tmp_path: Path) -> None:
    """Между пилонами по грани стоит перегородка 120: на оси пусто, но проёма нет."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 1400, 400)
    synth.add_rect(msp, synth.MONOLITH, 2950, 0, 4350, 400)
    synth.add_rect(msp, synth.MASONRY, 1400, 280, 2950, 400)
    out = _build(tmp_path, doc)
    assert _ops(out, "gap") == []


def test_gap_between_pylons_without_wall_is_kept(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 1400, 400)
    synth.add_rect(msp, synth.MONOLITH, 2950, 0, 4350, 400)
    out = _build(tmp_path, doc)
    (gap,) = _ops(out, "gap")
    assert _f(gap["width_mm"]) == pytest.approx(1550, abs=2)


def test_zero_width_needle_does_not_stretch_column() -> None:
    """Выступ 296 x 200 с иглой нулевой ширины 8,4 м (остаток вычитания зоны в движке): колонна 200
    по очищенному контуру, а не «монолит со стороной 8400» с `column_too_large`."""
    nub = Polygon([(0, 0), (296, 0), (296, 200), (0.004, 200), (0.004, 8400), (0, 8400)])
    issues: list[Issue] = []
    fill = Fill({"masonry": [], "monolith": [nub]})
    (c,) = build_constructions(fill, {"masonry": {}, "monolith": {}}, P, issues)
    assert (c.kind, c.thickness_nominal) == ("monolith_column", 200.0)
    assert c.polygon.bounds == pytest.approx((0, 0, 296, 200))
    assert c.polygon.area == pytest.approx(nub.area, rel=1e-3)
    assert [i.code for i in issues] == []


def test_monolith_sliver_touching_wall_joins_it() -> None:
    """Щепка 3 x 137 мм у стены 250 (зазор 0,02 мм; монолит по штриховке бетона) — край стены, а не
    колонна с сечением [3, 137]: присоединяется к стене, площадь не теряется."""
    wall, sliver = box(0, 0, 3000, 250), box(1000, 250.02, 1003, 387)
    far = box(5000, 0, 5003, 137)  # отдельная щепка без соседа остаётся как была
    fill = Fill({"masonry": [], "monolith": [wall, sliver, far]})
    cons = build_constructions(fill, {"masonry": {}, "monolith": {}}, P, [])
    joined = [c for c in cons if c.polygon.intersects(wall)]
    assert len(joined) == 1 and joined[0].thickness_nominal == 250
    assert joined[0].polygon.area >= wall.area + sliver.area - 1e-6
    assert len(cons) == 2


# --- предел пролёта окна ------------------------------------------------------------------------


def test_oversize_window_bay_is_skipped_with_warning(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 200)
    _add_bay(doc, msp, "GLAZING_BAY_007", 2000, -8000, 11600, 8000, length=9600)
    out = _build(tmp_path, doc)
    assert _ops(out, "window") == []
    assert _codes(out).count("window_bay_oversize") == 1


def test_deep_bay_up_to_2000_follows_engine_limit(tmp_path: Path) -> None:
    """Предел глубины согласован с движком (2000): пролёт 1500 x 1178 поверх стены 200 — окно с
    перемычкой по стене, а не `window_bay_oversize` (при прежнем пределе 1000 — пропуск)."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 200)
    _add_bay(doc, msp, "GLAZING_BAY_002", 2000, -489, 3500, 689, length=1500)
    out = _build(tmp_path, doc)
    assert "window_bay_oversize" not in _codes(out)
    (win,) = _ops(out, "window")
    lintel = Polygon([(_f(x), _f(y)) for x, y in cast(list[list[float]], win["lintel"])])
    assert lintel.area == pytest.approx(1500 * 200, rel=1e-6)


def test_deep_bay_beside_solid_wall_is_not_a_window(tmp_path: Path) -> None:
    """Пролёт 9400 x 1178 у обрыва плана (стр. 56 АР1.1): разрыва нет, стена 250 только касается
    пролёта — окна с перемычкой 9400 на сплошной стене нет, предупреждение."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 20000, 250)
    synth.add_rect(msp, synth.MASONRY, 1800, 250, 2000, 1428)
    synth.add_rect(msp, synth.MASONRY, 11400, 250, 11700, 1428)
    _add_bay(doc, msp, "GLAZING_BAY_035", 2000, 250, 11400, 1428, length=9400)
    out = _build(tmp_path, doc)
    assert _ops(out, "window") == []
    assert "window_bay_without_host" in _codes(out)
    assert "window_bay_oversize" not in _codes(out)


def test_trimmed_window_lintel_lies_on_host_wall(tmp_path: Path) -> None:
    """Пролёт 1500 x 700 над стеной 200 без разрыва: перемычка 1500 x 200 — на стене, а не в
    середине пролёта (y 250…450, мимо стены)."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 200)
    _add_bay(doc, msp, "GLAZING_BAY_001", 2000, 0, 3500, 700, length=1500)
    out = _build(tmp_path, doc)
    (win,) = _ops(out, "window")
    lintel = Polygon([(_f(x), _f(y)) for x, y in cast(list[list[float]], win["lintel"])])
    assert lintel.area == pytest.approx(1500 * 200, rel=1e-6)
    assert lintel.intersection(box(0, 0, 6000, 200)).area == pytest.approx(lintel.area, rel=1e-6)


# --- каркасные перегородки: слои AUX_C112_* -----------------------------------------------------


@pytest.mark.parametrize("prefix", ["07_C112", "AUX_C112"])
def test_frame_partition_layers_of_both_engine_generations(tmp_path: Path, prefix: str) -> None:
    doc, msp = synth.new_doc()
    sheathing, frame = f"{prefix}_ОБШИВКИ_ГКЛВ", f"{prefix}_КАРКАСНАЯ_ЗОНА_50"
    for layer in (sheathing, frame):
        doc.layers.add(layer)
    synth.add_rect(msp, sheathing, 0, 0, 3000, 25)
    synth.add_rect(msp, frame, 0, 25, 3000, 75)
    synth.add_rect(msp, sheathing, 0, 75, 3000, 100)
    (partition,) = extract_frame_partitions(doc, P)
    assert (partition.kind, partition.thickness_nominal) == ("frame_partition", 100)
    out = _build(tmp_path, doc)
    (item,) = cast(list[Obj], out["frame_partitions"])
    assert item["thickness_nominal_mm"] == 100
    assert item["source_layers"] == sorted([sheathing, frame])


# --- уровни плиты: сбой GEOS не роняет лист -----------------------------------------------------


def test_overlay_retries_on_grid_after_geos_failure() -> None:
    calls: list[object] = []

    def flaky(a: BaseGeometry, b: BaseGeometry, grid_size: float | None = None) -> BaseGeometry:
        calls.append(grid_size)
        if grid_size is None:
            raise GEOSException("TopologyException: unable to assign free hole to a shell")
        return shapely.difference(a, b, grid_size=grid_size)

    got = levels._overlay(flaky, box(0, 0, 1000.4, 1000.4), box(500, 0, 2000, 2000))
    assert calls == [None, levels.OVERLAY_GRID_MM]
    assert got.area == pytest.approx(500 * 1000, rel=1e-3)


def test_on_grid_drops_non_polygonal_parts() -> None:
    """`make_valid` у «бабочки» отдаёт и линии: в наложение на сетке идут только площади."""
    bowtie = Polygon([(0, 0), (1000, 1000), (1000, 0), (0, 1000)])
    mixed = shapely.GeometryCollection([bowtie, shapely.LineString([(0, 0), (5000, 0)])])
    fixed = levels._on_grid(mixed)
    assert fixed.geom_type in ("Polygon", "MultiPolygon")
    assert fixed.area == pytest.approx(500_000, rel=1e-3)


def test_levels_failure_does_not_fail_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise GEOSException("TopologyException: side location conflict")

    monkeypatch.setattr(levels, "build_levels", broken)
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 200)
    path = tmp_path / "plan.dxf"
    doc.saveas(str(path))
    pdf = synth.make_pdf(tmp_path / "plan.pdf", ["План 5 этажа на отм. +12,300"])
    out = build(
        Args(
            dxf=path,
            params=None,
            out=tmp_path / "walls.json",
            pdf=pdf,
            page=0,
            frame=(0.0, 500.0, 100.0),
        )
    ).document
    assert len(_cons(out)) == 1
    block = cast(Obj, out["levels"])
    assert (block["status"], block["base_mm"], block["base_source"]) == (
        "title_only",
        12300,
        "title",
    )
    assert block["zones"] == []
    assert _codes(out).count("levels_failed") == 1
