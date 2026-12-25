"""Ложный бетон в принятых гранях: шахта, слитая со стеной, и ячейка с одной выноской."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import pymupdf
import pytest
from shapely import union_all
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.params import load_params
from cad_monolith.vertical import _show, run_hatch
from tests.test_line_openings import _mark, _outline, _sheet
from tests.test_plan_field import _concrete

SIZE = 600.0
K = 100 * 25.4 / 72
STEP = 4.5
MAIN, TREAD, THIN = 1.08, 0.84, 0.24
# Стены 8 pt вокруг шахты и длинные стены от неё: пустота меньше половины общей грани.
SHAFT = box(200, 200, 240, 270)
RING = union_all(
    [box(192, 192, 248, 278), box(248, 192, 560, 200), box(192, 278, 200, 580)]
).difference(SHAFT)
# Прочие стены листа: по ним выбираются штриховка, перо контура и шаг.
OTHERS = [box(40, 40 + 30 * i, 340, 48 + 30 * i) for i in range(4)]


def _lines(page: pymupdf.Page, shape: BaseGeometry, pen: float) -> None:
    for line in getattr(shape, "geoms", [shape]):
        for a, b in pairwise(line.coords):
            page.draw_line(a, b, width=pen)


def _hatch(page: pymupdf.Page, shape: BaseGeometry, *, skip: BaseGeometry | None = None) -> None:
    """Штрихи «/» с шагом STEP; под skip они закрыты."""
    x0, y0, x1, y1 = shape.bounds
    n = int((x1 - x0 + y1 - y0) / (STEP * 2**0.5)) + 1
    rows = MultiLineString(
        [
            LineString([(x0, c - x0), (x1, c - x1)])
            for c in (x0 + y0 + 2 + i * STEP * 2**0.5 for i in range(n))
        ]
    )
    found = rows.intersection(shape if skip is None else shape.difference(skip))
    for g in getattr(found, "geoms", [found]):
        if isinstance(g, LineString) and g.length > 0.5:
            _lines(page, g, THIN)


def _run(draw: Callable[[pymupdf.Page], None]) -> tuple[BaseGeometry, Ctx]:
    with pymupdf.open() as doc:
        page = doc.new_page(width=SIZE, height=SIZE)
        for shape in OTHERS:
            _lines(page, shape.exterior, MAIN)
            _hatch(page, shape)
        draw(page)
        ctx = Ctx(page, load_params(None), page_cache.drawings(page), (0, 0, SIZE, SIZE), K, None)
        found = union_all([c.poly for c in run_hatch(ctx)])
        return found.difference(union_all(OTHERS).buffer(0.5)), ctx


def _same(found: BaseGeometry, shape: BaseGeometry) -> bool:
    return bool(found.symmetric_difference(shape).area < 0.03 * shape.area)


def _doubtful(ctx: Ctx, reason: str, shape: BaseGeometry) -> bool:
    """В спорных ровно одно место, с этой причиной."""
    return [why for why, _ in ctx.doubtful] == [reason] and _same(ctx.doubtful[0][1], shape)


def _stairs(page: pymupdf.Page) -> None:
    for y in range(212, 262, 8):
        page.draw_line((220, y), (240, y), width=TREAD)


@pytest.mark.parametrize("wrong", [1, 4], ids=["one_side", "all_sides"])
def test_shaft_edged_by_another_pen_is_not_concrete(wrong: int) -> None:
    """К1 10 и К4 8, 10, 11: сторона шахты начерчена пером ступеней, кольцо стены не замкнуто."""

    def draw(page: pymupdf.Page) -> None:
        _lines(page, RING.exterior, MAIN)
        for i, side in enumerate(pairwise(SHAFT.exterior.coords)):
            page.draw_line(*side, width=TREAD if i < wrong else MAIN)
        _hatch(page, RING)
        _stairs(page)

    found, ctx = _run(draw)
    assert _same(found, RING)
    assert _same(union_all(ctx.voids), SHAFT)
    # Вынутый бетон не пропадает молча.
    assert _doubtful(ctx, "opening_unconfirmed", SHAFT)


def test_wall_line_inside_the_shaft_keeps_its_own_concrete() -> None:
    """Перегородка со штриховкой посреди слитой шахты остаётся бетоном."""
    wall = box(200, 236, 240, 244)

    def draw(page: pymupdf.Page) -> None:
        _lines(page, RING.exterior, MAIN)
        _lines(page, SHAFT.exterior, TREAD)
        _lines(page, wall.exterior, TREAD)
        _hatch(page, RING)
        _hatch(page, wall)

    found, _ = _run(draw)
    assert _same(found, RING.union(wall))


def test_wall_with_covered_hatch_stays() -> None:
    """К7 12: полупрозрачная накладка закрыла штрихи стены. Пустота не шире стены — это стена."""
    wall = box(192, 192, 200, 400)

    def draw(page: pymupdf.Page) -> None:
        _lines(page, wall.exterior, MAIN)
        _hatch(page, wall, skip=box(190, 360, 202, 402))

    found, ctx = _run(draw)
    assert _same(found, wall)
    assert not ctx.voids and not ctx.doubtful


def test_pieces_between_axis_and_dimension_lines_stay() -> None:
    """Тонкие линии режут стену на куски, в узкие куски штрих не попал."""
    wall = box(192, 192, 200, 400)

    def draw(page: pymupdf.Page) -> None:
        _lines(page, wall.exterior, MAIN)
        _hatch(page, wall, skip=box(190, 300, 202, 304))
        for y in (300, 304):
            page.draw_line((150, y), (250, y), width=TREAD)
        page.draw_line((196, 150), (196, 420), width=THIN)

    found, ctx = _run(draw)
    assert _same(found, wall)
    assert not ctx.voids


def test_blank_strip_between_shafts_goes_to_review() -> None:
    """К5 19: простенок лифтов без штриховки соединён тонкой линией со стенами."""
    ring = Polygon(RING.exterior).union(box(192, 278, 248, 358))
    strip = box(200, 270, 240, 278)
    shafts = [SHAFT, box(200, 278, 240, 350)]
    solid = ring.difference(union_all([strip, *shafts]))

    def draw(page: pymupdf.Page) -> None:
        _lines(page, ring.exterior, MAIN)
        for g in shafts:
            _lines(page, g.exterior, MAIN)
        for x in (200, 240):
            page.draw_line((x, 270), (x, 278), width=TREAD)
        _hatch(page, solid)

    found, ctx = _run(draw)
    assert _same(found, solid)
    assert _doubtful(ctx, "unhatched_gap", strip)


PYLON, LABEL = box(300, 240, 360, 280), box(310, 250, 350, 270)


@pytest.mark.parametrize("content", ["text", "blank", "mark"])
def test_framed_label_inside_a_pylon_is_concrete(content: str) -> None:
    """Подпись в рамке закрыла штриховку пилона. Без текста или со знаком отверстия — пустота."""

    def draw(page: pymupdf.Page) -> None:
        _lines(page, PYLON.exterior, MAIN)
        _hatch(page, PYLON, skip=LABEL)
        _lines(page, LABEL.exterior, THIN)
        if content != "blank":
            page.insert_text((314, 264), "600x400", fontsize=8)
        if content == "mark":
            for end in ((310, 250), (350, 270)):
                page.draw_line(end, (311, 269.4), width=THIN)

    found, ctx = _run(draw)
    kept = content == "text"
    assert _same(found, PYLON if kept else PYLON.difference(LABEL))
    assert len(ctx.voids) == (0 if kept else 1)
    assert _doubtful(ctx, "opening_mark" if content == "mark" else "opening_unconfirmed", LABEL)


def test_dropped_place_is_shown_once_and_only_without_concrete() -> None:
    with pymupdf.open() as doc:
        ctx = Ctx(doc.new_page(), load_params(None), [], (0, 0, SIZE, SIZE), K, None)
    ctx.doubtful.append(("unhatched_strip", box(0, 0, 10, 10)))
    places = [
        box(0, 0, 10, 10),  # уже среди спорных
        box(20, 0, 30, 10),  # принят по другой грани
        box(40, 0, 50, 10),
        box(40, 0, 50, 10.1),  # та же грань другого уровня
    ]
    _show(ctx, [("crossed_by_leader", g) for g in places], [box(15, 0, 35, 10)])
    assert [reason for reason, _ in ctx.doubtful] == ["unhatched_strip", "crossed_by_leader"]
    assert ctx.doubtful[1][1].equals(places[2])


# Угол ниши у стены: одной линии хватает на порог плотности штриховки.
NICHE = box(200, 243, 209, 265)


def test_cell_crossed_by_a_leader_is_not_concrete() -> None:
    """К3 13–25: выноска того же пера и угла прошла через угол ниши, отрезанный размером."""

    def draw(page: pymupdf.Page) -> None:
        wall = box(192, 192, 200, 400)
        _lines(page, wall.exterior, MAIN)
        _hatch(page, wall)
        _lines(page, NICHE.exterior, MAIN)
        page.draw_line((198, 262), (216, 244), width=THIN)

    found, ctx = _run(draw)
    assert _same(found, box(192, 192, 200, 400))
    assert "crossed_faces" in ctx.log
    assert _doubtful(ctx, "crossed_by_leader", NICHE)


@pytest.mark.parametrize("over", [0.0, 3.0])
def test_short_pier_with_one_stroke_stays(over: float) -> None:
    """Простенок в один штрих: штрих кончается на контуре или чуть заходит за него."""
    pier = box(300, 240, 308, 248)

    def draw(page: pymupdf.Page) -> None:
        _lines(page, pier.exterior, MAIN)
        page.draw_line((300 - over, 248 + over), (308, 240), width=THIN)

    found, ctx = _run(draw)
    assert _same(found, pier)
    assert "crossed_faces" not in ctx.log


def test_stroke_drawn_through_two_pieces_of_one_wall_stays() -> None:
    """Ось делит стену, штрих начерчен целиком: вылет из половины лежит в другой половине."""
    wall = box(300, 240, 316, 256)

    def draw(page: pymupdf.Page) -> None:
        _lines(page, wall.exterior, MAIN)
        page.draw_line((308, 200), (308, 300), width=THIN)
        page.draw_line((300, 254), (314, 240), width=THIN)
        page.draw_line((302, 256), (316, 242), width=THIN)

    found, ctx = _run(draw)
    assert _same(found, wall)
    assert "crossed_faces" not in ctx.log


def _core(x: float, y: float, side: float) -> tuple[Polygon, Callable[[pymupdf.Page], None]]:
    """Лестница в стенах со стеной-хвостом; `side` — перо её первой стороны."""
    shaft = box(x, y, x + 52, y + 64)
    walls = union_all([box(x - 8, y - 8, x + 60, y + 72), box(x - 8, y + 72, x, y + 272)])

    def draw(page: pymupdf.Page) -> None:
        _concrete(page, walls.difference(shaft))
        for i, (a, b) in enumerate(pairwise(shaft.exterior.coords)):
            page.draw_line(a, b, width=side if i == 0 else MAIN)

    return shaft, draw


@pytest.mark.parametrize(("side", "columns", "shown"), [(TREAD, 3, 1), (TREAD, 4, 0), (MAIN, 3, 0)])
def test_outline_proven_only_by_a_shaft_is_not_a_slab(
    side: float, columns: int, shown: int
) -> None:
    """К1 10: доля вертикалей считается без лестницы. Набралась лишь с ней — край на проверку."""
    shaft, core = _core(276, 278, side)

    def lower(page: pymupdf.Page) -> None:
        for i in range(columns):  # колонны нижнего уровня за краем плиты
            _concrete(page, box(588, 280 + 100 * i, 604, 296 + 100 * i))

    slab = box(80, 180, 580, 620)
    sheet = _sheet(core, lower, edge=_outline(slab))
    assert not sheet.of("slab") and sheet.log["line_warning"] == "unstable_perimeter"
    assert union_all(sheet.of("vertical")).intersection(shaft).area < 0.03 * shaft.area
    edges = sheet.of("review", "slab_unconfirmed")
    assert len(edges) == shown
    assert all(_same(Polygon(g.exterior), slab) for g in edges)


def test_shaft_of_a_detail_beside_the_plan_does_not_touch_the_slab() -> None:
    """Узел на поле листа: его пустота к плану не относится и плиту не отменяет."""
    _, detail = _core(700, 500, TREAD)
    sheet = _sheet(detail)
    assert sheet.log["hatch_voids"] == 1 and "line_warning" not in sheet.log
    assert len(sheet.of("slab")) == 1


@pytest.mark.parametrize(("sign", "holes"), [("none", 0), ("mark", 0), ("framed", 1)])
def test_shaft_inside_the_slab_is_shown_once(sign: str, holes: int) -> None:
    """Вырез — только по подтверждённому знаку, иначе одно спорное место, плита целая."""
    shaft, core = _core(276, 278, TREAD)
    loose = _mark(box(285, 290, 319, 330), sides=0)  # знак без рамки и стен вокруг
    marks = {"none": [], "mark": [loose], "framed": [_mark(shaft)]}
    sheet = _sheet(core, *marks[sign])
    (slab,) = sheet.of("slab")
    found = [*sheet.of("slab_hole"), *sheet.of("review")]
    assert len(found) == 1 and _same(found[0], shaft)
    assert len(sheet.of("slab_hole")) == holes
    assert (slab.intersection(shaft).area < 0.01 * shaft.area) == bool(holes)
