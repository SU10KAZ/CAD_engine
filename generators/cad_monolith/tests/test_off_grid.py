"""Вертикали за рамками осей: что принимается и что остаётся спорным. Данные синтетические."""

import numpy as np
import pymupdf
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from cad_monolith import off_grid
from cad_monolith.off_grid import OffGrid
from cad_monolith.params import load_params
from cad_monolith.pipeline import _layer_items
from cad_monolith.plan_masks import Layers, MaskProfile, extract, separate
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo

SCALE = ScaleInfo(STATUS_CONFIRMED, 100, "axis_grid", "dimension_checks_passed", None)
WIN = (0., 0., 500., 500.)
GRID = box(40, 40, 200, 460)
K = 100
# Сетка маленьких видов 500x500: вертикальные и горизонтальные оси.
SMALL = ([100., 200.], [107.5, 207.5])


def _column(page: pymupdf.Page, x: float, y: float, w: float, h: float, *,
            fill: float | None = .88, hatch: bool = True) -> Polygon:
    """Сечение: серая заливка, диагональный штрих и толстый контур."""
    rect = pymupdf.Rect(x, y, x + w, y + h)
    if fill is not None:
        page.draw_rect(rect, color=None, fill=(fill, fill, fill))
    if hatch:
        offset = 4.
        while offset < w + h:
            page.draw_line((x + max(0., offset - h), y + min(h, offset)),
                           (x + min(w, offset), y + max(0., offset - w)), width=.6)
            offset += 5.
    page.draw_rect(rect, color=(0, 0, 0), width=1.)
    return box(x, y, x + w, y + h)


def _chain(
    page: pymupdf.Page, start: tuple[float, float], end: tuple[float, float], *,
    dash: float = 18., gap: float = 5., dot: float = 1.5,
) -> None:
    """Штрихпунктир отдельными отрезками, как оси в чертежах."""
    (x, y), (u, v) = start, end
    length = abs(u - x) + abs(v - y)
    dx, dy = (u - x) / length, (v - y) / length
    at, index = 0., 0
    while at < length:
        stroke = min(dash if index % 2 == 0 else dot, length - at)
        page.draw_line((x + dx * at, y + dy * at),
                       (x + dx * (at + stroke), y + dy * (at + stroke)), width=.3)
        at, index = at + stroke + gap, index + 1


def _split(page: pymupdf.Page, shapes: list[Polygon], *, grid: object = GRID,
           allowed: object = None, slabs: tuple[Polygon, ...] = (),
           lines: tuple[tuple[list[float], list[float]], ...] = (SMALL,)) -> Layers:
    layers = Layers("vector")
    separate(layers, list(slabs), shapes, box(*WIN) if allowed is None else allowed, grid, K,
             MaskProfile(), OffGrid(page, 205, 243, lines))
    return layers


def _bounds(shapes: list[Polygon]) -> set[tuple[float, ...]]:
    return {shape.bounds for shape in shapes}


def _axis(page: pymupdf.Page, y: float = 107.5) -> None:
    """Горизонтальная ось, продолженная за рамку сетки."""
    _chain(page, (40, y), (480, y))


def test_column_on_axis_is_accepted_and_marked() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page)
        inside = _column(page, 100, 100, 26, 15)
        turned = _column(page, 300, 100, 15, 26)
        result = _split(page, [inside, turned])
        assert [s.bounds for s in result.vertical] == [inside.bounds, turned.bounds]
        assert _bounds(result.off_grid) == _bounds([turned])
        assert not result.review
        items = [e for e in _layer_items(result, "vertical") if e.cls == "vertical"]
        assert [e.details for e in items] == [{}, {"outside_grid": True}]


@pytest.mark.parametrize("look", [
    {"fill": None, "hatch": False},     # пустая рамка
    {"hatch": False},                   # ровная заливка без штриха
    {"fill": .2},                       # другая заливка
])
def test_rectangle_of_other_look_on_axis_stays_review(look: dict[str, float | bool | None]) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page)
        inside = _column(page, 100, 100, 26, 15)
        other = _column(page, 300, 100, 26, 15, **look)
        result = _split(page, [inside, other])
        assert _bounds(result.vertical) == _bounds([inside])
        assert not result.off_grid
        assert [(f.reason, f.shape.bounds) for f in result.review] == [
            ("outside_grid", other.bounds)
        ]


def test_promoted_columns_keep_previous_order() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page, 57.5)
        first = _column(page, 300, 50, 26, 15)
        inside = [_column(page, 100, y, 26, 15) for y in (100, 200)]
        result = _split(page, [first, *inside], grid=box(40, 80, 200, 460),
                        lines=(([100., 200.], [57.5, 207.5]),))
        # Принятые за рамкой идут последними: id прежних вертикалей вида не меняются.
        assert result.vertical[-1].bounds == first.bounds
        assert result.off_grid == result.vertical[-1:]


def test_no_column_inside_grid_means_no_promotion() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page)
        pair = [_column(page, 300, 100, 26, 15), _column(page, 400, 100, 26, 15)]
        result = _split(page, pair)
        assert not result.vertical
        assert [f.reason for f in result.review] == ["outside_grid", "outside_grid"]


def test_no_axes_means_no_promotion() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page)
        inside = _column(page, 100, 100, 26, 15)
        same = _column(page, 300, 100, 26, 15)
        # Нет осей или нет ни одного шага сетки: место подтвердить нечем.
        for lines in ((), (([100.], [107.5]),)):
            assert not _split(page, [inside, same], lines=lines).off_grid
        assert _split(page, [inside, same]).off_grid


def test_excluded_and_cut_rectangles_are_not_promoted() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        for y in (47.5, 107.5, 207.5, 447.5):
            _axis(page, y)
        inside = _column(page, 100, 100, 26, 15)
        legend = _column(page, 400, 40, 26, 15)
        stamp = _column(page, 400, 440, 26, 15)
        cut = _column(page, 300, 200, 40, 15)
        allowed = box(*WIN).difference(unary_union([
            box(380, 20, 500, 80), box(380, 420, 500, 500), box(326, 180, 360, 230),
        ]))
        result = _split(page, [inside, legend, stamp, cut], allowed=allowed,
                        lines=(([100., 200.], [47.5, 107.5, 207.5, 447.5]),))
        assert _bounds(result.vertical) == _bounds([inside])
        assert not result.off_grid and "edge_cut" not in result.notes
        # Легенда и штамп вычтены из области целиком, обрезанный контур остаётся спорным.
        assert [f.reason for f in result.review] == ["outside_grid"]


def test_columns_between_two_buildings() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _chain(page, (40, 307.5), (480, 307.5))
        left = _column(page, 100, 100, 26, 15)
        right = _column(page, 420, 100, 26, 15)
        between = [_column(page, x, 300, 26, 15) for x in (230, 290)]
        grid = unary_union([box(40, 40, 160, 460), box(380, 40, 480, 460)])
        result = _split(page, [left, right, *between], grid=grid, lines=(
            ([100., 140.], [107.5, 307.5]), ([420., 460.], [107.5, 307.5]),
        ))
        assert _bounds(result.vertical) == _bounds([left, right, *between])
        assert _bounds(result.off_grid) == _bounds(between)


def test_inside_grid_result_does_not_depend_on_confirmation() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page)
        shapes = [_column(page, 100, 100, 26, 15), _column(page, 100, 200, 2, 2),
                  _column(page, 150, 300, 40, 40, hatch=False)]
        before = Layers("vector")
        separate(before, [], shapes, box(*WIN), GRID, K, MaskProfile())
        after = _split(page, shapes)
        assert after.vertical == before.vertical and after.review == before.review
        assert not after.off_grid


def test_promoted_column_is_not_part_of_slab_void() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        _axis(page, 307.5)
        inside = _column(page, 100, 100, 26, 15)
        in_void = _column(page, 300, 300, 26, 15)
        slab = box(20, 20, 480, 480).difference(box(240, 240, 400, 400))
        result = _split(page, [inside, in_void], slabs=(slab,),
                        lines=(([100., 200.], [107.5, 307.5]),))
        assert _bounds(result.off_grid) == _bounds([in_void])
        assert unary_union(result.openings).intersection(in_void).area == 0


def test_axis_is_found_on_turned_sheet() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=500)
        page.set_rotation(90)
        _axis(page)
        inside = _column(page, 100, 100, 26, 15)
        same = _column(page, 300, 100, 26, 15)
        empty = _column(page, 400, 100, 26, 15, fill=None, hatch=False)
        result = _split(page, [inside, same, empty])
        assert _bounds(result.off_grid) == _bounds([same])


def test_extract_reports_columns_outside_axis_window() -> None:
    """Сквозной путь вида по растру: колонна за рамкой принята и видна в статистике вида."""
    with pymupdf.open() as drawing, pymupdf.open() as pdf:
        source = drawing.new_page(width=500, height=500)
        for x, y in ((100, 100), (100, 300), (400, 100)):
            _column(source, x, y, 30, 30)
        _column(source, 400, 300, 30, 60)
        page = pdf.new_page(width=500, height=500)
        page.insert_image(page.rect, pixmap=source.get_pixmap(matrix=pymupdf.Matrix(4, 4)))
        _chain(page, (60, 115), (480, 115))
        result = extract(pdf, page, WIN, [], [(40, 40, 200, 460)], [SCALE], "vertical",
                         load_params(None), MaskProfile(),
                         axis_lines=[([115., 195.], [115., 315.])])
        assert len(result.vertical) == 3
        assert [f.reason for f in result.review] == ["outside_grid"]
        assert result.raster_stats["off_grid_vertical_count"] == 1


# Сетка вида: оси через 100 pt, прочерчены дальше рамки колонн — до «кружков».
AXES = (100., 200., 300., 400.)
FRAME = box(90, 90, 410, 410)
SHEET = box(0, 0, 1000, 900)


def _plan(page: pymupdf.Page, *, reach: float = 600.) -> list[Polygon]:
    """Прочерченные штрихпунктиром оси и принятые колонны в узлах сетки."""
    for line in AXES:
        _chain(page, (line, 60), (line, reach))
        _chain(page, (60, line), (reach, line))
    return [_column(page, x - 13, y - 7.5, 26, 15) for x in AXES for y in AXES]


def _at(page: pymupdf.Page, x: float, y: float, w: float = 40, h: float = 20,
        **look: float | bool | None) -> Polygon:
    return _column(page, x - w / 2, y - h / 2, w, h, **look)


def _confirm(
    page: pymupdf.Page, inside: list[Polygon], outside: list[Polygon],
    *more: tuple[list[float], list[float]],
) -> list[bool]:
    """more — оси других сеток того же вида."""
    layers = Layers("vector")
    separate(layers, [], [*inside, *outside], SHEET, FRAME, K, MaskProfile(),
             OffGrid(page, 205, 243, [(AXES, AXES), *more]))
    assert _bounds(inside) <= _bounds(layers.vertical)
    return [shape.bounds in _bounds(layers.off_grid) for shape in outside]


def test_column_on_drawn_axis_continuation() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        # Своё сечение, на прочерченной оси / в стороне от оси / там, где ось не прочерчена.
        on_axis = _at(page, 200, 550, 60, 25)
        beside = _at(page, 265, 550, 60, 24)
        beyond = _at(page, 300, 800, 60, 23)
        assert _confirm(page, inside, [on_axis, beside, beyond]) == [True, False, False]


@pytest.mark.parametrize(("lines", "drawn", "y", "expected"), [
    ([500., 600.], [500., 600.], 550, True),
    ([500., 600.], [500.], 550, False),                             # одна сторона не прочерчена
    ([500., 680., 780., 880.], [500., 680., 780., 880.], 590, False),  # промежуток шире ряда
])
def test_column_in_cell_of_axes_from_two_grids(
    lines: list[float], drawn: list[float], y: float, expected: bool,
) -> None:
    """Сбоку от всех осей, но между прочерченными: ячейку замыкают оси соседней сетки."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=890)
        for line in drawn:
            _chain(page, (60, line), (600, line))
        beside = _at(page, 250, y, 60, 24)
        assert _confirm(page, inside, [beside]) == [False]
        assert _confirm(page, inside, [beside], ([100., 200.], lines)) == [expected]


def test_shared_axes_of_one_direction_keep_the_grid_step() -> None:
    """Общие оси только одного направления — не сетка: их шаг не заменяет шаг осей корпуса."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=890)
        row = [_at(page, 200, y, 60, 24) for y in (550, 650, 750)]
        between = _at(page, 600, 700, 60, 26)
        assert _confirm(page, inside, [*row, between]) == [True, True, True, False]
        for shared in ([180., 205.], [150., 650.]):
            assert _confirm(page, inside, [*row, between], (shared, [])) == [
                True, True, True, False]


@pytest.mark.parametrize(("drawn", "reach", "expected"), [
    (True, 60, True), (False, 60, False),
    (True, 450, False),                                    # линия не доходит до сетки корпуса
])
def test_column_on_shared_axis_of_one_direction(
    drawn: bool, reach: float, expected: bool,
) -> None:
    """Общая ось подтверждает колонну, только если прочерчена и связана с осями корпуса."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        if drawn:
            _chain(page, (500, reach), (500, 700))
        column = _at(page, 500, 560, 60, 24)
        assert _confirm(page, inside, [column]) == [False]
        assert _confirm(page, inside, [column], ([500., 600.], [])) == [expected]


def test_legend_samples_in_cell_are_not_promoted() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=890)
        for line in (500, 600):
            _chain(page, (60, line), (600, line))
        samples = [_at(page, 250, 520 + 28 * j) for j in range(3)]
        assert not any(_confirm(page, inside, samples, ([100., 200.], [500., 600.])))


def test_row_continuing_accepted_columns() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        row = [_at(page, x, 100) for x in (520, 620)]
        third = _at(page, 800, 700)
        assert _confirm(page, inside, [*row, third]) == [True, True, False]


def test_row_tied_to_plan_lines_across() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        tied = [_at(page, x, 520) for x in (100, 200, 340)]
        loose = [_at(page, x, 620) for x in (150, 250, 360)]
        assert _confirm(page, inside, [*tied, *loose]) == [True] * 3 + [False] * 3


def test_two_equal_sections_are_not_a_series() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        pair = [_at(page, 100, y) for y in (520, 620)]
        assert _confirm(page, inside, pair) == [False, False]
        third = _at(page, 100, 720)
        assert _confirm(page, inside, [*pair, third]) == [True] * 3


@pytest.mark.parametrize("size", [(26, 15), (40, 20)])
@pytest.mark.parametrize("columns", [1, 3])
def test_legend_samples_are_not_promoted(size: tuple[int, int], columns: int) -> None:
    """Столбик и сетка образцов вплотную, нарочно на продолжении прочерченной оси."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        samples = [_at(page, 200 + 45 * i, 480 + 28 * j, *size)
                   for i in range(columns) for j in range(4)]
        assert not any(_confirm(page, inside, samples))


def test_scaled_key_plan_is_not_promoted() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        tiny = [_at(page, 600 + 30 * i, 600 + 30 * j, 12, 9) for i in range(4) for j in range(3)]
        assert not any(_confirm(page, inside, tiny))


@pytest.mark.parametrize("left", [640., 150., 100.])
def test_section_table_is_not_promoted(left: float) -> None:
    """Таблица одинаковых сечений с шагом сетки; при left=100 столбцы в створе принятых колонн."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        table = [_at(page, left + 100 * i, y) for i in range(3) for y in (650, 750)]
        for y in (600, 700, 800):
            page.draw_line((left - 50, y), (left + 250, y), width=.5)
        assert not any(_confirm(page, inside, table))


def test_detail_stamp_stair_and_soil_are_not_promoted() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        detail = [_at(page, 700, 300, 120, 80), _at(page, 850, 320, 30, 90)]
        stamp = [_at(page, 700 + 80 * i, 850, 70, 20, hatch=False) for i in range(3)]
        stair = [_at(page, 200, 480 + 40 * i, 60, 22, fill=None, hatch=False) for i in range(4)]
        soil = [_at(page, 300, 480 + 90 * i, 60, 30, fill=None) for i in range(3)]
        assert not any(_confirm(page, inside, [*detail, *stamp, *stair, *soil]))


def test_vector_notes_over_tiles_do_not_change_look() -> None:
    """Размеры и подписи вектором поверх тайлов не мешают узнать колонну в растре."""
    with pymupdf.open() as drawing, pymupdf.open() as pdf:
        source = drawing.new_page(width=500, height=500)
        for x, y in ((100, 100), (100, 300)):
            _column(source, x, y, 30, 30)
        _column(source, 180, 420, 40, 24)
        page = pdf.new_page(width=500, height=500)
        page.insert_image(page.rect, pixmap=source.get_pixmap(matrix=pymupdf.Matrix(4, 4)))
        for y in (105, 110, 115, 120, 125, 305, 310, 315, 320, 325):
            page.draw_line((80, y), (150, y), width=2)
        _chain(page, (200, 20), (200, 480))
        args = (pdf, page, WIN, [], [(40, 40, 200, 340)], [SCALE], "vertical",
                load_params(None), MaskProfile())
        lines = [([100., 200.], [100., 300.])]
        first = extract(*args, axis_lines=lines)
        assert len(first.off_grid) == 1 and len(first.vertical) == 3
        assert not extract(*args).off_grid
        # Рендер листа крупнее кладёт тайл в кэш MuPDF: результат от этого не зависит.
        page.get_pixmap(matrix=pymupdf.Matrix(8, 8))
        assert extract(*args, axis_lines=lines).off_grid == first.off_grid


# Близнец по размеру сам по себе не доказательство: образец легенды или узла того же размера.


@pytest.mark.parametrize("samples", [1, 2])
def test_twin_without_place_is_not_promoted(samples: int) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        legend = [_at(page, 800, 700 - 100 * i, 26, 15) for i in range(samples)]
        assert not any(_confirm(page, inside, legend))


def test_twin_continuing_accepted_row_is_promoted() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        twin = _at(page, 520, 100, 26, 15)
        wider = _at(page, 520, 200, 27, 14)          # соседнее сечение — не близнец
        corner = box(507, 292.5, 533, 307.5).difference(box(515, 297, 533, 307.5))
        _at(page, 520, 300, 26, 15)                  # под уголком та же штриховка
        assert _confirm(page, inside, [twin, wider, corner]) == [True, False, False]


def test_accepted_outside_grid_is_not_a_sample() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        first = _at(page, 520, 100, 26.5, 15)        # близнец принятой в сетке
        second = _at(page, 520, 200, 27, 15)         # близнец только для принятой за рамкой
        assert _confirm(page, inside, [first, second]) == [True, False]


# Сплошная линия на координате оси — не ось.


def test_table_ruling_is_not_an_axis() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        cell = _at(page, 800, 200, 44, 30)
        page.draw_line((420, 200), (960, 200), width=.5)
        assert _confirm(page, inside, [cell]) == [False]
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        cell = _at(page, 800, 200, 44, 30)
        _chain(page, (420, 200), (960, 200))
        assert _confirm(page, inside, [cell]) == [True]


def test_detail_frame_line_is_not_an_axis() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        detail = _at(page, 187, 600, 26, 40)
        for a, b in (((200, 420), (990, 420)), ((990, 420), (990, 790)),
                     ((990, 790), (200, 790)), ((200, 790), (200, 420))):
            page.draw_line(a, b, width=.8)
        assert _confirm(page, inside, [detail]) == [False]


@pytest.mark.parametrize("size", [(8, 100), (44, 100)])
def test_own_edge_is_not_an_axis(size: tuple[int, int]) -> None:
    """Перегородка и иное сечение с кромкой на координате оси; кромки — отрезками."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=600)
        w, h = size
        part = _column(page, 200, 615, w, h)
        for a, b in (((200, 615), (200 + w, 615)), ((200 + w, 615), (200 + w, 615 + h)),
                     ((200 + w, 615 + h), (200, 615 + h)), ((200, 615 + h), (200, 615))):
            page.draw_line(a, b, width=.8)
        assert _confirm(page, inside, [part]) == [False]


@pytest.mark.parametrize("dashes,expected", [
    ("[18 5 1.5 5] 0", True),      # штрихпунктир паттерном одного отрезка
    ("[8 4] 0", False),            # невидимая кромка: штрихи без точек
    (None, False),                 # сплошная
])
def test_dash_pattern_of_single_segment(dashes: str | None, expected: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        cell = _at(page, 800, 200, 44, 30)
        page.draw_line((420, 200), (960, 200), width=.3, dashes=dashes)
        assert _confirm(page, inside, [cell]) == [expected]


@pytest.mark.parametrize("start,expected", [(420., True), (600., False)])
def test_detached_axis_of_a_detail_is_not_the_plan_axis(start: float, expected: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        detail = _at(page, 800, 200, 44, 30)
        _chain(page, (start, 200), (960, 200))
        assert _confirm(page, inside, [detail]) == [expected]


# Чужие линии на координате оси не связывают отдельный узел с сеткой.


@pytest.mark.parametrize("pieces", [
    [(420., 700.)],                                        # размерная линия целиком
    [(420., 500.), (500., 580.), (580., 640.), (640., 700.)],   # она же кусками
])
def test_solid_line_does_not_connect_detail_to_grid(
    pieces: list[tuple[float, float]],
) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        detail = _at(page, 800, 200, 44, 30)
        _chain(page, (700, 200), (960, 200))
        for a, b in pieces:
            page.draw_line((a, 200), (b, 200), width=.3)    # то же перо, что и у оси
        assert _confirm(page, inside, [detail]) == [False]


@pytest.mark.parametrize("pen", [
    {"width": .8, "color": (0, 0, 0)}, {"width": .3, "color": (1, 0, 0)},
])
def test_lines_of_other_pen_do_not_connect_detail_to_grid(
    pen: dict[str, float | tuple[int, int, int]],
) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        detail = _at(page, 800, 200, 44, 30)
        _chain(page, (700, 200), (960, 200))
        for x in (435, 510, 585, 645):                      # разрывы короче четверти шага
            page.draw_line((x, 200), (x + 55, 200), **pen)
        assert _confirm(page, inside, [detail]) == [False]


def test_mixed_pens_at_contour_keep_the_axis_pen() -> None:
    """У контура поверх оси лежит чужая линия: цепочка идёт пером штрихпунктира."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        cell = _at(page, 800, 200, 44, 30)
        _chain(page, (420, 200), (960, 200))
        page.draw_line((795, 200), (805, 200), width=1.2)
        assert _confirm(page, inside, [cell]) == [True]


@pytest.mark.parametrize("pieces", [[(500., 595.)], [(500., 545.), (545., 590.)]])
def test_short_solid_over_own_axis_keeps_the_axis(pieces: list[tuple[float, float]]) -> None:
    """Грань стены тем же пером поверх оси: штрихи под ней продолжают цепочку."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        cell = _at(page, 800, 200, 44, 30)
        _chain(page, (420, 200), (960, 200))
        for a, b in pieces:
            page.draw_line((a, 200), (b, 200), width=.3)
        assert _confirm(page, inside, [cell]) == [True]


def test_axis_below_the_grid_is_connected_by_the_same_rules() -> None:
    """Сторона меньших координат: чужая сплошная не связывает, своя ось связывает."""
    for own, expected in ((False, False), (True, True)):
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=1000, height=900)
            lines = [(x + 500, y) for x in AXES for y in AXES]
            inside = [_column(page, x - 13, y - 7.5, 26, 15) for x, y in lines]
            for line in AXES:
                _chain(page, (480, line), (960, line))
            detail = _at(page, 150, 200, 44, 30)
            _chain(page, (20, 200), (250, 200))
            if own:
                _chain(page, (250, 200), (480, 200))
            else:
                page.draw_line((250, 200), (480, 200), width=.3)
            layers = Layers("vector")
            separate(layers, [], [*inside, detail], SHEET, box(590, 90, 910, 410), K,
                     MaskProfile(), OffGrid(page, 205, 243, [([600., 700., 800., 900.], AXES)]))
            assert (detail.bounds in _bounds(layers.off_grid)) is expected


# Шаг берётся у ближайшей сетки, а не общий по всем.


def test_small_step_grid_does_not_pass_legend_beside_it() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        legend = [_at(page, 813, 500 + 25 * i, 26, 15) for i in range(3)]
        small = ([600., 630., 660., 690., 720.], [500., 530., 560., 590., 620.])
        assert not any(_confirm(page, inside, legend, small))


def test_far_small_step_grid_does_not_loosen_stack_rule() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page)
        legend = [_at(page, 200, 480 + 40 * i) for i in range(3)]
        small = ([800. + 30 * i for i in range(5)], [800. + 30 * i for i in range(3)])
        assert not any(_confirm(page, inside, legend, small))


# Пороги правила: по обе стороны каждого.


@pytest.mark.parametrize("pitch,expected", [(45, False), (55, True)])
def test_stack_is_closer_than_half_of_step(pitch: int, expected: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=700)
        row = [_at(page, 200, 480 + pitch * i) for i in range(3)]
        assert _confirm(page, inside, row) == [expected] * 3


@pytest.mark.parametrize("x,expected", [(540, True), (560, False)])
def test_row_does_not_cross_gap_over_one_and_half_steps(x: int, expected: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        assert _confirm(page, inside, [_at(page, x, 100, 26, 15)]) == [expected]


@pytest.mark.parametrize("second,expected", [(200, True), (250, False)])
def test_row_needs_two_members_on_plan_lines(second: int, expected: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        for x in (100, 200):
            _chain(page, (x, 420), (x, 700))
        row = [_at(page, x, 620) for x in (100, second, 340)]
        assert _confirm(page, inside, row)[-1] is expected


def _drawn(pieces: list[tuple[float, float]]) -> bool:
    """Прочерчена ли ось в окне 0..100 с этими кусками."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        for low, high in pieces:
            page.draw_line((50, 100 + low), (50, 100 + high), width=.3)
        return OffGrid(page, 205, 243)._drawn(0, 50., 150., 50.)


def _strokes(*lengths: float, gap: float = 3., at: float = 10.) -> list[tuple[float, float]]:
    pieces = []
    for length in lengths:
        pieces.append((at, at + length))
        at += length + gap
    return pieces


@pytest.mark.parametrize("dash,expected", [(12, True), (7, False)])
def test_axis_covers_enough_of_the_window(dash: int, expected: bool) -> None:
    # Три штриха и две точки: покрытие 0,38 и 0,23 участка в шаг сетки.
    assert _drawn(_strokes(dash, 1, dash, 1, dash)) is expected


@pytest.mark.parametrize("dots,expected", [(1, False), (2, True)])
def test_axis_needs_two_dots(dots: int, expected: bool) -> None:
    assert _drawn(_strokes(*([18, 1.5] * dots), 18, 18)) is expected


@pytest.mark.parametrize("dot,expected", [(3.6, True), (5.8, False)])
def test_dot_is_much_shorter_than_dashes(dot: float, expected: bool) -> None:
    assert _drawn(_strokes(18, dot, 18, dot, 18)) is expected


def test_dot_is_tied_to_dashes_by_short_gaps() -> None:
    assert not _drawn(_strokes(12, 1, 12, 1, 12, gap=14, at=0))


@pytest.mark.parametrize("gap,expected", [(20, True), (32, False)])
def test_axis_from_grid_to_contour_has_no_long_breaks(gap: int, expected: bool) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        cell = _at(page, 800, 200, 44, 30)
        _chain(page, (420, 200), (600, 200))
        _chain(page, (600 + gap, 200), (960, 200))
        assert _confirm(page, inside, [cell]) == [expected]


@pytest.mark.parametrize("rotation,raster", [(0, False), (90, False), (90, True)])
def test_look_does_not_depend_on_strip_height(
    rotation: int, raster: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        shape = _column(page, 100, 100, 90, 140)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4))
        array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        page.set_rotation(rotation)

        def look() -> object:
            tiles = (lambda: (array, 0., 0., 4.)) if raster else None
            return OffGrid(page, 205, 243, raster=tiles)._look(shape)

        whole = look()
        monkeypatch.setattr(off_grid, "_STRIP_ROWS", 7)
        assert whole is not None and look() == whole


def test_known_limit_table_next_to_columns_is_promoted() -> None:
    """Известное ложное принятие: таблица в створе колонн ближе полутора шагов неотличима."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=900)
        inside = _plan(page, reach=420)
        table = [_at(page, x, y) for x in (100, 200, 300) for y in (500, 600)]
        assert all(_confirm(page, inside, table))
