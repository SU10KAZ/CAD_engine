"""Сетка «корпус/ось» рядом с марками разрезов. Только синтетика."""

import math
from collections.abc import Iterable
from itertools import pairwise
from unittest.mock import patch

import pymupdf
import pytest

from cad_monolith import line_plans
from cad_monolith.axes import Word
from cad_monolith.axis_markers import Bubble, Marks, crossing_dashes
from cad_monolith.params import load_params
from cad_monolith.prefix_grid import (
    closed_ring,
    cyrillic_axis,
    plan_grids,
    polygon_marks,
)

type Point = tuple[float, float]
type Place = tuple[str, float, float]

R = 11.0
CLIP = (0.0, 0.0, 2000.0, 2000.0)
CORNERS = [(-R, -R), (R, -R), (R, R), (-R, R)]


def _chords(x: float, y: float, shift: float = 0.0) -> list[tuple[Point, Point]]:
    """Хорды окружности; `shift` раздвигает общие углы соседних хорд."""
    pts = [(x+R*math.cos(j*math.pi/12), y+R*math.sin(j*math.pi/12)) for j in range(24)]
    return [((a[0]+shift, a[1]), b) for a, b in pairwise(pts + pts[:1])]


def _drawing(kind: str, points: list[Point]) -> dict[str, object]:
    items = [("l", pymupdf.Point(a), pymupdf.Point(b)) for a, b in pairwise(points)]
    xs, ys = [q[0] for q in points], [q[1] for q in points]
    return {"type": kind, "items": items, "rect": pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))}


def _marker(corners: list[Point], *, ring: bool = True, shift: float = 0.0) -> Marks:
    x, y = 2191.0, 2123.0
    paths = [_drawing("f", [(x+a, y+b) for a, b in corners])]
    if ring:
        paths += [_drawing("s", [a, b]) for a, b in _chords(x, y, shift)]
    word: Word = (x-7, y-8, x+7, y+8, "7/5")
    return polygon_marks(paths, [word], (0, 0, 3000, 3000))


def test_background_split_into_lines_is_still_a_square() -> None:
    assert _marker(CORNERS).keys() == {"7/5"}
    assert _marker([*CORNERS, CORNERS[0]]).keys() == {"7/5"}
    assert not _marker(CORNERS, ring=False)
    # Квадратный bbox ещё не квадрат: треугольник, «бабочка», уголок.
    assert not _marker(CORNERS[:3])
    assert not _marker([CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]])
    assert not _marker([CORNERS[0], (0, -R), (0, R), CORNERS[3]])
    assert not _marker([CORNERS[0], CORNERS[1], CORNERS[2], (0, 0)])


def test_filled_ring_needs_no_background_square() -> None:
    x, y = 2191.0, 2123.0
    ring = [a for a, _ in _chords(x, y)]
    word: Word = (x-7, y-8, x+7, y+8, "7/5")
    window = (0., 0., 3000., 3000.)
    whole = _drawing("fs", [*ring, ring[0]])
    # Чужая хорда почти того же радиуса ломала сборку окружности из отрезков.
    foreign = _drawing("s", [(x-2, y+R*1.01), (x+2, y+R*1.01)])
    assert polygon_marks([whole, foreign], [word], window).keys() == {"7/5"}
    assert not polygon_marks([_drawing("fs", ring)], [word], window)
    assert not polygon_marks([_drawing("s", [*ring, ring[0]])], [word], window)


def test_ring_vertices_may_differ_only_by_rounding() -> None:
    center = Bubble(0, 0, R)
    assert closed_ring(center, _chords(0, 0, .03))
    assert not closed_ring(center, _chords(0, 0, .03)[:-1])
    assert not closed_ring(center, _chords(0, 0, .03*R))


def test_latin_twin_is_normalised_only_in_axis_letter() -> None:
    assert cyrillic_axis("5/A") == "5/А"
    assert cyrillic_axis("5/D") == "5/D"
    assert cyrillic_axis("A/5") == "A/5" and cyrillic_axis("5/AB") == "5/AB"


def _plan(letters: str, digits: Iterable[int] = range(1, 6)) -> Marks:
    marks = {f"5/{n}": [Bubble(200+100*n, 1200, R)] for n in digits}
    return marks | {f"5/{c}": [Bubble(100, 1100-90*i, R)] for i, c in enumerate(letters)}


def _letters(marks: Marks) -> list[str]:
    """Буквы сеток, в окне которых нет посторонних и повторных марок."""
    return ["".join(sorted(grid.y_by_let)) for grid, local, _ in plan_grids(marks, load_params())
            if len(local) == len(grid.x_by_num) + len(grid.y_by_let)
            and all(len(rings) == 1 for rings in local.values())]


def test_letter_series_with_and_without_excluded_sign() -> None:
    assert _letters(_plan("АБВГДЕЖЗИК")) == ["АБВГДЕЖЗИК"]
    assert _letters(_plan("ДЕЖИК")) == ["ДЕЖИК"]
    # Пропущена обязательная буква, нарушен порядок, чисто латинский ряд.
    assert not _letters(_plan("ДЕЖЗК"))
    assert not _letters(_plan("АБГВДЕ"))
    assert not _letters({cyrillic_axis(k): v for k, v in _plan("ABCDE").items()})


def test_digit_row_keeps_shifted_mark_but_not_a_gap() -> None:
    marks = _plan("АБВГ")
    marks["5/2"] = [Bubble(400, 1207, R)]
    grid, local, _ = plan_grids(marks, load_params())[0]
    assert grid.x_by_num[2] == 400 and set(local) == set(marks)
    marks["5/2"] = [Bubble(400, 1300, R)]
    assert not plan_grids(marks, load_params())


def test_section_marks_beside_the_plan_do_not_join_its_column() -> None:
    marks = _plan("АБВГ")
    marks["5/Б"].append(Bubble(120, 1500, R))
    assert _letters(marks) == ["АБВГ"]
    marks["5/Б"].append(Bubble(500, 900, R))
    assert not _letters(marks)


def _page(page: pymupdf.Page, places: list[Place]) -> list[Word]:
    words: list[Word] = []
    for label, x, y in places:
        page.draw_rect((x-R, y-R, x+R, y+R), color=None, fill=(1, 1, 1))
        for a, b in _chords(x, y):
            page.draw_line(a, b, width=.3)
        words.append((x-7, y-5, x+7, y+5, label))
    return words


def _dashes(page: pymupdf.Page, a: Point, b: Point, dash: float = 56, gap: float = 16) -> None:
    length = math.dist(a, b)
    ux, uy = (b[0]-a[0])/length, (b[1]-a[1])/length
    t = 0.0
    while t < length:
        e = min(t+dash, length)
        page.draw_line((a[0]+t*ux, a[1]+t*uy), (a[0]+e*ux, a[1]+e*uy), width=.24)
        t += dash+gap


def _locate(page: pymupdf.Page, words: list[Word]) -> line_plans.Plan | None:
    text = "Схема расположения несущих конструкций 5 этажа"
    with patch.object(line_plans, "words", return_value=words), patch.object(
        line_plans.page_cache, "text", return_value=text
    ):
        return line_plans.locate(page, load_params())


def _grid(page: pymupdf.Page, x: float, y: float, step: float, *, rows: int = 4) -> list[Place]:
    """План 5 × 4 оси со штриховыми линиями; `rows` — сколько буквенных линий начерчено."""
    places: list[Place] = []
    for i in range(5):
        places.append((f"5/{i+1}", x+(i+1)*step, y+4.6*step))
        _dashes(page, (x+(i+1)*step, y+.5*step), (x+(i+1)*step, y+4.5*step))
    for i, ch in enumerate("АБВГ"):
        places.append((f"5/{ch}", x, y+(4-i)*step))
        if i < rows:
            _dashes(page, (x+.3*step, y+(4-i)*step), (x+5.5*step, y+(4-i)*step))
    return places


def test_section_column_without_lines_does_not_compete() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1400, height=1000)
        places = _grid(page, 60, 40, 150)
        places += [(f"5/{ch}", 1050., 640.-150*i-14) for i, ch in enumerate("АБВГ")]
        words = _page(page, places)
        marks = polygon_marks(page.get_drawings(), words, tuple(page.rect))
        assert len(plan_grids(marks, load_params())) == 2
        plan = _locate(page, words)
        assert plan is not None
        assert plan.axes.y_by_let["А"] == pytest.approx(640)
        assert plan.axes.letter_label("А") == "5/А"


@pytest.mark.parametrize("rows", [4, 2])
def test_second_plan_on_the_sheet_is_refused(rows: int) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=1700)
        places = _grid(page, 60, 40, 150) + _grid(page, 60, 860, 150, rows=rows)
        assert _locate(page, _page(page, places)) is None
        assert len(plan_grids(polygon_marks(
            page.get_drawings(), _page(page, places), tuple(page.rect)), load_params())) >= 2


@pytest.mark.parametrize("foreign", ["5/9", "5/Б", "6/1"])
def test_foreign_mark_inside_second_plan_does_not_hide_it(foreign: str) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=1000, height=1700)
        places = [*_grid(page, 60, 40, 150), *_grid(page, 60, 860, 150), (foreign, 500., 1200.)]
        assert _locate(page, _page(page, places)) is None


def _views(page: pymupdf.Page, words: list[Word]) -> list[line_plans.Plan]:
    text = "Схема расположения несущих конструкций 5 этажа"
    with patch.object(line_plans, "words", return_value=words), patch.object(
        line_plans.page_cache, "text", return_value=text
    ):
        return line_plans.locate_views(page, load_params())


def test_every_plan_of_the_sheet_is_read_or_none() -> None:
    def views(second: list[Place] | None, rows: int = 4) -> list[line_plans.Plan]:
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=1000, height=1700)
            places = _grid(page, 60, 40, 150)
            if second is not None:
                places += _grid(page, 60, 860, 150, rows=rows) + second
            return _views(page, _page(page, places))

    both = views([])
    assert [round(p.axes.y_by_let["А"]) for p in both] == [640, 1460]
    assert both[0].net[3] < both[1].net[1]
    # Один план читает `locate`; второй план с чужой маркой или без линий не теряется молча.
    assert not views(None)
    assert not views([("5/9", 500., 1200.)])
    assert not views([], rows=2)


def test_small_plan_is_confirmed_by_dashes_through_the_whole_grid() -> None:
    for step, start in ((60, .3), (60, 2.5)):
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=700, height=600)
            places = _grid(page, 60, 40, step, rows=3)
            _dashes(page, (60+start*step, 40+step), (60+5.5*step, 40+step))
            plan = _locate(page, _page(page, places))
            assert (plan is not None) == (start < 1)


def test_crossing_dashes_reject_other_linework() -> None:
    chain = {(100.0+72*i, 56.0) for i in range(5)}
    assert crossing_dashes(chain, .25, (110, 430))
    # Разрыв приходится на край сетки: крайний штрих начинается уже за ней.
    assert crossing_dashes(chain, .25, (110, 380))
    assert not crossing_dashes(chain, .25, (90, 430))
    assert not crossing_dashes(chain, .25, (110, 450))
    assert not crossing_dashes(chain - {(244.0, 56.0)}, .25, (110, 430))
    assert not crossing_dashes(chain | {(300.0, 20.0)}, .25, (110, 430))
    assert not crossing_dashes({(100.0, 400.0)}, .25, (110, 430))
    assert not crossing_dashes({(100.0+90*i, 30.0) for i in range(5)}, .25, (110, 430))
