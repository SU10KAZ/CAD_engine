import re
from itertools import pairwise

import pytest
from shapely.geometry import Polygon, box

from cad_monolith.opening_marks import (
    Stroke,
    TextBox,
    is_pit,
    label_leads,
    level_labels,
    shaft_marks,
    stair_runs,
)


def test_shaft_requires_independent_closed_frame() -> None:
    symbol: list[Stroke] = [((0, 0), (12, 72), .3), ((60, 80), (12, 72), .3)]
    frame: list[Stroke] = [
        ((0, 0), (60, 0), .9), ((60, 0), (60, 80), .9),
        ((60, 80), (0, 80), .9), ((0, 80), (0, 40), .9), ((0, 40), (0, 0), .9),
    ]
    walls = box(-5, -5, 65, 85).difference(box(0, 0, 60, 80))
    mark, = shaft_marks(symbol + frame + frame, walls, 30)
    assert mark.shape.equals(box(0, 0, 60, 80))
    assert mark.wall_share == pytest.approx(1)
    assert mark.overlap == 0
    assert not shaft_marks(symbol + frame[:-1], walls, 30)
    assert not shaft_marks(symbol[:1] + frame, walls, 30)
    assert not shaft_marks(symbol + frame + [((12, 72), (80, 90), .3)], walls, 30)
    # Полная рамка 300×400 мм — отверстие, 60×80 мм — уже нет.
    assert shaft_marks(symbol + frame, walls, 5)[0].framed
    assert not shaft_marks(symbol + frame, walls, 1)
    assert len(shaft_marks(symbol + frame, walls, 5, min_side_mm=250)) == 1
    with pytest.raises(ValueError):
        shaft_marks(symbol, walls, float("nan"))


def test_stair_run_not_connected_across_landing_or_duplicate_lines() -> None:
    steps: list[Stroke] = [((0, i*10), (40, i*10), .5) for i in range(16) if i not in (7, 8)]
    runs = stair_runs(steps + steps, 30)
    assert [r.bounds for r in runs] == [(0, 0, 40, 60), (0, 90, 40, 150)]
    assert not stair_runs(steps, 50)
    assert not stair_runs(steps[:4]*4, 30)


SYMBOL: list[Stroke] = [((0, 0), (12, 72), .3), ((60, 80), (12, 72), .3)]


def _frame(*points: tuple[float, float]) -> list[Stroke]:
    return [(a, b, .9) for a, b in pairwise(points)]


def test_shaft_side_may_be_open_only_between_wall_stubs() -> None:
    ring = box(-5, -5, 65, 85).difference(box(0, 0, 60, 80))
    door = _frame((15, 0), (0, 0), (0, 80), (60, 80), (60, 0), (45, 0))
    mark, = shaft_marks(SYMBOL + door, ring.difference(box(15, -5, 45, 0)), 30)
    assert mark.shape.equals(box(0, 0, 60, 80))
    assert min(mark.sides) < .9
    # Проходной лифт: проёмы напротив друг друга.
    through = [*_frame((15, 0), (0, 0), (0, 80), (15, 80)),
               *_frame((45, 80), (60, 80), (60, 0), (45, 0))]
    walls = ring.difference(box(15, -5, 45, 85))
    assert len(shaft_marks(SYMBOL + through, walls, 30)) == 1
    # Простенка у угла нет: сторона просто не дочерчена.
    corner = _frame((0, 0), (0, 80), (60, 80), (60, 0), (45, 0))
    assert not shaft_marks(SYMBOL + corner, ring.difference(box(-5, -5, 45, 0)), 30)
    # Линии у углов есть, но это не стены.
    assert not shaft_marks(SYMBOL + door, ring.difference(box(-5, -5, 65, 0)), 30)
    # Знака нет — выреза нет, даже если ячейка замкнута стенами.
    assert not shaft_marks(_frame((0, 0), (0, 80), (60, 80), (60, 0), (0, 0)), ring, 30)


def test_elbow_with_float_noise_is_one_joint() -> None:
    noisy: list[Stroke] = [
        ((0, 0), (11.999995, 71.999992), .3), ((60, 80), (12.000011, 72.000008), .3)
    ]
    frame = _frame((0, 0), (60, 0), (60, 80), (0, 80), (0, 0))
    ring = box(-5, -5, 65, 85).difference(box(0, 0, 60, 80))
    assert len(shaft_marks(noisy + frame, ring, 30)) == 1
    apart: list[Stroke] = [SYMBOL[0], ((60, 80), (12.5, 72), .3)]
    assert not shaft_marks(apart + frame, ring, 30)


def test_stepped_shaft_keeps_landing_in_slab() -> None:
    steps = ((0, 0), (0, 80), (60, 80), (60, 30), (35, 30), (35, 0), (0, 0))
    ring = box(-5, -5, 65, 85).difference(box(0, 0, 60, 80))
    mark, = shaft_marks(SYMBOL + _frame(*steps), ring, 30)
    assert mark.shape.symmetric_difference(Polygon(steps)).area < 10  # узлы сведены к сетке 0,12
    assert not mark.shape.intersects(box(36, 1, 59, 29))
    # Ступень не замкнута — форма выреза неизвестна.
    assert not shaft_marks(SYMBOL + _frame(*steps[:5]), ring, 30)


def test_shaft_cell_may_extend_past_mark_corner() -> None:
    # Знак начат от внутреннего угла ступени: прямоугольник знака меньше самой шахты.
    steps = ((0, 0), (60, 0), (60, 80), (-25, 80), (-25, 40), (0, 40), (0, 0))
    ring = box(-30, -5, 65, 85).difference(Polygon(steps))
    mark, = shaft_marks(SYMBOL + _frame(*steps), ring, 30)
    assert mark.shape.symmetric_difference(Polygon(steps)).area < 15
    # Конец знака стоит посреди стены: граница отверстия на листе не показана.
    room = ((-50, 0), (60, 0), (60, 80), (-50, 80), (-50, 0))
    walls = box(-55, -5, 65, 85).difference(Polygon(room))
    assert not shaft_marks(SYMBOL + _frame(*room), walls, 30)


def _pit(cell: Polygon, label: Polygon, *lines: Stroke) -> bool:
    return is_pit(cell, label_leads([label], [*SYMBOL, *lines]))


def test_own_thickness_label_means_pit_not_hole() -> None:
    cell, label = box(0, 0, 60, 80), box(30, 30, 38, 50)
    assert _pit(cell, label)
    assert not _pit(cell, box(80, 30, 88, 50))
    # Подпись стоит в шахте из-за тесноты, выноска ведёт на соседнюю площадку.
    assert not _pit(cell, label, ((34, 52), (34, 95), .3))
    # Размерная линия рядом с подписью и штрих соседней стены — не выноски.
    assert _pit(cell, label, ((41, 40), (41, 95), .3))
    assert _pit(cell, label, ((34, 60), (34, 95), .3))
    assert _pit(cell, label, ((34, 81), (40, 87), .3))


def test_leader_from_outside_label_means_pit() -> None:
    cell, label = box(0, 0, 60, 80), box(90, 30, 110, 50)
    leader: Stroke = ((86, 40), (40, 30), .3)
    assert _pit(cell, label, leader)
    # Выноска к соседней ячейке, проходящая мимо, и размерная линия через ячейку.
    assert not _pit(cell, label, ((86, 40), (70, 90), .3))
    assert not _pit(cell, label, ((80, 52), (30, 52), .3))
    # Знак соседнего отверстия рядом с чужой подписью целиком внутри своей рамки.
    assert not _pit(cell, box(62, 80, 82, 90))


def test_leader_may_start_at_elevation_row() -> None:
    def word(x: float, text: str) -> TextBox:
        return x, 0., x + 10, 20., text

    pattern = re.compile(r"t=(\d+)")
    label, = level_labels([word(0, "-10,750"), word(12, "t=400"), word(40, "2950")], pattern)
    assert label.bounds == (0, 0, 22, 20)
    assert level_labels([word(0, "-10,750")], pattern) == []


def test_framed_opening_needs_no_walls() -> None:
    def cell(x: float, w: float, h: float, pen: float) -> list[Stroke]:
        pts = [(x, 0.), (x + w, 0.), (x + w, h), (x, h), (x, 0.)]
        return [(a, b, pen) for a, b in pairwise(pts)]

    def sign(x: float, w: float, h: float) -> list[Stroke]:
        elbow = (x + .15*w, .9*h)
        return [((x, 0.), elbow, .24), ((x + w, h), elbow, .24)]

    nothing = Polygon()
    mark, = shaft_marks(cell(0, 6, 8, .84) + sign(0, 6, 8), nothing, 35.)
    assert mark.framed and mark.shape.equals(box(0, 0, 6, 8))
    # Полной рамке верхний предел не нужен: на листах есть проёмы длиной 7,2 м.
    assert shaft_marks(cell(0, 60, 210, .84) + sign(0, 60, 210), nothing, 35.)[0].framed
    # Рамка тем же пером, что и знак; рамка без стороны; рамка без знака; слишком мелкая.
    assert not shaft_marks(cell(0, 6, 8, .24) + sign(0, 6, 8), nothing, 35.)
    assert not shaft_marks(cell(0, 6, 8, .84)[1:] + sign(0, 6, 8), nothing, 35.)
    assert not shaft_marks(cell(0, 6, 8, .84), nothing, 35.)
    assert not shaft_marks(cell(0, 2, 8, .84) + sign(0, 2, 8), nothing, 35.)
    # Знак перечёркивает рамку: излом посередине — это не знак отверстия.
    cross: list[Stroke] = [((0, 0), (3, 4), .24), ((6, 8), (3, 4), .24)]
    assert not shaft_marks(cell(0, 6, 8, .84) + cross, nothing, 35.)
