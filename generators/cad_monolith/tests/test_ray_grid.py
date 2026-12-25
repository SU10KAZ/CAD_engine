"""Сетка вида по лучам марок: наклон, вторая сетка и отказы. Только синтетика."""

import math

import pytest

from cad_monolith.mark_grid import Refusal, Ring
from cad_monolith.page_cache import Record
from cad_monolith.ray_grid import RayGrid, locate, replace_candidate, turn

R = 11.0
type Mark = tuple[str, Ring, list[Record]]


def _mark(label: str, u: float, v: float, tilt: float, *, across: bool, radius: float = R) -> Mark:
    """Марка в осях сетки (u, v) со своей линией: across — вдоль u, иначе вдоль v."""
    import pymupdf

    deg = tilt if across else tilt + 90
    ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y = turn((u, v), -tilt)
    dashes: list[Record] = [
        {"type": "s", "items": [(
            "l", pymupdf.Point(x + a * ux, y + a * uy),
            pymupdf.Point(x + (a + 40) * ux, y + (a + 40) * uy))]}
        for a in (radius + 50 * i for i in range(4))
    ]
    return label, Ring(x, y, radius), dashes


def _grid(tilt: float, prefix: str, u0: float, digits: int = 4, letters: int = 3) -> list[Mark]:
    return [
        *(_mark(f"{prefix}/{n}", u0 + 100 * n, 100, tilt, across=False)
          for n in range(1, digits + 1)),
        *(_mark(f"{prefix}/{ch}", u0, 200 + 150 * i, tilt, across=True)
          for i, ch in enumerate("АБВГ"[:letters])),
    ]


def _locate(marks: list[Mark]) -> RayGrid | Refusal:
    found: dict[str, list[Ring]] = {}
    drawings: list[Record] = []
    for label, ring, dashes in marks:
        found.setdefault(label, []).append(ring)
        drawings += dashes
    return locate(found, drawings)


@pytest.mark.parametrize("tilt", [0.0, 5.0, -12.0])
def test_grid_of_any_tilt(tilt: float) -> None:
    grid = _locate(_grid(tilt, "7", 300))
    assert isinstance(grid, RayGrid) and len(grid.families) == 1 and not grid.loose
    family = grid.families[0]
    assert family.tilt_deg == pytest.approx(tilt, abs=0.01)
    assert family.x == pytest.approx({f"7/{n}": 300 + 100 * n for n in range(1, 5)}, abs=0.1)
    assert family.y == pytest.approx({"7/А": 200, "7/Б": 350, "7/В": 500}, abs=0.1)


def test_half_right_angle_has_one_record() -> None:
    # −45° и 45° — одна сетка: контракт портала знает только второй из них.
    grid = _locate(_grid(45, "7", 300))
    assert isinstance(grid, RayGrid) and len(grid.families) == 1
    family = grid.families[0]
    assert family.tilt_deg == pytest.approx(45, abs=0.01) and -45 < family.tilt_deg <= 45
    assert family.x == pytest.approx({f"7/{n}": 300 + 100 * n for n in range(1, 5)}, abs=0.1)
    assert family.y == pytest.approx({"7/А": 200, "7/Б": 350, "7/В": 500}, abs=0.1)


@pytest.mark.parametrize("sides", [(44.97, 45.03), (45.03, 44.97)])
def test_spread_across_half_right_angle_is_one_family(sides: tuple[float, float]) -> None:
    # Разброс наклона марок 0,06° лежит по обе стороны стыка записи углов.
    marks = [
        _mark(label, u, v, sides[i % 2], across=across)
        for i, (label, u, v, across) in enumerate([
            *((f"7/{n}", 300 + 100 * n, 100, False) for n in range(1, 5)),
            *((f"7/{ch}", 300, 200 + 150 * j, True) for j, ch in enumerate("АБВ")),
        ])
    ]
    grid = _locate(marks)
    assert isinstance(grid, RayGrid) and len(grid.families) == 1 and not grid.loose
    family = grid.families[0]
    assert abs(family.tilt_deg) == pytest.approx(45, abs=0.04) and -45 < family.tilt_deg <= 45
    axes = {len(family.x): set(family.x), len(family.y): set(family.y)}
    assert axes == {4: {"7/1", "7/2", "7/3", "7/4"}, 3: {"7/А", "7/Б", "7/В"}}


def test_two_tilts_give_two_grids_with_the_larger_first() -> None:
    grid = _locate([*_grid(0, "8", 1200, 3), *_grid(12, "7", 300)])
    assert isinstance(grid, RayGrid)
    assert [round(f.tilt_deg) for f in grid.families] == [12, 0]
    axes = replace_candidate({"roi": 1, "bounds_norm": [0, 0, 1, 1]}, grid)
    first, others = axes["axes"], axes["second_axes"]
    assert isinstance(first, dict) and isinstance(others, list)
    assert first["tilt_deg"] == pytest.approx(12, abs=0.01) and len(others) == 1


def test_short_second_grid_only_supplements_a_full_one() -> None:
    short = _grid(5, "8", 1200, digits=2, letters=4)
    both = _locate([*_grid(0, "7", 300), *short])
    assert isinstance(both, RayGrid)
    assert [len(f.labels) for f in both.families] == [7, 6]
    alone = _locate(short)
    assert isinstance(alone, Refusal) and alone.reason == "few_rays"


def test_more_tilts_than_the_portal_reads_are_refused() -> None:
    # Контракт портала: основная сетка и не больше восьми вторых — лишняя роняла бы весь том.
    fan = [_grid(-36 + 8.0 * i, str(i), 1500 * i) for i in range(10)]
    nine = _locate([mark for grid in fan[:9] for mark in grid])
    assert isinstance(nine, RayGrid) and len(nine.families) == 9
    ten = _locate([mark for grid in fan for mark in grid])
    assert isinstance(ten, Refusal) and (ten.reason, ten.details) == ("too_many_tilts", ["10"])


def test_mark_without_a_line_stays_loose() -> None:
    bare = ("7/Д", Ring(300, 650, R), [])
    grid = _locate([*_grid(0, "7", 300), bare])
    assert isinstance(grid, RayGrid)
    assert grid.loose == ("7/Д",) and grid.loose_at == ((300, 650),)


def test_marks_of_another_size_belong_to_another_scheme() -> None:
    small = [_mark(f"{n}", 1200 + 50 * n, 700, 0, across=False, radius=6.8) for n in range(1, 4)]
    grid = _locate([*_grid(0, "7", 300), *small])
    assert isinstance(grid, RayGrid)
    assert grid.labels == {"7/1", "7/2", "7/3", "7/4", "7/А", "7/Б", "7/В"} and not grid.loose


def test_same_label_at_two_places_is_refused() -> None:
    again = _mark("7/2", 1200, 100, 0, across=False)
    grid = _locate([*_grid(0, "7", 300), again])
    assert isinstance(grid, Refusal) and grid.reason == "mark_repeated"


def test_label_in_two_directions_is_refused() -> None:
    again = _mark("7/2", 300, 900, 0, across=True)
    grid = _locate([*_grid(0, "7", 300), again])
    assert isinstance(grid, Refusal) and grid.reason == "mark_two_directions"
