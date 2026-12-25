"""Вторая, наклонная сетка корпуса: узлы, наклон и отказы. Только синтетика."""

import math
from collections.abc import Sequence

import pytest

from cad_monolith.axis_markers import Bubble
from cad_monolith.second_grid import Lines, Segment, nodes

R = 11.0
TILT = 7.0


def _mark(
    x: float, y: float, deg: float, length: float = 200, start: float = R
) -> tuple[Bubble, list[Segment]]:
    """Марка и её осевая: штрихи 40 через 10 от обода."""
    ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    dashes = [
        ((x + a * ux, y + a * uy), (x + (a + 40) * ux, y + (a + 40) * uy))
        for a in (start + 50 * i for i in range(int(length // 50)))
    ]
    return Bubble(x, y, R), dashes


def _grid(tilt: float = TILT) -> list[tuple[str, tuple[Bubble, list[Segment]]]]:
    digits = [(f'9/{n}"', _mark(300 + 100 * n, 1000, tilt - 90)) for n in range(1, 5)]
    letters = [(f'9/{ch}"', _mark(200, 900 - 150 * i, tilt)) for i, ch in enumerate("АБВ")]
    return digits + letters


def _nodes(
    items: Sequence[tuple[str, tuple[Bubble, list[Segment]]]],
) -> tuple[list[tuple[float, float]], float] | None:
    marks: dict[str, list[Bubble]] = {}
    lines: list[Segment] = []
    for label, (ring, dashes) in items:
        marks.setdefault(label, []).append(ring)
        lines += dashes
    return nodes(marks, "9/", Lines(lines))


def test_nodes_and_tilt_of_the_second_grid() -> None:
    found = _nodes(_grid())
    assert found is not None
    points, tilt = found
    assert len(points) == 12 and tilt == pytest.approx(TILT)
    # Узел 1″×А″: луч из (400, 1000) вверх и луч из (200, 900) вправо под 7°.
    t = math.tan(math.radians(TILT))
    x = (400 + (1000 - 900 + 200 * t) * t) / (1 + t * t)
    assert min(math.dist(q, (x, 900 + (x - 200) * t)) for q in points) < 0.01


def test_section_marks_and_other_buildings_do_not_count() -> None:
    section = ('9/А"', _mark(900, 1500, -90))
    other = ('8/1"', _mark(1500, 1000, 30))
    plain = ("9/1", _mark(400, 1100, -90))
    assert _nodes([*_grid(), section, other, plain]) == _nodes(_grid())


@pytest.mark.parametrize("extra", [
    ('9/5"', _mark(800, 1000, -60)),  # третье направление
    ('9/Г"', _mark(200, 450, TILT - 90)),  # буква вдоль цифровых осей
])
def test_ambiguous_direction_is_refused(extra: tuple[str, tuple[Bubble, list[Segment]]]) -> None:
    assert _nodes([*_grid(), extra]) is None


def test_straight_or_short_lines_give_nothing() -> None:
    assert _nodes(_grid(0)) is None
    assert _nodes([(label, (ring, lines[:1])) for label, (ring, lines) in _grid()]) is None
    assert _nodes(_grid()[:2] + _grid()[4:]) is None
    late = [(label, (ring, lines[1:])) for label, (ring, lines) in _grid()]
    assert _nodes(late) is None
