import pytest
from shapely.geometry import box

from cad_monolith.opening_marks import Stroke, shaft_marks, stair_runs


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
    assert not shaft_marks(symbol + frame, walls, 5)
    assert len(shaft_marks(symbol + frame, walls, 5, min_side_mm=250)) == 1
    with pytest.raises(ValueError):
        shaft_marks(symbol, walls, float("nan"))


def test_stair_run_not_connected_across_landing_or_duplicate_lines() -> None:
    steps: list[Stroke] = [((0, i*10), (40, i*10), .5) for i in range(16) if i not in (7, 8)]
    runs = stair_runs(steps + steps, 30)
    assert [r.bounds for r in runs] == [(0, 0, 40, 60), (0, 90, 40, 150)]
    assert not stair_runs(steps, 50)
    assert not stair_runs(steps[:4]*4, 30)
