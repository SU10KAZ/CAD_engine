import math
from itertools import pairwise

from cad_monolith.axis_markers import Bubble
from cad_monolith.params import load_params
from cad_monolith.prefix_grid import closed_ring, isolate_prefix, prefix_grid


def test_closed_ring_requires_all_chords() -> None:
    points = [(math.cos(i*math.pi/12), math.sin(i*math.pi/12)) for i in range(24)]
    segments = list(pairwise(points+points[:1]))
    center = Bubble(0, 0, 1)
    assert closed_ring(center, reversed(segments))
    assert not closed_ring(center, segments[:-1])
    assert not closed_ring(center, [*segments, (points[0], points[2])])


def test_prefix_preserves_labels_and_rejects_competing_views() -> None:
    p = load_params()
    marks = {f"8/{n}": [Bubble(20, 500-n*80, 10)] for n in range(1, 5)}
    marks.update({f"8/{ch}": [Bubble(400-i*90, 550, 10)] for i, ch in enumerate("АБВГ")})
    grid = prefix_grid(marks, p)
    assert grid and grid.rotation_deg == 90
    assert grid.letter_label("Б") == "8/Б" and grid.digit_label(3) == "8/3"
    assert prefix_grid(marks | {"7"+k[1:]: v for k, v in marks.items()}, p) is None
    marks["8/1"].append(Bubble(900, 420, 10))
    assert prefix_grid(marks, p) is None
    isolated = isolate_prefix(marks, p)
    assert isolated and isolated[1]["8/1"] == [Bubble(20, 420, 10)]
    marks["8/1"].append(Bubble(240, 300, 10))
    assert isolate_prefix(marks, p) is None
