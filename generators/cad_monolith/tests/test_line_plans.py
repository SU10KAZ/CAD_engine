from itertools import pairwise

from shapely.geometry import LineString, box

from cad_monolith.line_plans import stable_outline


def test_outline_requires_closed_linework_and_vertical_support() -> None:
    window = box(0, 0, 1200, 1200)
    shell = box(120, 120, 1080, 1080)
    edge = [(LineString([a, b]), 1.0) for a, b in pairwise(shell.exterior.coords)]
    wall = box(200, 200, 220, 280)
    shape, rescued = stable_outline(edge, window, wall, round_pens=True)
    assert shape is not None and shape.symmetric_difference(shell).area < 1e-6 and not rescued
    assert stable_outline(edge[:-1], window, wall, round_pens=True)[0] is None
    outside = box(0, 0, 50, 50)
    assert stable_outline(edge, window, outside, round_pens=True)[0] is None
