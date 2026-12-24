from itertools import pairwise

import pytest
from shapely import union_all
from shapely.geometry import LineString, box
from shapely.ops import polygonize

from cad_monolith.stroke_contacts import longest_gap, peel_outline, round_contacts


def test_contact_closes_corner_without_moving_walls() -> None:
    lines = [LineString([a,b]) for a,b in (
        ((0,0),(10,0)), ((10,.12),(10,10)), ((10,10),(0,10)), ((0,10),(0,0)),
    )]
    strokes = [(g,.84) for g in lines]
    assert not round_contacts(strokes,.1)
    link, = round_contacts(strokes,.25)
    assert link.length == pytest.approx(.12)
    shell, = polygonize(union_all([*lines,link]))
    assert shell.area == pytest.approx(100.)
    assert round_contacts(strokes[::-1],.25)[0].equals(link)


def test_no_bridge_between_parallel_edges_or_across_open_gap() -> None:
    base = LineString([(0,0),(10,0)])
    for other in ([(0,.2),(10,.2)], [(10.5,0),(15,0)], [(4,-1),(4,1)]):
        assert not round_contacts([(base,1.2),(LineString(other),.8)],.5)
    with pytest.raises(ValueError):
        round_contacts([(base,float("nan"))],.5)
    with pytest.raises(ValueError):
        round_contacts([],1.1)


def test_peel_removes_medium_pen_annex_but_keeps_broken_edge() -> None:
    def path(*pts: tuple[float, float]) -> list[LineString]:
        return [LineString(p) for p in pairwise(pts)]

    thick = path((100, 0), (0, 0), (0, 100), (100, 100)) + path((100, 0), (100, 48))
    thick += path((100, 52), (100, 100))
    medium = path((100, 0), (100, 100)) + path((0, 20), (-30, 20), (-30, 80), (0, 80))
    ink = union_all(thick).buffer(1)
    cover = peel_outline(thick + medium, ink, .12)
    assert cover.symmetric_difference(box(0, 0, 100, 100)).area < 10
    assert longest_gap(cover, ink) == pytest.approx(2, abs=.1)
    assert peel_outline(thick[:2], ink, .12).is_empty
