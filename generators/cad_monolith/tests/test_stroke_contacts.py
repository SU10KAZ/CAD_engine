import pytest
from shapely import union_all
from shapely.geometry import LineString
from shapely.ops import polygonize

from cad_monolith.stroke_contacts import round_contacts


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
