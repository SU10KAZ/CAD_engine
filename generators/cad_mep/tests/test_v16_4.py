"""cad_mep.v16.4: короба, легшие друг на друга вдоль, уходят на нижний ярус; утка через тройник."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from shapely.geometry import Point

from cad_mep import ductlanes
from cad_mep.params import load_params
from cad_mep.result import Line3D

if TYPE_CHECKING:
    from cad_mep.systems import Planner

Z = 2850.0


def _planner(lines: list[Line3D]) -> tuple[Planner, list[str]]:
    said: list[str] = []
    pl = SimpleNamespace(
        p=load_params(None),
        res=SimpleNamespace(lines=lines),
        issue=lambda code, _text, *_a: said.append(code),
    )
    return cast("Planner", pl), said


def _drop(pl: Planner) -> float:
    return pl.p.num("vent_duct_h_mm") + pl.p.num("vent_tier_gap_mm")


def test_side_by_side_span() -> None:
    p, q = (0.0, 0.0, Z), (3000.0, 0.0, Z)
    assert ductlanes._side_by_side(p, q, (1000.0, 150.0, Z), (5000.0, 150.0, Z), 250.0) == (
        1000.0,
        3000.0,
    )
    # полосы не перекрываются поперёк, участки не параллельны
    assert ductlanes._side_by_side(p, q, (1000.0, 300.0, Z), (5000.0, 300.0, Z), 250.0) is None
    assert ductlanes._side_by_side(p, q, (1000.0, -500.0, Z), (1000.0, 500.0, Z), 250.0) is None
    # обратное направление p→q: отрезок от p
    back = ductlanes._side_by_side(q, p, (1000.0, 150.0, Z), (5000.0, 150.0, Z), 250.0)
    assert back == (0.0, 2000.0)


def test_junior_duct_goes_to_lower_tier_along_overlap() -> None:
    vzh = Line3D("M-OV-VZH", [(0.0, 0.0, Z), (6000.0, 0.0, Z)], net="a")
    mo = Line3D("M-OV-MO", [(2000.0, 150.0, Z), (9000.0, 150.0, Z)], net="b")
    pl, said = _planner([vzh, mo])
    assert ductlanes.tier_side_by_side(pl) == 1
    assert vzh.pts == [(0.0, 0.0, Z), (6000.0, 0.0, Z)]  # старшая система на месте
    low = Z - _drop(pl)
    gap = pl.p.num("vent_lane_gap_mm")
    assert mo.pts[0] == (2000.0, 150.0, Z) and mo.pts[-1] == (9000.0, 150.0, Z)
    under = [p for p in mo.pts if abs(p[2] - low) < 1e-6]
    assert [p[0] for p in under] == [2000.0, 6000.0 + gap]
    assert said == ["vent_duct_tier"]


def test_tee_of_one_net_is_not_a_tier() -> None:
    trunk = Line3D("M-OV-MO", [(0.0, 0.0, Z), (6000.0, 0.0, Z)], net="a")
    branch = Line3D("M-OV-MO", [(3000.0, 0.0, Z), (3150.0, 0.0, Z), (3150.0, 2000.0, Z)], net="a")
    pl, said = _planner([trunk, branch])
    assert ductlanes.tier_side_by_side(pl) == 0
    assert said == []


def test_crossing_through_tee_of_other_system_dips() -> None:
    left = Line3D("M-OV-VZH", [(0.0, 0.0, Z), (3000.0, 0.0, Z)], net="a")
    right = Line3D("M-OV-VZH", [(3000.0, 0.0, Z), (6000.0, 0.0, Z)], net="a")
    mo = Line3D("M-OV-MO", [(3000.0, -1000.0, Z), (3000.0, 1000.0, Z)], net="b")
    pl, _said = _planner([left, right, mo])
    assert ductlanes.dip_crossings(pl) >= 1
    assert min(p[2] for p in mo.pts) == Z - _drop(pl)
    assert {p[2] for p in left.pts + right.pts} == {Z}


def test_shared_corner_of_two_systems_dips() -> None:
    """v16.4.1: короба VZH и MO поворачивают в одной точке — общий угол тоже пересечение."""
    vzh = Line3D("M-OV-VZH", [(0.0, 0.0, Z), (3000.0, 0.0, Z), (3000.0, 3000.0, Z)], net="a")
    mo = Line3D("M-OV-MO", [(3000.0, -3000.0, Z), (3000.0, 0.0, Z), (6000.0, 0.0, Z)], net="b")
    pl, _said = _planner([vzh, mo])
    assert ductlanes.dip_crossings(pl) >= 1
    assert min(p[2] for p in mo.pts) == Z - _drop(pl)
    assert {p[2] for p in vzh.pts} == {Z}


def test_duct_boxes_cover_corner_and_vertical_leg() -> None:
    """v16.4.3: угол поворота короба и вертикаль утки заняты — фреон их обходит."""
    duct = Line3D(
        "M-OV-MO",
        [(0.0, 0.0, Z), (3000.0, 0.0, Z), (3000.0, 0.0, Z - 250.0), (3000.0, 3000.0, Z - 250.0)],
        net="a",
    )
    pl, _said = _planner([duct])
    boxes = ductlanes.duct_boxes(pl)
    corner = Point(3080.0, -80.0)  # внешний квадрат угла: с плоскими концами был свободен
    assert any(poly.contains(corner) and lo < Z < hi for poly, lo, hi in boxes)
    mid = Z - 125.0  # между ярусами — вертикальный участок короба
    assert any(poly.contains(Point(3000.0, 0.0)) and lo < mid < hi for poly, lo, hi in boxes)
