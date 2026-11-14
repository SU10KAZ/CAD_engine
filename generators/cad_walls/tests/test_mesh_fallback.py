"""Сбой триангуляции куска заливки (GEOS) не роняет лист: повтор по сетке или пропуск.

АР1.2 л.6 ЖК Знаки: «IllegalStateException: Unable to find a convex corner» в
`constrained_delaunay_triangles` ронял расчёт конструкций всего листа.
"""

from __future__ import annotations

import pytest
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls.constructions import build_constructions
from cad_walls.errors import Issue
from cad_walls.fill import Fill
from cad_walls.params import load_params

REAL = shapely.constrained_delaunay_triangles
P = load_params(None)


def _corner() -> Polygon:
    """Г-образный кусок кладки 250 мм: идёт через триангуляцию, а не как прямоугольник."""
    geom = box(0, 0, 4000, 250).union(box(0, 0, 250, 4000))
    assert isinstance(geom, Polygon)
    return geom


def _build(poly: Polygon) -> tuple[float, list[Issue]]:
    issues: list[Issue] = []
    fill = Fill({"masonry": [poly], "monolith": []})
    cons = build_constructions(fill, {"masonry": {}, "monolith": {}}, P, issues)
    return sum(c.polygon.area for c in cons), issues


def test_retry_on_grid_after_geos_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def flaky(geometry: BaseGeometry) -> BaseGeometry:
        calls.append(1)
        if len(calls) == 1:
            raise GEOSException("IllegalStateException: Unable to find a convex corner")
        return REAL(geometry)

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", flaky)
    poly = _corner()
    area, issues = _build(poly)
    assert len(calls) == 2
    assert area == pytest.approx(poly.area, rel=1e-3)
    assert issues == []


def test_piece_skipped_with_warning_when_retry_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(geometry: BaseGeometry) -> BaseGeometry:
        raise GEOSException("IllegalStateException: Unable to find a convex corner")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", broken)
    area, issues = _build(_corner())
    assert area == 0
    assert [i.code for i in issues] == ["fill_not_triangulated"]
    assert "convex corner" in issues[0].message
