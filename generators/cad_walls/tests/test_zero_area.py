"""Остаток нулевой площади не должен прерывать разбор корректной стены."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from cad_walls import constructions
from cad_walls.cat import Blockers, RawPiece
from cad_walls.fill import Fill
from cad_walls.params import Params, load_params


def test_collinear_triangle_preserves_masonry(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = Polygon([(0, 0), (3000, 0), (3000, 100), (100, 100), (100, 2000), (0, 2000)])
    fill = Fill({"masonry": [plan], "monolith": []})
    params = load_params(None)
    layers = {"masonry": {}, "monolith": {}}
    expected = constructions.build_constructions(fill, layers, params)
    assert expected
    original = constructions.decompose
    zero = RawPiece(Polygon([(0, 0), (50, 0), (100, 0)]), [], [])

    def with_remainder(
        poly: Polygon, nominals: tuple[float, ...], tol: float, p: Params, blockers: Blockers | None
    ) -> list[RawPiece]:
        return [zero, *original(poly, nominals, tol, p, blockers)]

    monkeypatch.setattr(constructions, "decompose", with_remainder)
    actual = constructions.build_constructions(fill, layers, params)
    assert actual == expected
