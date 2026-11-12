"""Слияние v12: этаж из заголовка, дерево коридорных путей, число пересечений, сводки candidate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cad_mep.aptvent import as_tree
from cad_mep.elevations import Title, _observed_floor_no
from cad_mep.topology import crossing_count
from tests import synth
from tests.test_generator import FOLDER, _run


def _title(page: int, floors: tuple[int, ...], marks: tuple[int, ...], cx: float) -> Title:
    return Title(page, "План", floors, marks, None, None, cx, 0.0)


def test_floor_no_from_single_title() -> None:
    titles = [_title(3, (14,), (46000,), 100.0), _title(4, (15,), (49000,), 100.0)]
    assert _observed_floor_no(titles, 3, (0.0, 0.0)) == 14


def test_floor_no_ambiguous_is_none() -> None:
    assert _observed_floor_no([_title(3, (2, 3), (4000, 7000), 0.0)], 3, (0.0, 0.0)) is None
    assert _observed_floor_no([_title(3, (14,), (46000,), 0.0)], 5, (0.0, 0.0)) is None


def test_as_tree_gives_single_parent_per_node() -> None:
    # два пути к разным целям идут через узел 2 разными рядами (1 и 5)
    paths = [[0, 1, 2, 3], [0, 5, 2, 4]]
    parent: dict[int, int] = {}
    for path in as_tree(paths):
        assert path[0] == 0
        for a, b in zip(path, path[1:], strict=False):
            assert parent.setdefault(b, a) == a
    assert len(as_tree(paths)) == 2


def test_crossing_count() -> None:
    cross = [[(0.0, 0.0), (100.0, 0.0)], [(50.0, -50.0), (50.0, 50.0)]]
    tee = [[(0.0, 0.0), (100.0, 0.0)], [(50.0, 0.0), (50.0, 50.0)]]
    assert crossing_count(cross, 5.0) == 1
    assert crossing_count(tee, 5.0) == 0


@pytest.fixture(scope="module")
def candidate(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    tmp = tmp_path_factory.mktemp("tail")
    files = synth.write_inputs(synth.build_floor(niche=True, fixtures=True), tmp / "in")
    proc = _run(files, tmp / "out")
    assert proc.returncode == 0, proc.stderr
    path = tmp / "out" / "views" / FOLDER / "candidate.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_candidate_fixtures_summary(candidate: dict[str, object]) -> None:
    per_apt = candidate["fixtures_per_apt"]
    totals = candidate["fixtures_totals"]
    assert isinstance(per_apt, dict) and isinstance(totals, dict)
    assert totals and sum(totals.values()) == sum(sum(v.values()) for v in per_apt.values())


def test_candidate_layer_rows_keep_old_keys(candidate: dict[str, object]) -> None:
    routes = candidate["routes"]
    assert isinstance(routes, dict)
    for row in routes["by_layer"].values():
        assert {"plan_m", "len3d_m", "polylines"} <= set(row)


def test_candidate_layer_dims_are_separate(candidate: dict[str, object]) -> None:
    routes = candidate["routes"]
    assert isinstance(routes, dict) and isinstance(routes["by_layer_dims"], dict)
    assert set(routes["by_layer_dims"]) <= set(routes["by_layer"])
