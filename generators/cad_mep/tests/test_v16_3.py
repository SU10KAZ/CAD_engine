"""cad_mep.v16.3: ветки дерева вентиляции не идут рядом, полоса не ложится на свои ветки."""

from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np

from cad_mep import ductlanes
from cad_mep.aptvent import grow_paths
from cad_mep.params import load_params
from cad_mep.route import DIRS, RouteGrid

if TYPE_CHECKING:
    from cad_mep.systems import Planner

STEP = 50.0


def _grid(ny: int, nx: int, cheap_row: int) -> RouteGrid:
    """Открытая сетка ny×nx; ряд cheap_row дешевле (ось коридора), остальные — с надбавкой."""
    pas = np.ones((ny, nx), dtype=np.bool_)
    idx = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
    ys, xs = np.nonzero(pas)
    xy = np.c_[(xs + 0.5) * STEP, (ys + 0.5) * STEP]
    padded = -np.ones((ny + 2, nx + 2), dtype=np.int64)
    padded[1:-1, 1:-1] = idx
    nbr = [padded[ys + 1 + dy, xs + 1 + dx].tolist() for dy, dx in DIRS]
    weight = np.where(ys == cheap_row, 1.0, 1.6).tolist()
    return RouteGrid(
        STEP,
        pas,
        np.zeros((ny, nx)),
        idx,
        xy,
        np.zeros((ny, nx), dtype=np.int32),
        pas.copy(),
        nbr,
        weight,
        100.0,
    )


def test_grown_paths_form_one_tree() -> None:
    rg = _grid(30, 90, cheap_row=12)
    pl = cast("Planner", SimpleNamespace(rg=rg, p=load_params(None)))
    root = int(rg.idx[12, 0])
    goals = [int(rg.idx[3, 40]), int(rg.idx[3, 44]), int(rg.idx[20, 70])]
    paths = grow_paths(pl, root, goals, {}, 300.0)
    assert sorted(p[-1] for p in paths) == sorted(goals)
    parent: dict[int, int] = {}
    for p in paths:
        assert p[0] == root
        for a, b in pairwise(p):
            assert parent.setdefault(b, a) == a  # у каждого узла один родитель
    assert not any(g in parent.values() for g in goals)  # цели — листья


def test_self_overlap_counts_parallel_branch_not_tee() -> None:
    trunk = [(0.0, 0.0), (4000.0, 0.0)]
    tee = [(2000.0, 0.0), (2000.0, 1000.0)]
    alongside = [(1000.0, 50.0), (3000.0, 50.0)]
    assert ductlanes._self_overlap_mm2([trunk, tee], 300.0) == 0.0
    assert abs(ductlanes._self_overlap_mm2([trunk, alongside], 300.0) - 2000.0 * 250.0) < 1.0


def test_lane_offset_keeps_branch_off_own_trunk() -> None:
    """Смещение магистрали на линию, где кончается ветка, клало ветку вдоль магистрали."""
    pas = np.ones((200, 200), dtype=np.bool_)
    pl = cast(
        "Planner",
        SimpleNamespace(
            p=load_params(None),
            rg=SimpleNamespace(pas=pas, step=STEP),
            res=SimpleNamespace(lines=[]),
        ),
    )
    root = (1000.0, 2000.0)
    chains = [[root, (5000.0, 2000.0)], [(3000.0, 2000.0), (3000.0, 1700.0)]]
    off = ductlanes.best_offset(pl, chains, root, 300.0, 2850.0, [-300.0, 0.0, 300.0], -300.0)
    assert off is not None and off != -300.0
