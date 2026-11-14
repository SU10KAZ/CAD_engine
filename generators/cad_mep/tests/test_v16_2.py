"""cad_mep.v16.2: шахты лифтов закрыты для трасс, полосы веток коробов, фреон не сквозь короб."""

from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np

from cad_mep import ductlanes, lifts
from cad_mep.aircond import _cut_uturns
from cad_mep.labels import Word, parse_plan
from cad_mep.params import load_params
from cad_mep.result import Line3D
from cad_mep.treeoff import offset_tree

if TYPE_CHECKING:
    from cad_mep.systems import Planner

STEP = 25.0


def _word(text: str, x: float, y: float) -> Word:
    return Word(text, x - 100, y - 100, x + 100, y + 100, (0.0, 0.0, 0.0, 0.0))


def _cells(lab: np.ndarray, x0: float, y0: float, x1: float, y1: float, value: int) -> None:
    lab[int(y0 // STEP) : int(y1 // STEP), int(x0 // STEP) : int(x1 // STEP)] = value


def _hall_with_lift(neck_mm: float) -> np.ndarray:
    """Холл 3×4 м и шахта 2,2×2,2 м за стеной 200 мм с проёмом шириной neck_mm (без двери)."""
    lab = np.zeros((240, 320), dtype=np.int32)
    _cells(lab, 500, 500, 3500, 4500, 1)  # холл
    _cells(lab, 3700, 1400, 5900, 3600, 1)  # шахта лифта
    mid = 2500.0
    _cells(lab, 3500, mid - neck_mm / 2, 3700, mid + neck_mm / 2, 1)  # проём в стене
    return lab


def test_lift_shaft_merged_with_hall_is_carved_out() -> None:
    p = load_params(None)
    lab = _hall_with_lift(1100.0)
    mask, found, misses = lifts.carve(lab, {1}, [_word("Л5", 4800, 2500)], STEP, p)
    assert not misses and [lf.label for lf in found] == ["Л5"]
    assert 4.0 <= found[0].area_m2 <= 5.4  # шахта 4,84 м² и полпроёма
    xs = np.nonzero(mask)[1]
    assert xs.min() * STEP >= 3500 - STEP  # холл не задет: граница — в проёме
    hall = mask[int(500 // STEP) : int(4500 // STEP), int(500 // STEP) : int(3450 // STEP)]
    assert not hall.any()


def test_lift_label_outside_mop_changes_nothing() -> None:
    p = load_params(None)
    lab = _hall_with_lift(1100.0)
    mask, found, misses = lifts.carve(lab, set(), [_word("Л5", 4800, 2500)], STEP, p)
    assert not mask.any() and not found and not misses


def test_lift_without_neck_is_reported() -> None:
    p = load_params(None)
    lab = np.zeros((240, 320), dtype=np.int32)
    _cells(lab, 500, 500, 7000, 5500, 1)  # одно большое помещение: шахту не отделить
    mask, found, misses = lifts.carve(lab, {1}, [_word("Л7", 4800, 2500)], STEP, p)
    assert not mask.any() and not found
    assert [m.label for m in misses] == ["Л7"]


def test_lift_words_are_not_room_or_shaft_marks() -> None:
    p = load_params(None)
    labels = parse_plan([_word("Л5", 0, 0), _word("ОВ", 500, 0), _word("Л", 900, 0)], p)
    assert [w.text for w in labels.lifts] == ["Л5"]
    assert [s.word.text for s in labels.shafts] == ["ОВ"]


def test_offset_tree_per_chain_keeps_tee_docked() -> None:
    root = (0.0, 0.0)
    chains = [[(0.0, 0.0), (5000.0, 0.0)], [(5000.0, 0.0), (5000.0, 3000.0)]]
    out = offset_tree(chains, root, 200.0, False, {1: 500.0})
    spine, branch = out
    assert all(abs(y - 200.0) < 1e-6 for _, y in spine[1:])  # магистраль на своей полосе
    assert abs(branch[0][0] - 4500.0) < 1e-6  # ветка на своей полосе (влево от хода +Y)
    assert spine[-1] == branch[0]  # тройник без разрыва
    for ch in out:
        for a, b in pairwise(ch):
            assert abs(a[0] - b[0]) < 1e-6 or abs(a[1] - b[1]) < 1e-6


def test_dense_lane_candidates_cover_corridor() -> None:
    pl = cast("Planner", SimpleNamespace(p=load_params(None)))
    offs = ductlanes.candidates(pl, -550.0, 300.0)
    assert offs[0] == -550.0
    for v in (-1200.0, -650.0, 0.0, 450.0, 1200.0):
        assert any(abs(o - v) < 1e-6 for o in offs)


def test_cut_uturns_removes_spur_and_keeps_ends() -> None:
    pts = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 400.0), (600.0, 400.0), (600.0, 2000.0)]
    out = _cut_uturns(pts, 1500.0)
    assert out[0] == pts[0] and out[-1] == pts[-1]
    assert max(x for x, _ in out) == 600.0  # отросток до x=1000 срезан
    for a, b in pairwise(out):
        assert abs(a[0] - b[0]) < 1e-6 or abs(a[1] - b[1]) < 1e-6
    wide = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 2000.0), (600.0, 2000.0), (600.0, 3000.0)]
    assert _cut_uturns(wide, 1500.0) == wide  # широкий «П» — не отросток


def _planner(lines: list[Line3D]) -> Planner:
    return cast("Planner", SimpleNamespace(p=load_params(None), res=SimpleNamespace(lines=lines)))


def test_freon_passes_under_duct_not_through_it() -> None:
    duct = Line3D("M-OV-VZH", [(0.0, 1000.0, 2850.0), (5000.0, 1000.0, 2850.0)])
    fr = Line3D("M-KV-FR", [(2500.0, 0.0, 2875.0), (2500.0, 2000.0, 2875.0)], 1)
    pl = _planner([duct, fr])
    assert ductlanes.pipes_under_ducts(pl, [fr], 30.0) == 1
    low = min(z for _, _, z in fr.pts)
    lo_duct = 2850.0 - 100.0  # короб 300×200 без изоляции
    assert low <= lo_duct - 30.0 - 6.0  # верх трубы ниже низа короба на зазор
    under = [y for _, y, z in fr.pts if abs(z - low) < 1e-6]
    assert min(under) <= 1000.0 - 150.0 - 30.0 and max(under) >= 1000.0 + 150.0 + 30.0
    assert fr.pts[0] == (2500.0, 0.0, 2875.0) and fr.pts[-1] == (2500.0, 2000.0, 2875.0)


def test_freon_dip_also_clears_lowered_duct() -> None:
    duct = Line3D("M-OV-VZH", [(0.0, 1000.0, 2850.0), (5000.0, 1000.0, 2850.0)])
    dipped = Line3D("M-PD-DP", [(2300.0, 1050.0, 2600.0), (2700.0, 1050.0, 2600.0)])
    fr = Line3D("M-KV-FR", [(2500.0, 0.0, 2875.0), (2500.0, 2000.0, 2875.0)], 1)
    pl = _planner([duct, dipped, fr])
    ductlanes.pipes_under_ducts(pl, [fr], 30.0)
    assert min(z for _, _, z in fr.pts) <= 2600.0 - 100.0 - 30.0  # ниже и утки ДП
