"""v16.4.2: привязка PDF -> DXF при ложном пике голосования с тем же числом голосов."""

from __future__ import annotations

import numpy as np

from cad_mep import frame as frame_mod
from cad_mep.params import load_params

SCALE = 50.0  # мм на пункт
TRUE_OX, TRUE_OY = 300.0, 500.0
DECOY_OX = 100.0  # левее верного: при равенстве голосов прежний выбор брал его


def _dxf_points() -> np.ndarray:
    rng = np.random.default_rng(7)
    pts: np.ndarray = np.round(rng.uniform(0.0, 20000.0, size=(400, 2)), 1)
    return pts


def _to_pt(pts: np.ndarray, ox: float, oy: float) -> np.ndarray:
    return np.stack([ox + pts[:, 0] / SCALE, oy - pts[:, 1] / SCALE], axis=1)


def test_false_peak_with_equal_votes_is_rejected() -> None:
    """Повторяющаяся графика совпала со всеми точками голосования: верный пик выбирается проверкой."""
    params = load_params(None)
    dxf = _dxf_points()
    samples = frame_mod._pick(dxf, params.count("tie_vote_samples"))
    verts = np.concatenate([_to_pt(dxf, TRUE_OX, TRUE_OY), _to_pt(samples, DECOY_OX, TRUE_OY)])

    frame, stats = frame_mod.find_frame(verts, dxf, SCALE, params)

    assert abs(frame.ox - TRUE_OX) < 0.01
    assert abs(frame.oy - TRUE_OY) < 0.01
    assert stats.share_under_limit >= params.num("tie_min_share")
    assert stats.err_median_mm <= params.num("tie_median_max_mm")


def test_single_peak_unchanged() -> None:
    params = load_params(None)
    dxf = _dxf_points()
    frame, stats = frame_mod.find_frame(_to_pt(dxf, TRUE_OX, TRUE_OY), dxf, SCALE, params)
    assert abs(frame.ox - TRUE_OX) < 0.01
    assert stats.err_median_mm < 1.0
