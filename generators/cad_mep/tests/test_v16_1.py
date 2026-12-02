"""cad_mep.v16.1: масштаб вида из scale.json листа с автомасштабом движка (ADR-0045 Quantor)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cad_mep.errors import MepError
from cad_mep.plan import read_scale, read_scale_source

FITTED = 70.55804856496681


def _scale(tmp_path: Path, data: dict[str, object]) -> Path:
    path = tmp_path / "scale.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_operator_scale_wins_over_fitted(tmp_path: Path) -> None:
    path = _scale(
        tmp_path,
        {
            "source": "operator_calibration",
            "status": "passed",
            "mm_per_pdf_point_fitted": 105.83,
            "scale_used_for_geometry": 105.79,
        },
    )
    assert read_scale_source(path) == (105.79, "scale_used_for_geometry")


def test_dimension_chain_scale_is_used_when_checks_passed(tmp_path: Path) -> None:
    path = _scale(
        tmp_path,
        {
            "source": "dimension_chains",
            "status": "dimension_checks_passed",
            "mm_per_pdf_point_fitted": FITTED,
        },
    )
    assert read_scale_source(path) == (FITTED, "mm_per_pdf_point_fitted")
    assert read_scale(path) == FITTED


def test_fitted_scale_of_the_axis_grid_is_accepted(tmp_path: Path) -> None:
    path = _scale(
        tmp_path,
        {
            "source": "axis_grid",
            "status": "dimension_checks_passed",
            "mm_per_pdf_point_fitted": FITTED,
        },
    )
    assert read_scale_source(path) == (FITTED, "mm_per_pdf_point_fitted")


PASSED = {"source": "dimension_chains", "status": "dimension_checks_passed"}


@pytest.mark.parametrize(
    "data",
    [
        # проверки размеров не прошли: масштаб цепочек геометрию не строил
        {**PASSED, "status": "needs_review", "mm_per_pdf_point_fitted": FITTED},
        {
            **PASSED,
            "source": "axis_grid",
            "status": "needs_review",
            "mm_per_pdf_point_fitted": FITTED,
        },
        # другой источник без scale_used_for_geometry
        {**PASSED, "source": "printed_scale_only", "mm_per_pdf_point_fitted": FITTED},
        # нет числа или оно не положительное
        dict(PASSED),
        {**PASSED, "mm_per_pdf_point_fitted": 0},
        {**PASSED, "mm_per_pdf_point_fitted": True},
        {"scale_used_for_geometry": -1.0},
    ],
)
def test_no_fallback_outside_confirmed_dimension_chains(
    tmp_path: Path, data: dict[str, object]
) -> None:
    with pytest.raises(MepError) as caught:
        read_scale(_scale(tmp_path, data))
    assert caught.value.code == "scale_invalid"
