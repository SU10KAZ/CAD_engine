from dataclasses import replace

import pytest

from cad_monolith.grid_alignment import View, align
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo

SCALE = ScaleInfo(STATUS_CONFIRMED, 10.0, "axis_grid", "dimension_checks_passed", None)
REF = View("3", {"1/3": 50, "2/3": 120, "3/3": 180},
           {"А/3": 240, "Б/3": 180, "В/3": 150, "Г/3": 90}, 0, 0, (300, 400), SCALE)


@pytest.mark.parametrize(("rotation", "size", "node"), [
    (0, (250, 300), (120, 170)), (90, (300, 250), (130, 120)),
    (180, (250, 300), (130, 130)), (270, (300, 250), (170, 130)),
])
def test_maps_same_intersection_after_display_rotation(
    rotation: int, size: tuple[int, int], node: tuple[int, int],
) -> None:
    other = View("3", {"1/3": 205, "2/3": 170, "3/3": 140},
                 {"Б/3": 120, "В/3": 105, "Г/3": 75}, 90, rotation, size,
                 replace(SCALE, mm_per_pt=20))
    result = align(REF, other)
    a, b, c, d, e, f = result.display_matrix
    x, y = node
    assert (a*x + c*y + e, b*x + d*y + f) == pytest.approx((120, 180))
    assert result.missing == ("А/3",)
    assert result.max_node_mm == 0
    assert align(other, REF).extra == ("А/3",)


def test_outlier_not_hidden_by_refitting_scale() -> None:
    other = replace(REF, digits={**REF.digits, "3/3": 190})
    result = align(REF, other)
    assert result.display_matrix == pytest.approx((1, 0, 0, 1, 0, 0))
    assert result.max_node_mm == 100
    assert result.spans_mm["2/3…3/3"] == 100
    assert result.max_span_relative == pytest.approx(1/6)


@pytest.mark.parametrize(("other", "reason"), [
    (replace(REF, building="4"), "wrong_building"),
    (replace(REF, scale=replace(SCALE, source="printed")), "unconfirmed_scale"),
    (replace(REF, scale=replace(SCALE, mm_per_pt=None)), "unconfirmed_scale"),
    (replace(REF, scale=replace(SCALE, mm_per_pt=float("nan"))), "unconfirmed_scale"),
    (replace(REF, digits={"1/3": 110, "2/3": 50, "3/3": 120}), "nonmonotone"),
    (replace(REF, digits={"1/3": 180, "2/3": 120, "3/3": 50}), "reflection"),
    (replace(REF, digits={"1/3": 50, "2/3": 120, "4/3": 220}), "insufficient_common"),
])
def test_unsuitable_inputs(other: View, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        align(REF, other)
