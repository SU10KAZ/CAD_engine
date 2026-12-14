import pytest

from cad_monolith.plan_evidence import Line
from cad_monolith.section_review import (
    SectionBand,
    check_interval,
    drop_depth,
    hollow_profile,
    register_detail,
)


def test_registration_rejects_scaled_or_partial_detail() -> None:
    reference = dict(zip("123ABC", (10, 40, 100, 25, 55, 90), strict=True))
    vertical = set("123")
    detail = {k: v+(75 if k in vertical else -10) for k, v in reference.items()}
    fit = register_detail(reference, detail, vertical, .1)
    assert (fit.dx, fit.dy) == (75, -10)
    with pytest.raises(ValueError, match="grid_mismatch"):
        register_detail(reference, {k: v*1.03 for k, v in detail.items()}, vertical, .1)
    del detail["B"]
    with pytest.raises(ValueError, match="incomplete_grid"):
        register_detail(reference, detail, vertical, .1)


def test_drop_needs_local_dimensions_and_no_competing_depth() -> None:
    window = (0, 0, 200, 200)
    marks = [Line(s, (1, 1, 50, 25)) for s in ("+3.000", "+2.800", "+2.550", "200", "450", "250")]
    depth = drop_depth(marks, window, 3000, 200)
    assert depth and depth.extra == 250 and depth.total == 450
    marks[-1] = Line("250", (201, 1, 220, 25))
    assert drop_depth(marks, window, 3000, 200) is None
    marks.extend(Line(s, (1, 1, 50, 25)) for s in ("250", "+2.400", "600", "400"))
    assert drop_depth(marks, window, 3000, 200) is None


def test_chain_checks_position_before_value() -> None:
    band = SectionBand((0, 0, 50, 180), (70, 0, 90, 180), (50, 0, 70, 180))
    lines = [
        Line("+8.100", (1, 15, 40, 25)), Line("+4.500", (1, 115, 40, 125)),
        Line("3600", (72, 81, 80, 99)), Line("3350", (52, 81, 60, 99)),
        Line("250", (52, 36, 60, 44)), Line("3380", (92, 81, 99, 99)),
    ]
    assert check_interval(lines, band, 4500, 8100, 250).status == "consistent"
    assert check_interval(lines, band, 4500, 8100, 220).status == "conflict"
    assert check_interval(lines[:4], band, 4500, 8100, 250).status == "incomplete"
    assert check_interval([*lines, lines[0]], band, 4500, 8100, 250).status == "missing_levels"
    assert check_interval([*lines, lines[3]], band, 4500, 8100, 250).status == "incomplete"


def test_hollow_profile_distinguishes_outer_and_inner_sizes() -> None:
    assert hollow_profile(282, 181, (200, 300, 10), 4)
    assert not hollow_profile(200, 300, (200, 300, 10), 4)
    with pytest.raises(ValueError):
        hollow_profile(200, 300, (200, 300, 10), 10)
