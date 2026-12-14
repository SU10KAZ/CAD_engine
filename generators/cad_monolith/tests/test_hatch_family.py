import pytest

from cad_monolith.hatch_family import HatchStyle, family_style


def test_target_cannot_supply_own_majority() -> None:
    hatch = HatchStyle(.3, 45, (0.,))
    tick = HatchStyle(.8, 135, (0.,))
    pages = {1: hatch, 2: hatch, 3: tick, 4: hatch, 5: None}
    assert family_style(pages, 1) == (None, [])
    assert family_style(pages, 3) == (hatch, [1, 2, 4])
    assert family_style(pages, 5) == (hatch, [1, 2, 4])
    with pytest.raises(ValueError, match="unknown_page"):
        family_style(pages, 6)


def test_color_and_missing_votes_matter() -> None:
    black = HatchStyle(.2, 45, (0.,))
    gray = HatchStyle(.2, 45, (.5,))
    assert family_style({1: black, 2: black, 3: gray, 4: gray, 5: None}, 5) == (None, [])
    votes = {1: black, 2: black, 3: black, 4: None, 5: None, 6: gray}
    assert family_style(votes, 6) == (None, [])
