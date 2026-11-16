"""cad_mep.v16.6: высота подвесного потолка коридора — по проекту или допущение с замечанием."""

from __future__ import annotations

import pytest

from cad_mep import levels
from cad_mep.errors import MepError
from cad_mep.params import load_params

FLOOR = 10000.0
HEIGHT = 3300.0


def _codes(lv: levels.Levels) -> list[str]:
    return [i.code for i in lv.issues()]


def test_assumed_without_argument() -> None:
    p = load_params(None)
    lv = levels.compute(p, FLOOR, HEIGHT, None)
    assert lv.ceiling_mm == FLOOR + 2700
    assert lv.ceiling_source == "assumed"
    assert "ceiling_height_assumed" in _codes(lv)


def test_project_height() -> None:
    p = load_params(None)
    lv = levels.compute(p, FLOOR, HEIGHT, None, None, 2900.0)
    assert lv.ceiling_mm == FLOOR + 2900
    assert lv.ceiling_source == "project"
    assert "ceiling_height_assumed" not in _codes(lv)


@pytest.mark.parametrize("bad", [1500, 5000])
def test_validate_ceiling_rejects(bad: int) -> None:
    with pytest.raises(MepError) as exc:
        levels.validate_ceiling(bad)
    assert exc.value.code == "ceiling_height_invalid"


@pytest.mark.parametrize("ok", [None, 3000])
def test_validate_ceiling_accepts(ok: int | None) -> None:
    levels.validate_ceiling(ok)


def test_ceiling_above_slab_bottom_is_insufficient() -> None:
    p = load_params(None)
    lv = levels.compute(p, FLOOR, HEIGHT, None, None, 4400.0)
    assert lv.ceiling_mm > lv.slab_bottom_mm - 500
    assert "ceiling_space_insufficient" in _codes(lv)
