"""cad_mep.v13.3: УГО варочной панели 607×601 (ЖК Знаки, стр. 82, A11) — вариант fix_dims_hob_600."""

from __future__ import annotations

import math
import re

import pytest

from cad_mep import aptvent, fixtures, fixvec
from cad_mep.params import load_params
from cad_mep.rooms import Apartment
from cad_mep.systems import Planner
from tests.test_vent_smoke import Built, _build

KITCHEN = ["kitchen_sink", "hob"]
BATH = ["bath", "wc", "shower_tray", "basin", "washer"]


def test_hob_600_in_kitchen() -> None:
    p = load_params(None)
    assert fixvec.classify(p, 607, 601, 28, KITCHEN) == "hob"
    assert fixvec.classify(p, 607, 601, 27, KITCHEN) == "hob"
    # 601×601 с 17 путями — не плита: путей меньше 20
    assert fixvec.classify(p, 601, 601, 17, KITCHEN) is None
    assert fixvec.classify(p, 601, 601, 3, KITCHEN) is None


def test_hob_old_dims_unchanged() -> None:
    p = load_params(None)
    assert fixvec.classify(p, 500, 490, 20, KITCHEN) == "hob"
    assert fixvec.classify(p, 491, 481, 43, KITCHEN) == "kitchen_sink"


def test_washer_in_bath_unchanged() -> None:
    p = load_params(None)
    assert fixvec.classify(p, 600, 600, 6, BATH) == "washer"
    assert fixvec.classify(p, 601, 601, 7, BATH) == "washer"
    # плита в санузле не ищется: класса hob среди допустимых нет
    assert fixvec.classify(p, 607, 601, 28, BATH) == "washer"


# --- МО над варочной плитой (v13.3)
def _mo_grille(
    pl: Planner, ap: Apartment, over_hob: bool, hob_xy: tuple[float, float] | None
) -> list[tuple[float, float]]:
    """Положение решёток МО квартиры при заданных плите и флаге."""
    kitchen = next(w for w in fixtures.wet_rooms(pl, ap) if w.kind == "kitchen")
    hobs = []
    if hob_xy is not None:
        hobs.append(
            fixtures.Fixture(
                ap.idx, kitchen.name, kitchen.room_id, "hob", hob_xy, "vector", kitchen.comp, None
            )
        )
    fixtures._state(pl).hobs[ap.idx] = hobs
    regex = re.compile(pl.p.text("vent_mo_room_regex"))
    shift = pl.p.num("vent_mo_grille_shift_mm")
    grilles = aptvent._rooms(pl, ap, regex, shift, over_hob)
    return [(float(pl.rg.xy[g.node][0]), float(pl.rg.xy[g.node][1])) for g in grilles]


@pytest.fixture(scope="module")
def vent_built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    with pytest.MonkeyPatch.context() as mp:
        return _build(tmp_path_factory.mktemp("mohob"), mp, hall=True)


def test_mo_grille_over_hob(vent_built: Built) -> None:
    pl = vent_built.pl
    ap = min(pl.m.apts.values(), key=lambda a: a.idx)
    base = _mo_grille(pl, ap, True, None)  # плиты нет — центр кухни со сдвигом
    assert base == _mo_grille(pl, ap, False, None) and len(base) == 1
    hob = (base[0][0] - 2600.0, base[0][1] - 800.0)
    got = _mo_grille(pl, ap, True, hob)
    assert len(got) == 1
    assert math.dist(got[0], hob) <= 150.0  # узел сетки у центра плиты
    assert math.dist(got[0], base[0]) > 1500.0
    # флаг выключен — плита не используется
    assert _mo_grille(pl, ap, False, hob) == base


def test_mo_over_hob_param_is_flag() -> None:
    p = load_params(None)
    assert p.count("vent_mo_over_hob") == 1
    assert p.dump()["vent_mo_over_hob"]["source"] == "algorithm"
