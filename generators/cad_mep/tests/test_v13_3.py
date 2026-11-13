"""cad_mep.v13.3: УГО варочной панели 607×601 (ЖК Знаки, стр. 82, A11) — вариант fix_dims_hob_600."""

from __future__ import annotations

from cad_mep import fixvec
from cad_mep.params import load_params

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
