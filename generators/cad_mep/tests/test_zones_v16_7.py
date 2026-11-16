"""cad_mep.v16.7, зоны (ревью 2026-11-16): места до модели помещений, дубли марок, слияния.

Лист без квартир с машино-местами даёт «только места», без мест — быстрый отказ; дубль марки
остаётся за областью, чья площадь ближе к экспликации; марки разных квартир и МОП в одну зону не
объединяются и один контур не выдаётся двумя зонами. Общий `build_plan_model` (трассы) не меняется.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from cad_mep import plan as plan_mod
from cad_mep import rooms
from cad_mep.errors import MepError
from cad_mep.zones import ZoneArgs, extract_zones
from tests import synth
from tests.test_parking import _spaces, add_stalls

KITCHEN, HALL, BEDROOM = "1-1/3", "1-1/2", "1-1/1"


def _args(floor: synth.Floor, folder: Path, stalls: bool = False) -> ZoneArgs:
    files = synth.write_inputs(floor, folder)
    if stalls:
        add_stalls(files["pdf"])
    out = folder / "zones.json"
    return ZoneArgs(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None, out)


def _no_rooms_floor(mop_only: bool) -> synth.Floor:
    """Лист автостоянки: марок квартир на плане нет (только помещение МОП или совсем без марок)."""
    floor, _ = synth.build_zones_floor(mop=mop_only)
    floor.labels = [lab for lab in floor.labels if mop_only and lab[0] == synth.MOP_MARK]
    floor.expl = [row for row in floor.expl if mop_only and row[0] == synth.MOP_MARK]
    return floor


@pytest.fixture
def no_raster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Растр помещений не должен строиться: лист без марок квартир отказывает до него."""

    def boom(*_args: object, **_kwargs: object) -> rooms.Model:
        raise AssertionError("rooms.build вызван на листе без марок квартир")

    monkeypatch.setattr(rooms, "build", boom)


@pytest.mark.parametrize("mop_only", [False, True])
def test_sheet_without_apartments_gives_parking_only(
    tmp_path: Path, no_raster: None, mop_only: bool
) -> None:
    result = extract_zones(_args(_no_rooms_floor(mop_only), tmp_path, stalls=True))
    assert result["zones"] == [] and result["unmatched_marks"] == []
    assert len(_spaces(result)) == 3
    assert result["parking_summary"] == [{"parking_type": "unknown", "label": None, "count": 3}]


@pytest.mark.parametrize("mop_only", [False, True])
def test_sheet_without_apartments_and_stalls_fails_fast(
    tmp_path: Path, no_raster: None, mop_only: bool
) -> None:
    with pytest.raises(MepError) as exc:
        extract_zones(_args(_no_rooms_floor(mop_only), tmp_path))
    assert exc.value.code == "no_apartments"


def test_build_plan_model_for_routes_is_unchanged(tmp_path: Path) -> None:
    """Общая модель (её зовёт генератор трасс): тот же отказ и тот же путь через растр помещений."""
    args = _args(_no_rooms_floor(False), tmp_path)
    plan = plan_mod.open_plan(args.pdf, 0, args.view_dxf, args.scale, args.preview, None)
    with (
        mock.patch.object(rooms, "build", wraps=rooms.build) as spy,
        pytest.raises(MepError) as exc,
    ):
        plan_mod.build_plan_model(plan)
    assert exc.value.code == "no_apartments" and spy.call_count == 1


def test_plan_labels_split_keeps_model(tmp_path: Path) -> None:
    """`build_plan_model(plan)` и `build_plan_model(plan, read_plan_labels(plan))` — одна модель."""
    floor, _ = synth.build_zones_floor(mop=True)
    args = _args(floor, tmp_path)
    plan = plan_mod.open_plan(args.pdf, 0, args.view_dxf, args.scale, args.preview, None)
    labels = plan_mod.read_plan_labels(plan)
    assert plan_mod.has_apartment_marks(labels[1])
    a, b = plan_mod.build_plan_model(plan), plan_mod.build_plan_model(plan, labels)
    assert (a.model.lab == b.model.lab).all()
    assert {k: (v.number, v.comps) for k, v in a.model.apts.items()} == {
        k: (v.number, v.comps) for k, v in b.model.apts.items()
    }
    assert sorted(a.lab.expl) == sorted(b.lab.expl)


def _zones(result: dict[str, object]) -> dict[str, dict[str, object]]:
    raw = result["zones"]
    assert isinstance(raw, list)
    return {str(z["room_mark"]): z for z in raw}


def _unmatched(result: dict[str, object]) -> dict[str, str]:
    raw = result["unmatched_marks"]
    assert isinstance(raw, list)
    return {str(u["room_mark"]): str(u["reason"]) for u in raw}


def _area(zone: dict[str, object]) -> float:
    return float(str(zone["poly_area_m2"]))


def _notes(zone: dict[str, object]) -> str:
    notes = zone["notes"]
    assert isinstance(notes, list)
    return " | ".join(str(n) for n in notes)


@pytest.mark.parametrize("typo_first", [False, True])
def test_duplicate_mark_goes_to_area_closest_to_explication(
    tmp_path: Path, typo_first: bool
) -> None:
    """Опечатка: марка кухни стоит и на спальне (41,7 м²) — зона кухни остаётся кухней."""
    floor, truth = synth.build_zones_floor()
    typo = (KITCHEN, 3000.0, 4000.0)  # на месте марки спальни
    rest = [lab for lab in floor.labels if lab[0] != BEDROOM]
    floor.labels = [typo, *rest] if typo_first else [*rest, typo]
    result = extract_zones(_args(floor, tmp_path))
    zones = _zones(result)
    assert sorted(zones) == [HALL, KITCHEN]
    kitchen = truth.shapes[KITCHEN].area / 1e6
    assert _area(zones[KITCHEN]) == pytest.approx(kitchen, rel=0.03)
    assert f"дубль марки {KITCHEN} на листе" in _notes(zones[KITCHEN])
    assert _unmatched(result) == {BEDROOM: "полигон не построен"}


def _merged_floor(second: str, name: str) -> synth.Floor:
    """Кухня и прихожая одной областью (линии раздела нет), у прихожей — марка `second`."""
    floor, _ = synth.build_zones_floor()
    floor.lines.clear()
    floor.labels = [(second if m == HALL else m, x, y) for m, x, y in floor.labels]
    floor.expl = [(second, name, a) if m == HALL else (m, n, a) for m, n, a in floor.expl]
    return floor


def test_marks_of_two_apartments_do_not_merge(tmp_path: Path) -> None:
    result = extract_zones(_args(_merged_floor("1-2/1", "Прихожая"), tmp_path))
    zones = _zones(result)
    assert sorted(zones) == [BEDROOM, KITCHEN]  # зоны «1-1/3+1-2/1» нет
    assert "марки другой квартиры или МОП (1-2/1)" in _notes(zones[KITCHEN])
    reason = _unmatched(result)["1-2/1"]
    assert f"общая с зоной {KITCHEN}" in reason and "не объединяются" in reason
    summary = result["summary"]
    assert isinstance(summary, list) and len(summary) == 1  # квартиры 1-2 в сводке нет


def test_same_contour_is_not_two_zones(tmp_path: Path) -> None:
    """Марка квартиры и марка МОП в одной области: одна зона, вторая марка — без зоны."""
    result = extract_zones(_args(_merged_floor("1-0.5", "Тамбур"), tmp_path))
    raw = result["zones"]
    assert isinstance(raw, list)
    contours = [str(z["points"]) for z in raw]
    assert len(contours) == len(set(contours))
    zones = _zones(result)
    assert sorted(zones) == [BEDROOM, KITCHEN]
    assert zones[KITCHEN]["kind"] == "room_apartment"
    assert "1-0.5" in _unmatched(result)


def test_regular_floor_is_untouched(tmp_path: Path) -> None:
    """Без дублей и слияний результат прежний: три зоны квартиры и зона МОП, заметок нет."""
    floor, truth = synth.build_zones_floor(mop=True)
    result = extract_zones(_args(floor, tmp_path))
    zones = _zones(result)
    assert sorted(zones) == sorted([BEDROOM, HALL, KITCHEN, synth.MOP_MARK])
    assert result["unmatched_marks"] == []
    for mark, zone in zones.items():
        assert _area(zone) == pytest.approx(truth.shapes[mark].area / 1e6, rel=0.03)
        assert "дубль" not in _notes(zone) and "другой квартиры" not in _notes(zone)
