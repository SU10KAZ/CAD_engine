"""cad_mep.v13.2: хвосты аудита ЖК Знаки (стр. 82) — стояки, дренаж ниши, АУП, вытяжка, ЛХ, роли."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from cad_mep import riserplan_air
from cad_mep.issues import Issue
from cad_mep.risers import RiserEntry
from cad_mep.systems import Planner


def _entry(
    system: str, mark: str, role: str = "own", floors: tuple[int, int] | None = None
) -> RiserEntry:
    return RiserEntry(system, mark, None, role, 1, None, "ИОС (тест)", None, floors=floors)


def _stub(floor_no: int | None) -> tuple[Planner, list[Issue]]:
    issues: list[Issue] = []

    def issue(code: str, message: str, apt: object = None) -> None:
        issues.append(Issue(code, message, None))

    stub = SimpleNamespace(floor_no=floor_no, issue=issue)
    return cast(Planner, stub), issues


# ---------- A13. роль стояка по этажу
def test_role_on_floor_by_floors() -> None:
    vzh = _entry("VZH", "В-1", floors=(2, 14))
    assert riserplan_air.role_on_floor(vzh, 14) == "own"
    assert riserplan_air.role_on_floor(vzh, 15) == "transit"  # выброс на кровлю — выше диапазона
    assert riserplan_air.role_on_floor(vzh, 1) is None  # ниже диапазона стояка нет
    dp = _entry("DP", "ДП-1", floors=(2, 14))
    assert riserplan_air.role_on_floor(dp, 15) is None  # подпор: выше диапазона стояка нет
    assert riserplan_air.role_on_floor(_entry("VZH", "В-0"), 15) == "own"  # без floors — как есть


def test_resolve_roles_uses_floors_and_reports_mismatch() -> None:
    reg = [
        _entry("VZH", "В-1", "own", (2, 14)),  # этаж 15: по floors — транзит
        _entry("VZH", "В-3", "transit", (15, 28)),  # этаж 15: по floors — свой
        _entry("VZH", "В-4", "own", (2, 28)),  # совпадает
        _entry("MO", "МО-1", "own"),  # без floors — как есть
    ]
    pl, issues = _stub(15)
    out = riserplan_air.resolve_roles(pl, reg)
    assert [e.role for e in out] == ["transit", "own", "own", "own"]
    assert [i.code for i in issues] == [riserplan_air.ROLE_MISMATCH] * 2
    assert "В-1" in issues[0].message and "В-3" in issues[1].message


def test_resolve_roles_out_of_range_keeps_role_with_remark() -> None:
    pl, issues = _stub(15)
    out = riserplan_air.resolve_roles(pl, [_entry("DP", "ДП-1", "own", (2, 14))])
    assert [e.role for e in out] == ["own"]  # стояк не убираем
    assert [i.code for i in issues] == [riserplan_air.ROLE_MISMATCH]


def test_resolve_roles_unknown_floor_is_noop() -> None:
    reg = [_entry("VZH", "В-1", "own", (2, 14))]
    pl, issues = _stub(None)
    assert riserplan_air.resolve_roles(pl, reg) is reg
    assert issues == []
