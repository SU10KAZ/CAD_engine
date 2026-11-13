"""cad_mep.v13.2: хвосты аудита ЖК Знаки (стр. 82) — стояки, дренаж ниши, АУП, вытяжка, ЛХ, роли."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from cad_mep import pipeline, riserplan_air
from cad_mep.issues import Issue
from cad_mep.params import DEFAULT_PARAMS_PATH
from cad_mep.result import Result
from cad_mep.risers import RiserEntry
from cad_mep.systems import Planner
from tests import synth
from tests.test_generator import ELEVATION, FOLDER
from tests.test_vent_smoke import Built, _row

JsonObj = dict[str, object]


def _build_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    floor: synth.Floor,
    rows: list[JsonObj],
    overrides: dict[str, object] | None = None,
) -> Built:
    """Прогон генератора в процессе: результат планировщика и candidate.json."""
    files = synth.write_inputs(floor, tmp_path / "in")
    reg = tmp_path / "risers.json"
    reg.write_text(
        json.dumps({"schema": "cad_risers.v1", "risers": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    params: Path | None = None
    if overrides:
        raw = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
        for key, value in overrides.items():
            raw[key]["value"] = value
        params = tmp_path / "params.json"
        params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    seen: list[tuple[Result, Planner]] = []
    original = Planner.run

    def run(self: Planner) -> Result:
        res = original(self)
        seen.append((res, self))
        return res

    monkeypatch.setattr(Planner, "run", run)
    args = pipeline.Args(
        pdf=files["pdf"],
        page_index=0,
        view_dxf=files["dxf"],
        scale=files["scale"],
        preview=files["preview"],
        params=params,
        out=tmp_path / "out",
        view_folder=FOLDER,
        floor_elevation_mm=ELEVATION,
        floor_height_mm=3300,
        risers=reg,
    )
    pipeline.generate(args)
    cand = json.loads(
        (tmp_path / "out" / "views" / FOLDER / "candidate.json").read_text(encoding="utf-8")
    )
    return Built(seen[-1][0], cand, seen[-1][1])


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


# ---------- A1. дренаж ниши: стояк К4 «дренаж» принимается, «ДК (допущ.)» не создаётся
def _niche_rows(k4_mark: str) -> list[JsonObj]:
    return [
        _row("V1", "В1.1.1", dn_mm=50),
        _row("T3", "Т3.1.1", dn_mm=50),
        _row("K4", k4_mark, "transit", dn_mm=50),
    ]


def test_k4_drain_riser_replaces_assumed_dk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build_floor(
        tmp_path, monkeypatch, synth.build_floor(niche=True), _niche_rows("К4 дренаж техбалкона")
    )
    assert b.issues("ac_drain_riser_assumed") == []
    assert not [n for n in b.res.nodes if n.label == "ДК (допущ.)"]
    drain = b.lines("M-KV-DR")
    assert [ln for ln in drain if ln.kind == "leadin"]  # дренаж идёт к стояку К4
    assert not [ln for ln in drain if ln.kind == "riser"]  # своего вертикального стояка нет


def test_k4_without_drain_word_keeps_assumed_dk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _build_floor(tmp_path, monkeypatch, synth.build_floor(niche=True), _niche_rows("К4-1"))
    assert len(b.issues("ac_drain_riser_assumed")) == 1
    assert [n for n in b.res.nodes if n.label == "ДК (допущ.)"]
