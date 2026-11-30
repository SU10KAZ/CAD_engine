"""Подсказки проверяющего (`--hints`, quantor.cad_walls_hints.v1): v1.26."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ezdxf.document import Drawing

from cad_walls.cli import main
from cad_walls.dxfin import QA_MONOLITH_LAYER
from cad_walls.pipeline import Args, build
from tests import synth

SCHEMA = "quantor.cad_walls_hints.v1"
Box = tuple[float, float, float, float]


def _walls_doc() -> Drawing:
    """Две стены 200 мм: одна на y 1000..1200, другая на y 4000..4200 (Y вверх)."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 1000, 4000, 1200)
    synth.add_rect(msp, synth.MASONRY, 0, 4000, 4000, 4200)
    return doc


def _hints(tmp_path: Path, *items: dict[str, object]) -> Path:
    path = tmp_path / "hints.json"
    path.write_text(json.dumps({"schema": SCHEMA, "hints": list(items)}), encoding="utf-8")
    return path


def _hint(hid: str, htype: str, bbox: Box, ids: list[str] | None = None) -> dict[str, object]:
    return {
        "id": hid,
        "type": htype,
        "bbox_mm": list(bbox),
        "construction_ids": ids or [],
        "comment": "",
    }


def _build(tmp_path: Path, doc: Drawing, hints: Path | None) -> dict[str, object]:
    dxf = tmp_path / "plan.dxf"
    doc.saveas(str(dxf))
    return build(Args(dxf=dxf, params=None, out=tmp_path / "w.json", hints=hints)).document


def _cons(document: dict[str, object]) -> list[dict[str, object]]:
    items = document["constructions"]
    assert isinstance(items, list)
    return items


def _bbox_y0(con: dict[str, object]) -> float:
    bbox = con["bbox"]
    assert isinstance(bbox, list)
    return float(bbox[1])


def _applied(document: dict[str, object]) -> list[dict[str, object]]:
    items = document["hints_applied"]
    assert isinstance(items, list)
    return items


def test_without_hints_no_key_and_empty_hints_identical(tmp_path: Path) -> None:
    doc = _walls_doc()
    dxf = tmp_path / "plan.dxf"
    doc.saveas(str(dxf))
    plain = build(Args(dxf=dxf, params=None, out=tmp_path / "w.json")).document
    assert "hints_applied" not in plain
    empty = build(Args(dxf=dxf, params=None, out=tmp_path / "w.json", hints=_hints(tmp_path)))
    document = empty.document
    assert document.pop("hints_applied") == []
    assert document == plain


def test_false_wall_removes_by_box_y_up(tmp_path: Path) -> None:
    base = _build(tmp_path, _walls_doc(), None)
    low = next(c for c in _cons(base) if _bbox_y0(c) == 1000)
    # рамка вокруг нижней (по Y) стены: Y вверх, как полигоны walls.json
    hint = _hint("h1", "false_wall", (-100, 900, 4100, 1300))
    # зеркальная по Y рамка стену не задевает
    mirrored = _hint("h2", "false_wall", (-100, -1300, 4100, -900))
    out = _build(tmp_path, _walls_doc(), _hints(tmp_path, hint, mirrored))
    res = {r["id"]: r for r in _applied(out)}
    assert res["h1"]["status"] == "applied"
    assert res["h1"]["removed_ids"] == [low["id"]]
    assert res["h2"]["status"] == "no_candidate"
    assert res["h2"]["reason"]
    ids = [c["id"] for c in _cons(out)]
    assert low["id"] not in ids
    other = [c["id"] for c in _cons(base) if c["id"] != low["id"]]
    assert ids == other  # прежние id не перенумерованы


def test_false_wall_by_construction_id(tmp_path: Path) -> None:
    base = _build(tmp_path, _walls_doc(), None)
    target = str(_cons(base)[0]["id"])
    hint = _hint("h", "false_wall", (10000, 10000, 10100, 10100), [target])
    out = _build(tmp_path, _walls_doc(), _hints(tmp_path, hint))
    assert _applied(out)[0]["removed_ids"] == [target]
    assert target not in [c["id"] for c in _cons(out)]


def test_unsupported_type(tmp_path: Path) -> None:
    out = _build(tmp_path, _walls_doc(), _hints(tmp_path, _hint("x", "other", (0, 0, 10, 10))))
    row = _applied(out)[0]
    assert row["status"] == "unsupported"
    assert row["added_ids"] == [] and row["removed_ids"] == []
    assert len(_cons(out)) == len(_cons(_build(tmp_path, _walls_doc(), None)))


def _qa_column_doc() -> Drawing:
    """Колонна на слое QA монолита (не стена для обычного расчёта) и одна обычная стена."""
    doc, msp = synth.new_doc()
    doc.layers.add(QA_MONOLITH_LAYER)
    msp.add_lwpolyline(
        [(5000, 5000), (5400, 5000), (5400, 5400), (5000, 5400)],
        close=True,
        dxfattribs={"layer": QA_MONOLITH_LAYER},
    )
    synth.add_rect(msp, synth.MASONRY, 0, 1000, 4000, 1200)
    return doc


def test_missing_wall_found_only_with_hint_in_box(tmp_path: Path) -> None:
    plain = _build(tmp_path, _qa_column_doc(), None)
    assert [c["kind"] for c in _cons(plain)] == ["masonry"]
    far = _hint("far", "missing_wall", (0, 0, 1000, 500))
    near = _hint("near", "missing_wall", (4900, 4900, 5500, 5500))
    out = _build(tmp_path, _qa_column_doc(), _hints(tmp_path, far, near))
    res = {r["id"]: r for r in _applied(out)}
    assert res["far"]["status"] == "no_candidate"
    assert res["near"]["status"] == "applied"
    added = res["near"]["added_ids"]
    assert isinstance(added, list) and len(added) == 1
    new = next(c for c in _cons(out) if c["id"] == added[0])
    assert new["kind"] == "monolith_column"
    assert new["thickness_nominal_mm"] == 400
    old = {c["id"] for c in _cons(plain)}
    assert old <= {c["id"] for c in _cons(out)}  # прежние id на месте


def test_missing_wall_does_not_duplicate_existing(tmp_path: Path) -> None:
    hint = _hint("dup", "missing_wall", (-100, 900, 4100, 1300))
    out = _build(tmp_path, _qa_column_doc(), _hints(tmp_path, hint))
    row = _applied(out)[0]
    assert row["status"] == "no_candidate"
    assert len(_cons(out)) == 1


def _gap_doc() -> Drawing:
    """Две стены с разрывом 200 мм (меньше min_gap_mm 300) и блок двери на разрыве."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 2000, 200)
    synth.add_rect(msp, synth.MASONRY, 2200, 0, 4200, 200)
    synth.add_door(doc, msp, "AR_DOOR_BLOCK_010", 2000, -300, 2200, 500)
    return doc


def test_missing_door_found_with_relaxed_gap(tmp_path: Path) -> None:
    plain = _build(tmp_path, _gap_doc(), None)
    openings = plain["openings"]
    assert isinstance(openings, list)
    assert [o["status"] for o in openings] == ["no_data"]
    hint = _hint("d", "missing_door", (1900, -400, 2300, 600))
    out = _build(tmp_path, _gap_doc(), _hints(tmp_path, hint))
    row = _applied(out)[0]
    assert row["status"] == "applied"
    new = out["openings"]
    assert isinstance(new, list) and [o["status"] for o in new] != ["no_data"]
    assert len(new) == 1  # no_data с тем же блоком заменён, а не продублирован
    assert row["removed_ids"] == [openings[0]["id"]]


def test_missing_door_without_block_no_candidate(tmp_path: Path) -> None:
    hint = _hint("d", "missing_door", (0, 3000, 500, 3500))
    out = _build(tmp_path, _walls_doc(), _hints(tmp_path, hint))
    row = _applied(out)[0]
    assert row["status"] == "no_candidate"
    assert "блока двери" in str(row["reason"])


@pytest.mark.parametrize(
    "text",
    [
        "не json {",
        json.dumps({"schema": "other", "hints": []}),
        json.dumps({"schema": SCHEMA}),
        json.dumps({"schema": SCHEMA, "hints": [{"id": "a", "type": "false_wall"}]}),
        json.dumps({"schema": SCHEMA, "hints": [_hint("a", "false_wall", (5, 5, 1, 9))]}),
        json.dumps(
            {
                "schema": SCHEMA,
                "hints": [
                    _hint("a", "false_wall", (0, 0, 1, 1)),
                    _hint("a", "false_wall", (0, 0, 1, 1)),
                ],
            }
        ),
    ],
)
def test_bad_hints_file_exit_code(
    tmp_path: Path, text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    dxf = tmp_path / "plan.dxf"
    _walls_doc().saveas(str(dxf))
    bad = tmp_path / "bad.json"
    bad.write_text(text, encoding="utf-8")
    code = main(["--dxf", str(dxf), "--out", str(tmp_path / "o.json"), "--hints", str(bad)])
    assert code == 2
    assert json.loads(capsys.readouterr().err.strip())["code"] == "hints_invalid"


def test_missing_hints_file_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dxf = tmp_path / "plan.dxf"
    _walls_doc().saveas(str(dxf))
    code = main(
        ["--dxf", str(dxf), "--out", str(tmp_path / "o.json"), "--hints", str(tmp_path / "no.json")]
    )
    assert code == 2
    assert json.loads(capsys.readouterr().err.strip())["code"] == "hints_invalid"


# --- v1.30: частичный false_wall (рамка вокруг предмета, слитого со стеной в одной заливке) ---


def _glued_doc(layer: str = synth.MASONRY, length: float = 7500.0) -> Drawing:
    """Одна заливка 190 мм: стена 6000 и «радиатор» 1500 слиты торцом; Y вверх."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, layer, 0, 1000, length, 1190)
    return doc


def _x_range(document: dict[str, object]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for con in _cons(document):
        bbox = con["bbox"]
        assert isinstance(bbox, list)
        out.append((float(bbox[0]), float(bbox[2])))
    return sorted(out)


def _codes(document: dict[str, object]) -> list[str]:
    checks = document["checks"]
    assert isinstance(checks, dict)
    return [str(w["code"]) for w in checks["warnings"]]


def test_partial_false_wall_cuts_glued_item(tmp_path: Path) -> None:
    hints = _hints(tmp_path, _hint("h1", "false_wall", (6000, 950, 7500, 1240)))
    document = _build(tmp_path, _glued_doc(), hints)
    (res,) = _applied(document)
    assert res["status"] == "applied"
    assert isinstance(res["removed_ids"], list) and isinstance(res["added_ids"], list)
    assert len(res["removed_ids"]) == 1 and len(res["added_ids"]) == 1
    ranges = _x_range(document)
    assert len(ranges) == 1
    assert ranges[0][0] == pytest.approx(0, abs=1) and ranges[0][1] == pytest.approx(6000, abs=1)
    assert "partial_false_wall" in _codes(document)
    # вырезанный предмет не остался ни в итогах, ни в площадях
    totals = document["totals"]
    assert isinstance(totals, list)
    assert totals[0]["length_axis_mm"] == pytest.approx(6000, abs=2)
    checks = document["checks"]
    assert isinstance(checks, dict)
    assert checks["area_union_mm2"] == pytest.approx(6000 * 190, abs=5)


def test_partial_false_wall_two_items_on_one_wall(tmp_path: Path) -> None:
    hints = _hints(
        tmp_path,
        _hint("h1", "false_wall", (7500, 950, 9000, 1240)),
        _hint("h2", "false_wall", (0, 950, 1500, 1240)),
    )
    document = _build(tmp_path, _glued_doc(length=9000.0), hints)
    assert [r["status"] for r in _applied(document)] == ["applied", "applied"]
    ranges = _x_range(document)
    assert len(ranges) == 1
    assert ranges[0][0] == pytest.approx(1500, abs=1) and ranges[0][1] == pytest.approx(7500, abs=1)


def test_partial_false_wall_middle_of_wall_is_not_applied(tmp_path: Path) -> None:
    hints = _hints(tmp_path, _hint("h1", "false_wall", (3000, 950, 4000, 1240)))
    document = _build(tmp_path, _glued_doc(), hints)
    (res,) = _applied(document)
    assert res["status"] == "no_candidate"
    assert "посередине" in str(res["reason"])
    assert _x_range(document) == [pytest.approx((0, 7500), abs=1)]
    assert "partial_false_wall" not in _codes(document)


def test_partial_false_wall_big_box_is_not_applied(tmp_path: Path) -> None:
    hints = _hints(tmp_path, _hint("h1", "false_wall", (3500, 950, 8000, 1240)))
    document = _build(tmp_path, _glued_doc(), hints)
    (res,) = _applied(document)
    assert res["status"] == "no_candidate"
    assert "слишком большая" in str(res["reason"])
    assert _x_range(document) == [pytest.approx((0, 7500), abs=1)]


def test_partial_false_wall_monolith_is_not_cut(tmp_path: Path) -> None:
    hints = _hints(tmp_path, _hint("h1", "false_wall", (6000, 950, 7500, 1240)))
    document = _build(tmp_path, _glued_doc(layer=synth.MONOLITH), hints)
    (res,) = _applied(document)
    assert res["status"] == "no_candidate"
    assert _x_range(document) == [pytest.approx((0, 7500), abs=1)]


def test_partial_false_wall_with_construction_ids_stays_whole(tmp_path: Path) -> None:
    hints = _hints(tmp_path, _hint("h1", "false_wall", (6000, 950, 7500, 1240), ["nope"]))
    document = _build(tmp_path, _glued_doc(), hints)
    (res,) = _applied(document)
    assert res["status"] == "no_candidate"
    assert _x_range(document) == [pytest.approx((0, 7500), abs=1)]
