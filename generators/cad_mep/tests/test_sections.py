"""Разрезы АР по тексту PDF и приём чистой высоты в уровнях (синтетический PDF)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

from cad_mep import levels
from cad_mep.errors import MepError
from cad_mep.params import load_params
from cad_mep.sections import extract_sections

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "run_sections.py"
TITLE = "Корпус 1. Секция 2. Разрез 1-1"
PLANS = [
    "Корпус 1. Секция 2. План 3 этажа на отм. +6,600",
    "Корпус 1. Секция 2. План 4 этажа на отм. +9,900",
]
FONT = pymupdf.Font("helv")
MARKS_X, CHAIN_X, MARK_STEP, LINK_STEP = 900.0, 800.0, 100.0, 25.0
TYPICAL = [3400, 840, *([3000, 300] * 4)]  # лишние звенья сверху и четыре этажа
TYPICAL_MARKS = [19800, 16500, 13200, 9900, 6600]  # сверху вниз, шаг 3300


def _mark(mm: int) -> str:
    sign = "±" if mm == 0 else "+" if mm > 0 else "-"
    return f"{sign}{abs(mm) // 1000},{abs(mm) % 1000:03d}"


def _dim(mm: int) -> str:
    return f"{mm:,}".replace(",", " ")


def _text(page: pymupdf.Page, at: tuple[float, float], text: str, rotated: bool = False) -> None:
    """Строка текста; повёрнутая читается снизу вверх (направление строки (0, -1), как размеры)."""
    tw = pymupdf.TextWriter(page.rect)
    tw.append(at, text, font=FONT, fontsize=8)
    tw.write_text(page, morph=(pymupdf.Point(*at), pymupdf.Matrix(90)) if rotated else None)


def _pdf(
    path: Path,
    marks: list[int],
    links: list[int],
    *,
    marks_x: float = MARKS_X,
    plans: list[str] | None = None,
    title: str | None = TITLE,
    chain_x: float = CHAIN_X,
    minor_dx: float = 14,
) -> Path:
    """Листы планов, лист разреза (повёрнутые размеры, горизонтальные отметки) и пустой лист."""
    doc = pymupdf.open()
    for text in PLANS if plans is None else plans:
        _text(doc.new_page(width=1200, height=1000), (50, 950), text)
    page = doc.new_page(width=1200, height=1000)
    if title:
        _text(page, (50, 950), title)
    for i, mm in enumerate(marks):
        _text(page, (marks_x, 120 + MARK_STEP * i), _mark(mm))
    for i, mm in enumerate(links):
        x = chain_x + (minor_dx if i % 2 else 0)  # мелкий размер вынесен вбок от основного столбца
        _text(page, (x, 60 + LINK_STEP * i), _dim(mm), rotated=True)
    _text(doc.new_page(width=1200, height=1000), (50, 500), "Пояснительная записка")
    doc.save(str(path))
    doc.close()
    return path


def _codes(data: dict[str, object]) -> list[str]:
    issues = data["issues"]
    assert isinstance(issues, list)
    return [str(i["code"]) for i in issues]


def _section(data: dict[str, object]) -> dict[str, object]:
    sections = data["sections"]
    assert isinstance(sections, list) and len(sections) == 1
    assert isinstance(sections[0], dict)
    return sections[0]


def _issues(data: dict[str, object]) -> list[dict[str, object]]:
    issues = data["issues"]
    assert isinstance(issues, list)
    return [i for i in issues if isinstance(i, dict)]


def _levels(data: dict[str, object]) -> list[dict[str, object]]:
    found = _section(data)["levels"]
    assert isinstance(found, list)
    return [lv for lv in found if isinstance(lv, dict)]


def test_typical_chain_gives_levels_with_floors(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    assert data["schema"] == "cad_sections.v1" and data["generator_version"] == "cad_mep.v9"
    section = _section(data)
    assert (section["page_index"], section["corps"], section["section"]) == (2, "1", "2")
    assert section["title"] == TITLE and section["cuts"] == ["1-1"]
    found = _levels(data)
    assert [lv["elevation_mm"] for lv in found] == [6600, 9900, 13200, 16500]
    assert [lv["upper_elevation_mm"] for lv in found] == [9900, 13200, 16500, 19800]
    assert [(lv["clear_height_mm"], lv["structure_mm"]) for lv in found] == [(3000, 300)] * 4
    assert [lv["floor"] for lv in found] == [3, 4, None, None]  # этаж — по заголовкам планов
    assert all(lv["source"] == "observed" for lv in found)
    assert "стр. 3: звенья" in str(found[0]["evidence"]) and "+9,900" in str(found[0]["evidence"])
    assert data["issues"] == []
    source = data["source"]
    assert isinstance(source, dict) and source["pages"] == [2]


def test_minor_dimension_in_neighbour_column_merges(tmp_path: Path) -> None:
    """«300» в столбце правее «3000» (в пределах допуска) — та же цепочка; дальше — отдельные."""
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL), None, None)
    assert len(_levels(data)) == 4
    far = _pdf(tmp_path / "b.pdf", TYPICAL_MARKS, TYPICAL, minor_dx=60)
    far_data = extract_sections(far, None, None)
    assert "section_chain_mismatch" in _codes(far_data) and _levels(far_data) == []


def test_sign_marks_and_zero(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", [3300, 0, -3300], [3000, 300, 3000, 300], plans=[])
    found = _levels(extract_sections(pdf, None, None))
    assert [lv["elevation_mm"] for lv in found] == [-3300, 0]
    assert [lv["floor"] for lv in found] == [None, None]


def test_chain_mismatch_is_issue_without_level(tmp_path: Path) -> None:
    links = [3400, 840, 3000, 300, 3100, 300, 3000, 300, 3000, 300]  # «3100» не сходится
    data = extract_sections(_pdf(tmp_path / "a.pdf", TYPICAL_MARKS, links), None, None)
    assert _codes(data).count("section_chain_mismatch") == 1
    issue = _issues(data)[0]
    assert "3300" in str(issue["message"]) and issue["page_index"] == 2
    assert len(_levels(data)) == 3


def test_chain_without_marks_is_issue(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL, marks_x=MARKS_X + 600)
    data = extract_sections(pdf, None, None)
    assert "section_chain_without_marks" in _codes(data)
    assert _levels(data) == []


def test_single_link_has_no_clear_height(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", [6600, 3300], [3300, 3300]), None, None)
    (level,) = _levels(data)
    assert (level["clear_height_mm"], level["structure_mm"]) == (None, None)
    assert _codes(data) == ["section_no_slab_split"]


def test_suspicious_and_complex_intervals_give_no_level(tmp_path: Path) -> None:
    equal = extract_sections(_pdf(tmp_path / "a.pdf", [6600, 3300], [1650, 1650]), None, None)
    assert _codes(equal) == ["section_structure_suspicious", "section_levels_not_found"]
    thick = extract_sections(_pdf(tmp_path / "b.pdf", [6600, 3300], [2000, 1300]), None, None)
    assert "section_structure_suspicious" in _codes(thick)  # плита 1300 мм при чистой 2000 мм
    three = extract_sections(_pdf(tmp_path / "c.pdf", [6600, 3300], [1000, 1000, 1300]), None, None)
    assert _codes(three)[0] == "section_chain_complex" and _levels(three) == []


def test_clear_height_out_of_range_gives_no_level(tmp_path: Path) -> None:
    data = extract_sections(_pdf(tmp_path / "a.pdf", [20000, 3300], [300, 16400]), None, None)
    assert "section_clear_out_of_range" in _codes(data) and _levels(data) == []


def test_no_sections_is_error(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL, title=None)
    with pytest.raises(MepError) as info:
        extract_sections(pdf, None, None)
    assert info.value.code == "sections_not_found" and info.value.exit_code == 2
    out = tmp_path / "out.json"
    proc = subprocess.run(
        [sys.executable, "-I", str(RUN), "--pdf", str(pdf), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 2 and not out.exists()
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "sections_not_found"


def test_cli_writes_schema_and_respects_pages(tmp_path: Path) -> None:
    pdf = _pdf(tmp_path / "a.pdf", TYPICAL_MARKS, TYPICAL)
    out = tmp_path / "out.json"
    cmd = [sys.executable, "-I", str(RUN), "--pdf", str(pdf), "--out", str(out)]
    proc = subprocess.run([*cmd, "--pages", "2"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (summary["ok"], summary["sections"], summary["levels"]) == (True, 1, 4)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == "cad_sections.v1" and len(data["source"]["pdf_sha256"]) == 64
    # страница без заголовка разреза — замечание и пропуск, не молчаливый разбор
    bad = subprocess.run([*cmd, "--pages", "0"], capture_output=True, text=True, check=False)
    assert bad.returncode == 2
    assert json.loads(bad.stderr.strip().splitlines()[-1])["code"] == "sections_not_found"
    wrong = subprocess.run([*cmd, "--pages", "99"], capture_output=True, text=True, check=False)
    assert json.loads(wrong.stderr.strip().splitlines()[-1])["code"] == "page_invalid"


def test_levels_clear_height_equals_slab_plus_finish() -> None:
    """Чистая высота 3000 при высоте этажа 3300 даёт те же ярусы, что плита 200 и пол 100."""
    params = load_params(None)
    by_slab = levels.compute(params, 47600, 3300, 200)
    by_clear = levels.compute(params, 47600, 3300, None, 3000)
    assert (by_clear.slab_bottom_mm, by_clear.tier1_mm, by_clear.tier2_mm) == (
        by_slab.slab_bottom_mm,
        by_slab.tier1_mm,
        by_slab.tier2_mm,
    )
    assert by_clear.slab_source == "section" and by_clear.slab_thickness_mm is None
    assert by_clear.floor_finish_mm is None and by_clear.clear_height_mm == 3000
    assert "slab_thickness_assumed" not in [i.code for i in by_clear.issues()]
    assert by_slab.clear_height_source == "derived" and by_clear.clear_height_source == "section"


def test_validate_clear() -> None:
    levels.validate_clear(None, 200)
    levels.validate_clear(3000, None)
    for bad in (1499, 6001):
        with pytest.raises(MepError) as info:
            levels.validate_clear(bad, None)
        assert info.value.code == "clear_height_invalid"
    with pytest.raises(MepError) as info:
        levels.validate_clear(3000, 200)
    assert info.value.code == "levels_conflict"
