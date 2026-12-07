"""Тесты переносимости cad_monolith: адаптивные оси, VolumeProfile, зонд и ИИ-калибровщик."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

from cad_monolith.calibrate import probe_volume
from cad_monolith.errors import MonolithError
from cad_monolith.params import load_params
from cad_monolith.pipeline import extract_pages, extract_plan_windows
from cad_monolith.profile import PROFILE_SCHEMA, apply_profile
from tests import synth

RUNNER = Path(__file__).resolve().parent.parent / "run_monolith.py"


def _draw_small_grid(page: pymupdf.Page, letters: tuple[str, ...] = ("К", "Л", "М")) -> None:
    """Сетка осей 4×3 (меньше порогов 341-го объекта и другие буквы по ГОСТ)."""
    x0, dx = 180.0, 90.0
    y0, dy = 140.0, 80.0
    xs = [x0 + i * dx for i in range(4)]
    ys = [y0 + i * dy for i in range(len(letters))]
    for x in xs:
        page.draw_line(pymupdf.Point(x, y0 - 20), pymupdf.Point(x, ys[-1] + 20), width=0.25)
    for y in ys:
        page.draw_line(pymupdf.Point(x0 - 20, y), pymupdf.Point(xs[-1] + 20, y), width=0.25)
    for i, x in enumerate(xs, start=1):
        synth.text(page, x - 3, ys[-1] + 35, str(i), size=9)
    for lt, y in zip(letters, ys, strict=True):
        synth.text(page, x0 - 40, y + 3, lt, size=9)


def _draw_box_lines(
    page: pymupdf.Page,
    rect: tuple[float, float, float, float],
    *,
    width: float,
    color: tuple[float, float, float] = (0, 0, 0),
) -> None:
    x0, y0, x1, y1 = rect
    pts = [
        pymupdf.Point(x0, y0),
        pymupdf.Point(x1, y0),
        pymupdf.Point(x1, y1),
        pymupdf.Point(x0, y1),
    ]
    for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
        page.draw_line(a, b, width=width, color=color)


def _draw_hatched_rect(
    page: pymupdf.Page,
    rect: tuple[float, float, float, float],
    *,
    angle_45: bool = True,
    outline_w: float = 0.6,
    hatch_w: float = 0.18,
    step: float = 3.0,
) -> None:
    x0, y0, x1, y1 = rect
    _draw_box_lines(page, rect, width=outline_w, color=(0, 0, 0))
    w, h = x1 - x0, y1 - y0
    d = step
    while d < w + h:
        if angle_45:
            ax = x0 + max(0.0, w - d)
            ay = y0 + max(0.0, d - w)
            bx = x1 - max(0.0, d - h)
            by = y1 - max(0.0, h - d)
            if abs(bx - ax) > 0.2 and abs(by - ay) > 0.2:
                page.draw_line(
                    pymupdf.Point(ax, ay),
                    pymupdf.Point(bx, by),
                    width=hatch_w,
                    color=(0, 0, 0),
                )
        else:
            p1 = pymupdf.Point(x0 + max(0.0, d - h), y0 + min(h, d))
            p2 = pymupdf.Point(x0 + min(w, d), y0 + max(0.0, d - w))
            if abs(p2.x - p1.x) > 0.2 and abs(p2.y - p1.y) > 0.2:
                page.draw_line(p1, p2, width=hatch_w, color=(0, 0, 0))
        d += step


def _make_foreign_kr_pdf(path: Path) -> Path:
    """Двухстраничный синтетический том КР нового объекта («не-341»):
    - 4 цифровых × 3 буквенных оси (К, Л, М)
    - стр. 1: вертикали со штриховкой 45°, стена 300×3500 мм и колонна 400×400 мм
    - стр. 2: плита с пером контура 0.90 pt и подписью толщины `h=220`, бетон B25, М 1:100
    """
    doc = pymupdf.open()

    # Страница 1: вертикали
    p1 = doc.new_page(width=700, height=500)
    synth.text(
        p1,
        160,
        40,
        "Схема расположения вертикальных конструкций на отм. +3.300 (М 1:100)",
        size=11,
    )
    _draw_small_grid(p1)
    wall_w = 300.0 / synth.K
    wall_l = 3500.0 / synth.K
    col_s = 400.0 / synth.K
    _draw_hatched_rect(p1, (200.0, 160.0, 200.0 + wall_l, 160.0 + wall_w), angle_45=True)
    _draw_hatched_rect(p1, (360.0, 220.0, 360.0 + col_s, 220.0 + col_s), angle_45=True)

    # Страница 2: плита с нестандартным пером 0.90 pt и подписью h=220
    p2 = doc.new_page(width=700, height=500)
    synth.text(p2, 160, 40, "Схема расположения плиты перекрытия на отм. +3.300 (М 1:100)", size=11)
    _draw_small_grid(p2)
    _draw_box_lines(p2, (190.0, 150.0, 430.0, 290.0), width=0.90, color=(0, 0, 0))
    synth.text(p2, 290, 200, "+3.300", size=8)
    synth.text(p2, 290, 214, "h=220", size=8)
    synth.text(p2, 290, 228, "B25", size=8)

    doc.save(str(path))
    doc.close()
    return path


def test_adaptive_axes_works_without_profile(tmp_path: Path) -> None:
    pdf = _make_foreign_kr_pdf(tmp_path / "foreign_kr.pdf")
    win_data = extract_plan_windows(pdf, [1, 2])
    assert win_data["windows"]["1"]["window_pt"] is not None
    assert win_data["windows"]["1"]["plan"]["adaptive_axes"] is True
    assert win_data["windows"]["1"]["printed_denominators"] == [100]
    assert win_data["windows"]["2"]["window_pt"] is not None


def test_calibrate_and_extract_foreign_kr_object(tmp_path: Path) -> None:
    pdf = _make_foreign_kr_pdf(tmp_path / "foreign_kr.pdf")
    cal_dir = tmp_path / "cal"
    res = probe_volume(pdf, out_dir=cal_dir, profile_name="obj_foreign_kr")

    assert res["probe"]["sample_pages"] == [1, 2]
    assert (cal_dir / "volume_probe.json").is_file()
    assert (cal_dir / "volume_profile.draft.json").is_file()
    assert (cal_dir / "ai_calibrate_prompt.txt").is_file()
    assert set(res["preview_files"]) == {"preview_p1.png", "preview_p2.png"}

    draft = res["draft_profile"]
    assert draft["schema"] == PROFILE_SCHEMA
    assert draft["overrides"]["axis_letters"] == "КЛМ"
    assert draft["overrides"]["axis_digit_row_min"] == 4
    assert draft["overrides"]["axis_letter_col_min"] == 3
    assert draft["overrides"]["label_t_regex"] == r"^h=(\d{2,4})$"
    assert 0.9 in draft["overrides"]["slab_pens_primary"]
    assert draft["hints"]["hatch_target_angle_deg"] == pytest.approx(45.0, abs=2.0)

    # Прогоняем extract_pages с автоматически собранным профилем — без единой правки кода
    scale_path = synth.scale_file(tmp_path / "scale.json")
    data = extract_pages(
        pdf,
        [1, 2],
        {1: scale_path, 2: scale_path},
        None,
        profile_path=cal_dir / "volume_profile.draft.json",
    )
    assert data["volume_profile"]["name"] == "obj_foreign_kr"
    assert data["volume_profile"]["sha256"]

    p1_rec, p2_rec = data["pages"]
    assert p1_rec["status"] == "ok"
    assert p1_rec["axes"]["origin"] == {"x_axis": "1", "y_axis": "К"}
    walls = [e for e in p1_rec["elements"] if e["class"] == "wall"]
    cols = [e for e in p1_rec["elements"] if e["class"] == "column"]
    assert len(walls) == 1 and len(cols) == 1
    assert walls[0]["area_m2"] == pytest.approx(0.3 * 3.5, rel=0.03)
    assert cols[0]["area_m2"] == pytest.approx(0.4 * 0.4, rel=0.05)

    assert p2_rec["status"] == "ok"
    slabs = [e for e in p2_rec["elements"] if e["class"] == "slab"]
    assert len(slabs) == 1
    assert slabs[0]["details"]["t_mm"] == 220
    assert slabs[0]["tag"]["concrete"] == "B25"
    expected_slab_m2 = (240.0 * 140.0) * (synth.K**2) / 1e6
    assert slabs[0]["area_m2"] == pytest.approx(expected_slab_m2, rel=0.01)


def test_profile_rejects_disallowed_keys_and_bad_regex(tmp_path: Path) -> None:
    base = load_params()

    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(
        json.dumps(
            {
                "schema": PROFILE_SCHEMA,
                "name": "bad",
                "source": "ai_calibrated",
                "overrides": {"column_ratio_max": 99.0},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MonolithError) as exc1:
        apply_profile(base, bad_key)
    assert exc1.value.code == "profile_invalid"

    bad_rx = tmp_path / "bad_rx.json"
    bad_rx.write_text(
        json.dumps(
            {
                "schema": PROFILE_SCHEMA,
                "name": "bad_rx",
                "source": "ai_calibrated",
                "overrides": {"label_t_regex": "[unclosed"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MonolithError) as exc2:
        apply_profile(base, bad_rx)
    assert exc2.value.code == "profile_invalid"


def test_cli_calibrate_and_emit_windows(tmp_path: Path) -> None:
    pdf = _make_foreign_kr_pdf(tmp_path / "foreign_kr.pdf")
    cal_dir = tmp_path / "cal_cli"
    proc_cal = subprocess.run(
        [sys.executable, "-E", str(RUNNER), "--pdf", str(pdf), "--calibrate", str(cal_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_cal.returncode == 0, proc_cal.stderr
    cal_sum = json.loads(proc_cal.stdout)
    assert cal_sum["ok"] is True and cal_sum["mode"] == "calibrate"

    win_path = tmp_path / "windows.json"
    proc_win = subprocess.run(
        [
            sys.executable,
            "-E",
            str(RUNNER),
            "--pdf",
            str(pdf),
            "--profile",
            str(cal_dir / "volume_profile.draft.json"),
            "--emit-windows",
            str(win_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_win.returncode == 0, proc_win.stderr
    win_sum = json.loads(proc_win.stdout)
    assert win_sum["ok"] is True and win_sum["mode"] == "windows" and win_sum["found"] == 2
