"""Синтетические тесты для:
- составных осей корпусов (1/1..5/1, А/1..Г/1) и мультикорпусных листов (К1 + К2);
- автоопределения поворота листа 0° / 90°;
- координатной базы (--coord-base, coordinate_base.v1);
- совмещённых листов (combined: плита + вертикальные элементы на одном плане);
- добора монолитных стен двойным контуром без косой штриховки;
- добора незалитых зон фундаментной плиты по внешнему контуру.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pymupdf

from cad_monolith.axes import locate_building_plans, locate_plan, make_frame
from cad_monolith.cli import main
from cad_monolith.params import load_params
from cad_monolith.pipeline import STATUS_OK, extract_pages

# Стандартный масштаб 1:100 → 1 pt = 25.4/72 * 100 = 35.2777... мм
K_100 = 25.4 / 72.0 * 100.0


def _write_scale_100(path: Path) -> Path:
    data = {
        "status": "dimension_checks_passed",
        "source": "dimension_chains",
        "mm_per_pdf_point_fitted": K_100,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


FONT = pymupdf.Font("helv")


def _draw_rect_lines(
    page: pymupdf.Page, x0: float, y0: float, x1: float, y1: float, width: float
) -> None:
    for a, b in (
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ):
        page.draw_line(a, b, color=(0, 0, 0), width=width)


def _draw_hatched_rect(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    outline_w: float = 0.72,
    hatch_w: float = 0.24,
    step: float = 3.0,
) -> None:
    _draw_rect_lines(page, x0, y0, x1, y1, outline_w)
    # 45° штрихи внутри прямоугольника
    w, h = x1 - x0, y1 - y0
    d = step
    while d < w + h:
        px0 = x0 + max(0.0, d - h)
        py0 = y0 + min(h, d)
        px1 = x0 + min(w, d)
        py1 = y0 + max(0.0, d - w)
        if math.hypot(px1 - px0, py1 - py0) > 0.5:
            page.draw_line((px0, py0), (px1, py1), color=(0, 0, 0), width=hatch_w)
        d += step


def _put_text(page: pymupdf.Page, x: float, y: float, text: str, fontsize: float = 10) -> None:
    tw = pymupdf.TextWriter(page.mediabox)
    tw.append((x, y), text, font=FONT, fontsize=fontsize)
    tw.write_text(page)


def test_composite_axes_multibuilding_and_rot90(tmp_path: Path) -> None:
    """Мультикорпусный лист с составными осями К1 (1/1..4/1, А/1..В/1) и К2 (1/2..4/2, А/2..В/2)
    в ориентации `rot90` (цифры вертикально по Y, буквы горизонтально по X)."""
    pdf = tmp_path / "multi_rot90.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=1600)

    # Корпус 1 (в MediaBox rot90: буквы вдоль X, цифры вдоль Y убывая от 1/1 к 4/1)
    k1_digits = [("1/1", 1400), ("2/1", 1250), ("3/1", 1100), ("4/1", 950)]
    k1_letters = [("А/1", 800), ("Б/1", 600), ("В/1", 400)]
    for lbl, y in k1_digits:
        _put_text(page, 180, y, lbl)
    for lbl, x in k1_letters:
        _put_text(page, x, 1480, lbl)

    # Корпус 2
    k2_digits = [("1/2", 750), ("2/2", 600), ("3/2", 450), ("4/2", 300)]
    k2_letters = [("А/2", 700), ("Б/2", 500), ("В/2", 300)]
    for lbl, y in k2_digits:
        _put_text(page, 180, y, lbl)
    for lbl, x in k2_letters:
        _put_text(page, x, 220, lbl)

    page.set_rotation(90)

    doc.save(str(pdf))
    doc.close()

    p = load_params(None)
    doc2 = pymupdf.open(str(pdf))
    try:
        pg = doc2[0]
        blds = locate_building_plans(pg, p)
        assert [b[0] for b in blds] == ["1", "2"]
        assert blds[0][1].rotation_deg == 90
        assert blds[1][1].rotation_deg == 90

        ax, win, info = locate_plan(pg, p)
        assert info["multi_building"] is True
        assert set(info["buildings"]) == {"1", "2"}
        assert ax.rotation_deg == 90
        # Объединённое окно охватывает оба корпуса по Y (от ~220 до ~1480)
        assert win[1] <= 300 and win[3] >= 1400

        fr = make_frame(
            ax.x_by_num,
            ax.y_by_let,
            K_100,
            p,
            rotation_deg=ax.rotation_deg,
            x_labels=ax.x_labels,
            y_labels=ax.y_labels,
        )
        assert fr is not None
        assert fr.x_label == "1/1" and fr.y_label == "А/1"
        # Движение к оси 2/1 (y уменьшается на 150 pt) → X_mm положительный (~150 * K_100)
        xm, ym = fr.to_mm(fr.y0 - 200.0, fr.x0 - 150.0)
        assert abs(xm - 150.0 * K_100) < 5.0
        assert abs(ym - 200.0 * K_100) < 5.0
    finally:
        doc2.close()


def test_combined_sheet_and_coord_base_cli(tmp_path: Path) -> None:
    """Совмещённый лист («План плиты и схема вертикальных элементов») + `--coord-base`:
    масштаб подтверждается по `axis_grid`, извлекаются одновременно стена и плита."""
    pdf = tmp_path / "352_KR2_synth.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1200, height=1000)

    _put_text(page, 200, 60, "План плиты и схема вертикальных элементов +3-го этажа - Корпус 1", 14)

    # Сетка осей Корпуса 1 (normal, шаг 200 pt = 7055.56 мм при 1:100)
    dx_pts = {"1/1": 200.0, "2/1": 400.0, "3/1": 600.0, "4/1": 800.0}
    dy_pts = {"А/1": 800.0, "Б/1": 600.0, "В/1": 400.0, "Г/1": 200.0}
    for lbl, x in dx_pts.items():
        _put_text(page, x, 860, lbl)
    for lbl, y in dy_pts.items():
        _put_text(page, 120, y, lbl)

    # Контур плиты (перо 1.42 pt, входит в slab_pens_primary)
    _draw_rect_lines(page, 200, 200, 800, 800, 1.42)
    # Подпись плиты в стиле 352: отметка + многословная «тщ. плиты 250 мм»
    _put_text(page, 450, 480, "+9.450", 9)
    _put_text(page, 440, 495, "тщ. плиты 250 мм", 9)

    # Монолитная стена внутри плана (толщина ~8 pt ≈ 282 мм, длина 140 pt ≈ 4939 мм)
    _draw_hatched_rect(page, 250, 300, 390, 308, outline_w=0.72, hatch_w=0.24, step=2.5)

    doc.save(str(pdf))
    doc.close()

    step_mm = 200.0 * K_100
    cb_path = tmp_path / "coord_base.json"
    cb_data = {
        "schema": "quantor.coordinate_base.v1",
        "project": "Synth 352",
        "project_id": "00000000-0000-0000-0000-000000000352",
        "canonical_grids": {
            "building_1": {
                "name": "Корпус 1",
                "digit_axes": ["1/1", "2/1", "3/1", "4/1"],
                "digit_steps_mm": [step_mm, step_mm, step_mm],
                "letter_axes": ["А/1", "Б/1", "В/1", "Г/1"],
                "letter_steps_mm": [step_mm, step_mm, step_mm],
            }
        },
        "volumes": {
            "KR2": {
                "source_file": "352_KR2_synth.pdf",
                "page_count": 1,
                "sheets": [
                    {
                        "page": 1,
                        "title": "План плиты и схема вертикальных элементов +3-го этажа",
                        "buildings": {
                            "building_1": {
                                "orient": "normal",
                                "rotation_deg": 0,
                                "digits_pt": dx_pts,
                                "letters_pt": dy_pts,
                            }
                        },
                    }
                ],
            }
        },
    }
    cb_path.write_text(json.dumps(cb_data, ensure_ascii=False), encoding="utf-8")

    out_json = tmp_path / "out.json"
    rc = main(["--pdf", str(pdf), "--coord-base", str(cb_path), "--out", str(out_json)])
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["coord_base"]["volume"] == "KR2"
    pg = res["pages"][0]
    assert pg["status"] == STATUS_OK
    assert pg["sheet"]["kind"] == "combined"
    assert pg["scale"]["status"] == "confirmed"
    assert pg["scale"]["source"] == "axis_grid"
    classes = {el["class"] for el in pg["elements"]}
    assert "slab" in classes
    assert "wall" in classes
    slab_el = next(el for el in pg["elements"] if el["class"] == "slab")
    assert slab_el["details"]["t_mm"] == 250

    assert main(["--axes-only", "--pdf", str(pdf), "--coord-base", str(cb_path),
                 "--out", str(out_json)]) == 0
    (axes_page,) = json.loads(out_json.read_text(encoding="utf-8"))["pages"]
    assert axes_page["axes"] == pg["axes"] and axes_page["scale"] == pg["scale"]
    assert axes_page["diagnostics"]["window_pt"] == pg["diagnostics"]["window_pt"]
    assert axes_page["elements"] == [] and axes_page["totals"] == {}


def test_unhatched_double_contour_is_found_but_left_to_review(tmp_path: Path) -> None:
    """Дефект 1: двойной контур основного пера без косой штриховки на листе вертикалей не
    пропадает. Балка это или стена, по рисунку не видно: решает человек."""
    pdf = tmp_path / "unhatched_wall.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=800)

    _put_text(page, 200, 50, "Схема расположения вертикальных элементов", 14)
    for i, x in enumerate([150, 300, 450, 600, 750], start=1):
        _put_text(page, x, 720, str(i))
    for ch, y in [("А", 650), ("Б", 500), ("В", 350), ("Г", 200)]:
        _put_text(page, 80, y, ch)

    # Стена 1 — с косой штриховкой (t = 6 pt ≈ 212 мм, L = 120 pt ≈ 4233 мм)
    _draw_hatched_rect(page, 200, 300, 320, 306, outline_w=0.72, hatch_w=0.24, step=2.5)

    # Стена 2 — примыкающая/той же толщины, но БЕЗ косой штриховки (только двойной контур 0.72 pt)
    _draw_rect_lines(page, 500, 300, 620, 306, 0.72)

    doc.save(str(pdf))
    doc.close()

    scale_path = _write_scale_100(tmp_path / "scale.json")
    data = extract_pages(pdf, [1], {1: scale_path}, None)
    pg = data["pages"][0]
    assert pg["status"] == STATUS_OK
    assert pg["diagnostics"]["unhatched_walls_recovered"] == 0
    assert [e["class"] for e in pg["elements"]] == ["wall", "review"]
    assert pg["elements"][1]["details"] == {"reason": "unhatched_strip"}


def test_unfilled_foundation_zone_recovered(tmp_path: Path) -> None:
    """Дефект 2: незалитая зона фундаментной плиты `t=600` по внешнему контуру рядом с серой зоной
    `t=1200` извлекается как элемент `foundation`."""
    pdf = tmp_path / "unfilled_foundation.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=800)

    _put_text(page, 200, 50, "План фундаментной плиты", 14)
    for i, x in enumerate([150, 300, 450, 600, 750], start=1):
        _put_text(page, x, 720, str(i))
    for ch, y in [("А", 650), ("Б", 500), ("В", 350), ("Г", 200)]:
        _put_text(page, 80, y, ch)

    # Серая зона фундаментной плиты t=1200 (200..480 x 200..600)
    sh = page.new_shape()
    sh.draw_rect(pymupdf.Rect(200, 200, 480, 600))
    sh.finish(color=(0, 0, 0), fill=(0.8, 0.8, 0.8), width=0.96)
    # Незалитая зона фундаментной плиты t=600 (480..720 x 200..600) — только внешний контур!
    sh.draw_rect(pymupdf.Rect(480, 200, 720, 600))
    sh.finish(color=(0, 0, 0), width=0.96)
    sh.commit()

    _put_text(page, 310, 380, "-9.900", 9)
    _put_text(page, 310, 395, "t=1200", 9)
    _put_text(page, 580, 380, "-9.900", 9)
    _put_text(page, 580, 395, "t=600", 9)

    doc.save(str(pdf))
    doc.close()

    scale_path = _write_scale_100(tmp_path / "scale.json")
    data = extract_pages(pdf, [1], {1: scale_path}, None)
    pg = data["pages"][0]
    assert pg["status"] == STATUS_OK
    assert pg["diagnostics"]["unfilled_foundation_zones"] == 1
    f_els = [e for e in pg["elements"] if e["class"] == "foundation"]
    assert len(f_els) == 2
    t_vals = sorted(e["details"]["t_mm"] for e in f_els)
    assert t_vals == [600, 1200]
