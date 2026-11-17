"""cad_walls.v1.16 (ревью 2026-11-16): предел колонны, чистка выхода, номиналы по легенде, сверка.

Предел размера колонны, отброс обрывков и валидные кольца, номинал кладки только из легенды листа,
сверка классов толщины в классах контроля движка, отметка заголовка на соседней строке.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from ezdxf.document import Drawing
from shapely.geometry import Polygon

from cad_walls.heights import resolve_heights
from cad_walls.params import load_params
from cad_walls.pipeline import Args, _out_shape, _rounded, build
from tests import synth
from tests.test_legend import HEADING, Item, make_page

Obj = dict[str, object]


def _build(
    tmp_path: Path,
    doc: Drawing,
    pdf: Path | None = None,
    control: Path | None = None,
) -> Obj:
    path = tmp_path / "plan.dxf"
    doc.saveas(str(path))
    args = Args(
        dxf=path,
        params=None,
        out=tmp_path / "walls.json",
        pdf=pdf,
        page=None if pdf is None else 0,
        control=control,
    )
    return build(args).document


def _cons(doc: Obj) -> list[Obj]:
    return cast(list[Obj], doc["constructions"])


def _warnings(doc: Obj, code: str) -> list[str]:
    checks = cast(Obj, doc["checks"])
    return [str(w["message"]) for w in cast(list[Obj], checks["warnings"]) if w["code"] == code]


def _f(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


# --- предел размера колонны ------------------------------------------------------------------


def test_huge_monolith_block_is_not_a_column(tmp_path: Path) -> None:
    """Штрихованная область 11,25 x 16,8 м (189 м²) — не колонна: monolith_wall без номинала."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 29151, 2200, 40401, 19000)
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 400, 400)  # обычная колонна 400 x 400
    out = _build(tmp_path, doc)
    by_area = sorted(_cons(out), key=lambda c: _f(c["area_plan_mm2"]))
    column, block = by_area[0], by_area[1]
    assert (column["kind"], column["thickness_nominal_mm"]) == ("monolith_column", 400)
    assert block["kind"] == "monolith_wall"
    assert (block["thickness_nominal_mm"], block["thickness_status"]) == (None, "check")
    found = _warnings(out, "column_too_large")
    assert len(found) == 1
    assert str(block["id"]) in found[0]
    assert "189.00 м²" in found[0] and "bbox [29151, 2200, 40401, 19000]" in found[0]
    assert "16800 мм" in found[0]


def test_column_side_limit_from_params(tmp_path: Path) -> None:
    """Сторона 1500 мм — ещё колонна, 1600 мм — уже нет; пороги — параметры."""
    p = load_params()
    assert (p.num("column_max_side_mm"), p.num("column_max_area_mm2")) == (1500, 4_000_000)
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MONOLITH, 0, 0, 1500, 1000)
    synth.add_rect(msp, synth.MONOLITH, 5000, 0, 6600, 1000)
    out = _build(tmp_path, doc)
    kinds = {round(_f(c["bbox"][0] if isinstance(c["bbox"], list) else 0)): c for c in _cons(out)}
    assert kinds[0]["kind"] == "monolith_column"
    assert kinds[5000]["kind"] == "monolith_wall"
    assert kinds[5000]["thickness_status"] == "check"
    assert len(_warnings(out, "column_too_large")) == 1


# --- чистка выхода ---------------------------------------------------------------------------


def _valid_rings(doc: Obj) -> None:
    for key in ("constructions", "frame_partitions"):
        for c in cast(list[Obj], doc[key]):
            poly = cast(dict[str, list[list[list[float]]] | list[list[float]]], c["polygon"])
            shape = Polygon(
                cast(list[list[float]], poly["shell"]),
                cast(list[list[list[float]]], poly["holes"]),
            )
            assert shape.is_valid, (c["id"], key)
            assert shape.area >= 100.0, (c["id"], key)
            assert _f(c["area_plan_mm2"]) >= 100.0


def test_hatch_scrap_is_not_a_construction(tmp_path: Path) -> None:
    """Обрывок штриховки 5 x 5 мм (25 мм²) в конструкции не попадает."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 200)
    synth.add_rect(msp, synth.MASONRY, 7895.7, 100, 7900.7, 105)
    synth.add_rect(msp, synth.MONOLITH, 9000, 0, 9005, 5)
    out = _build(tmp_path, doc)
    assert [c["kind"] for c in _cons(out)] == ["masonry"]
    assert load_params().num("min_construction_area_mm2") == 100
    _valid_rings(out)


def test_rounding_does_not_leave_invalid_rings(tmp_path: Path) -> None:
    """Шейка уже сетки 0,1 мм: после округления кольцо самопересекается — контур чинится."""
    bowtie = Polygon(
        [
            (0, 0),
            (1000, 0),
            (1000, 99.98),
            (1500, 99.98),
            (1500, 0),
            (2500, 0),
            (2500, 200),
            (1500, 200),
            (1500, 100.02),
            (1000, 100.02),
            (1000, 200),
            (0, 200),
        ]
    )
    assert bowtie.is_valid and not _rounded(bowtie).is_valid
    shape = _out_shape(bowtie)
    assert shape is not None and _rounded(shape).is_valid
    assert shape.area == pytest.approx(200_000, rel=0.01)  # наибольшая часть: одна из двух
    doc, msp = synth.new_doc()
    synth.add_poly(msp, synth.MASONRY, bowtie)
    synth.add_rect(msp, synth.MASONRY, 0, 1000, 3000, 1200)
    out = _build(tmp_path, doc)
    assert _cons(out)
    _valid_rings(out)


def test_valid_contour_is_written_as_before() -> None:
    """Валидный после округления контур не трогается: те же узлы, что в v1.15."""
    poly = Polygon([(0, 0), (3000.04, 0), (3000.04, 200.06), (0, 200.06)])
    shape = _out_shape(poly)
    assert shape is not None
    assert list(shape.exterior.coords) == list(Polygon(poly.exterior.coords).exterior.coords)


# --- номиналы кладки по легенде листа ----------------------------------------------------------

LEGEND_80_200: list[Item] = [
    (400, 300, HEADING, None),
    (430, 330, "Перегородки из гипсовых блоков 80 мм", None),
    (430, 360, "Стены из газобетонных блоков 200 мм", None),
]


def _thin_walls_doc() -> Drawing:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 76)  # 76 мм: ближе к 75, чем к 80
    synth.add_rect(msp, synth.MASONRY, 0, 1000, 3000, 1069)  # 69 мм: в допуске 12 мм от 80
    synth.add_rect(msp, synth.MASONRY, 0, 2000, 3000, 2250)  # 250 мм: в легенде нет
    return doc


def test_nominal_only_from_sheet_legend(tmp_path: Path) -> None:
    pdf = make_page(tmp_path / "legend.pdf", LEGEND_80_200)
    out = _build(tmp_path, _thin_walls_doc(), pdf=pdf)
    by_t = {round(_f(c["thickness_measured_mm"])): c for c in _cons(out)}
    assert by_t[76]["thickness_nominal_mm"] == 80
    assert by_t[69]["thickness_nominal_mm"] == 80
    # v1.17: стена 250 x 3000 вне легенды — номинал по измерению, с предупреждением
    assert (by_t[250]["thickness_nominal_mm"], by_t[250]["thickness_status"]) == (250, "matched")
    found = _warnings(out, "thickness_not_in_legend")
    assert len(found) == 1 and "кладка 250 мм: 1 шт." in found[0] and "80, 200 мм" in found[0]
    assert "номинал принят по измерению" in found[0]


def test_off_legend_scrap_is_not_reported(tmp_path: Path) -> None:
    """Обрезок вне легенды (короче трёх толщин, мельче 0,25 м²) — check без предупреждения."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 80)
    synth.add_rect(msp, synth.MASONRY, 0, 2000, 600, 2250)  # 250 x 600 мм, 0,15 м²
    out = _build(tmp_path, doc, pdf=make_page(tmp_path / "legend.pdf", LEGEND_80_200))
    by_t = {round(_f(c["thickness_measured_mm"])): c for c in _cons(out)}
    assert by_t[250]["thickness_status"] == "check"
    assert not _warnings(out, "thickness_not_in_legend")
    assert load_params().num("legend_gap_min_area_mm2") == 250_000


def test_global_nominals_without_legend(tmp_path: Path) -> None:
    """Легенды нет — запасной общий список: 76 мм остаётся 75, 250 мм получает 250."""
    out = _build(tmp_path, _thin_walls_doc())
    by_t = {round(_f(c["thickness_measured_mm"])): c for c in _cons(out)}
    assert by_t[76]["thickness_nominal_mm"] == 75
    assert by_t[69]["thickness_nominal_mm"] == 75
    assert by_t[250]["thickness_nominal_mm"] == 250
    assert not _warnings(out, "thickness_not_in_legend")


def test_legend_without_masonry_thickness_keeps_global_list(tmp_path: Path) -> None:
    """Легенда прочитана, но толщин кладки не даёт (только монолит) — общий список."""
    items: list[Item] = [
        (400, 300, HEADING, None),
        (430, 330, "Монолитные железобетонные конструкции", None),
    ]
    out = _build(tmp_path, _thin_walls_doc(), pdf=make_page(tmp_path / "legend.pdf", items))
    by_t = {round(_f(c["thickness_measured_mm"])): c for c in _cons(out)}
    assert by_t[76]["thickness_nominal_mm"] == 75


# --- сверка классов толщины с контролем движка ---------------------------------------------------


def _control(tmp_path: Path, classes: dict[str, float]) -> Path:
    names = {"80": 80, "100": 100, "200": 200, "undetermined": None}
    body = {
        "masonry_by_thickness": {
            "open_radii_mm": [45.0, 75.0, 125.0],
            "classes": {
                k: {"area_m2": classes.get(k, 0.0), "nominal_thickness_mm": nominal}
                for k, nominal in names.items()
            },
        }
    }
    path = tmp_path / "control.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_class_gate_compares_in_control_classes(tmp_path: Path) -> None:
    """Номиналы 75 и 120 и кусок без номинала — в классах контроля 80, 100 и 200: расхождения нет.

    До v1.16 класс искался по имени номинала: «75», «120» и «undetermined» в контроле пусты, а
    площадь классов 80/100/200 cad_walls была систематически ниже контроля.
    """
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 4000, 75)  # номинал 75 -> класс «80» (< 90)
    synth.add_rect(msp, synth.MASONRY, 0, 1000, 4000, 1120)  # номинал 120 -> класс «100»
    synth.add_rect(msp, synth.MASONRY, 0, 2000, 4000, 2225)  # 225 мм: номинала нет -> «200»
    control = _control(tmp_path, {"80": 0.3, "100": 0.48, "200": 0.9})
    out = _build(tmp_path, doc, control=control)
    assert sorted(str(c["thickness_nominal_mm"]) for c in _cons(out)) == ["120.0", "75.0", "None"]
    assert not _warnings(out, "class_area_mismatch")


def test_class_gate_boundary_wall_fits_either_class(tmp_path: Path) -> None:
    """Стена ровно 250 мм — на границе классов «200» и «undetermined»: годится любой."""
    for index, classes in enumerate(({"200": 1.0}, {"undetermined": 1.0})):
        doc, msp = synth.new_doc()
        synth.add_rect(msp, synth.MASONRY, 0, 0, 4000, 250)
        work = tmp_path / str(index)
        work.mkdir()
        out = _build(work, doc, control=_control(work, classes))
        assert not _warnings(out, "class_area_mismatch")


def test_class_gate_warns_on_real_deviation(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 200)  # 1,0 м² в классе «200»
    out = _build(tmp_path, doc, control=_control(tmp_path, {"200": 0.7, "100": 0.3}))
    found = _warnings(out, "class_area_mismatch")
    assert len(found) == 2
    assert any("класс 200 (150–250 мм)" in m and "+42.86%" in m for m in found)
    assert any("класс 100 (90–150 мм)" in m and "-100.00%" in m for m in found)
    assert load_params().num("class_area_tol") == 0.02


def test_class_gate_allows_masonry_monolith_overlap(tmp_path: Path) -> None:
    """Перекрытие кладки монолитом отдано монолиту: контроль больше на эту площадь — не ошибка."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 200)
    synth.add_rect(msp, synth.MONOLITH, 4000, 0, 6000, 200)  # 0,2 м² кладки под монолитом
    out = _build(tmp_path, doc, control=_control(tmp_path, {"200": 1.0}))
    assert not _warnings(out, "class_area_mismatch")
    assert _warnings(out, "masonry_monolith_overlap")


def test_class_gate_control_without_radii_is_unreadable(tmp_path: Path) -> None:
    path = tmp_path / "control.json"
    body = {"masonry_by_thickness": {"classes": {"200": {"area_m2": 1.0}}}}
    path.write_text(json.dumps(body), encoding="utf-8")
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 5000, 200)
    out = _build(tmp_path, doc, control=path)
    assert _warnings(out, "class_area_control_unreadable")


# --- отметка заголовка на соседней строке ---------------------------------------------------------


def test_title_mark_on_next_line_is_read(tmp_path: Path) -> None:
    pdf = synth.make_stamp_title_pdf(tmp_path / "tech.pdf", "+10,350")
    blocks = synth.text_blocks(pdf)
    assert not any("отм." in b and "+10,350" in b for b in blocks)  # отметка — отдельный блок
    h = resolve_heights(pdf, 0, load_params())
    title = cast(Obj, h["title"])
    assert title["kind"] == "technical" and title["marks_mm"] == [10350]
    assert h["floor_elevation_mm"] == 10350
    assert h["elevation_status"] == "observed"


def test_title_without_mark_below_stays_missing(tmp_path: Path) -> None:
    h = resolve_heights(synth.make_stamp_title_pdf(tmp_path / "tech.pdf", None), 0, load_params())
    assert cast(Obj, h["title"])["marks_mm"] == []
    assert h["floor_elevation_mm"] is None and h["elevation_status"] == "missing"
