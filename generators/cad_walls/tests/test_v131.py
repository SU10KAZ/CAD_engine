"""cad_walls v1.31: остекление, стены подсказки без номинала легенды, утеплитель ИИ - кладка."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from ezdxf.document import Drawing
from shapely.geometry import Polygon

from tests import synth
from tests.test_legend import HEADING, Item, make_page

GLAZING_LAYER = "04_ОСТЕКЛЕНИЕ_ПО_КЛАССУ_ИИ"
HINT_LAYER = "01_КЛАДКА_ПО_ПОДСКАЗКЕ"
INSULATION_LAYER = "05_УТЕПЛИТЕЛЬ"
INSULATION_AI_LAYER = "05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ"
AS_MASONRY_LAYER = "05_УТЕПЛИТЕЛЬ_КАК_КЛАДКА"
LEGEND_80_190: list[Item] = [
    (400, 300, HEADING, None),
    (430, 330, "Перегородки из пазогребневых плит 80 мм", None),
    (430, 360, "Перегородки из газобетонных блоков 190 мм", None),
]

Item2 = dict[str, object]


def _items(doc: dict[str, object], key: str) -> list[Item2]:
    return cast(list[Item2], doc[key])


def _codes(doc: dict[str, object]) -> list[str]:
    checks = cast(dict[str, object], doc["checks"])
    return [str(w["code"]) for w in cast(list[Item2], checks["warnings"])]


def _shell(doc: dict[str, object]) -> Polygon:
    slab = cast(dict[str, object], doc["slab"])
    ring = cast(list[list[float]], slab["shell"])
    return Polygon([(p[0], p[1]) for p in ring])


# --- плита и остекление -------------------------------------------------------------------


def _corner_floor(with_glazing: bool) -> Drawing:
    """Этаж 10 x 8 м, стены 200 мм; юго-восточный угол 1800 x 1800 - только остекление (110 мм)."""
    doc, msp = synth.new_doc()
    add = synth.add_rect
    add(msp, synth.MASONRY, 0, 7800, 10000, 8000)  # север
    add(msp, synth.MASONRY, 0, 0, 200, 8000)  # запад
    add(msp, synth.MASONRY, 0, 0, 8200, 200)  # юг до окна
    add(msp, synth.MASONRY, 9800, 1800, 10000, 8000)  # восток от окна
    if with_glazing:
        add(msp, GLAZING_LAYER, 8200, 0, 10000, 110)  # южная полоса окна
        add(msp, GLAZING_LAYER, 9890, 0, 10000, 1800)  # восточная полоса окна
    return doc


def test_glazing_not_in_slab_contour(tmp_path: Path) -> None:
    """Остекление не входит в контур плиты: кайма раздувала плиту, углы не закрывала (v1.31)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    without = synth.run(tmp_path / "a", _corner_floor(False))
    with_gl = synth.run(tmp_path / "b", _corner_floor(True))
    assert _shell(with_gl).equals(_shell(without))
    # остекление - не конструкция: ни в constructions, ни в итогах, ни в площади заливки
    assert len(_items(with_gl, "constructions")) == len(_items(without, "constructions"))
    checks_with = cast(dict[str, object], with_gl["checks"])
    checks_without = cast(dict[str, object], without["checks"])
    assert checks_with["area_union_mm2"] == checks_without["area_union_mm2"]
    assert with_gl["totals"] == without["totals"]


def _items_checks(doc: dict[str, object]) -> list[Item2]:
    return cast(list[Item2], cast(dict[str, object], doc["checks"])["warnings"])


def test_glazing_array(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 200)
    synth.add_rect(msp, GLAZING_LAYER, 1000, 3000, 3000, 3110)  # 110 x 2000
    synth.add_rect(msp, GLAZING_LAYER, 5000, 3000, 5110, 4500)  # 110 x 1500, вертикально
    out = synth.run(tmp_path, doc)
    glazing = _items(out, "glazing")
    assert [round(float(cast(float, g["length_mm"]))) for g in glazing] == [2000, 1500]
    assert all(abs(float(cast(float, g["thickness_measured_mm"])) - 110) < 0.5 for g in glazing)
    first = glazing[0]
    assert first["kind"] == "glazing"
    assert first["id"] == "gl1"
    assert first["source_layers"] == [GLAZING_LAYER]
    assert set(cast(dict[str, object], first["polygon"])) == {"shell", "holes"}
    assert len(_items(out, "constructions")) == 1  # остекление - не конструкция


def test_without_glazing_layer_array_empty(tmp_path: Path) -> None:
    doc = synth.run(tmp_path, _corner_floor(False))
    assert doc["glazing"] == []


# --- стены из подсказки правщика -----------------------------------------------------------


def _hint_doc() -> Drawing:
    """Стена 190 и полосы на слое подсказки: 110 (остекление, парапет) и 80 (есть в легенде)."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 190)
    synth.add_rect(msp, HINT_LAYER, 0, 1000, 2000, 1110)  # 110 x 2000: нет в легенде
    synth.add_rect(msp, HINT_LAYER, 3000, 1000, 5000, 1080)  # 80 x 2000: есть в легенде
    synth.add_rect(msp, synth.MASONRY, 8000, 1000, 10000, 1110)  # 110 на обычном слое: остаётся
    return doc


def test_hint_wall_without_legend_nominal_is_rejected(tmp_path: Path) -> None:
    pdf = make_page(tmp_path / "legend.pdf", LEGEND_80_190)
    doc = synth.run(tmp_path, _hint_doc(), pdf, 0)
    rejected = _items(doc, "ai_rejected")
    assert [
        (round(float(cast(float, r["thickness_measured_mm"]))), r["reason"]) for r in rejected
    ] == [(110, "hint_not_in_legend")]
    kept = sorted(
        round(float(cast(float, c["thickness_measured_mm"]))) for c in _items(doc, "constructions")
    )
    assert kept == [80, 110, 190]  # 110 на обычном слое не от подсказки
    codes = _codes(doc)
    assert "hint_wall_not_in_legend" in codes
    assert "ai_class_masonry_rejected" not in codes
    hint80 = next(
        c
        for c in _items(doc, "constructions")
        if round(float(cast(float, c["thickness_measured_mm"]))) == 80
    )
    assert hint80["thickness_nominal_mm"] == 80
    assert HINT_LAYER in cast(list[str], hint80["source_layers"])


def test_hint_wall_without_legend_stays(tmp_path: Path) -> None:
    doc = synth.run(tmp_path, _hint_doc())
    assert doc["ai_rejected"] == []
    kept = sorted(
        round(float(cast(float, c["thickness_measured_mm"]))) for c in _items(doc, "constructions")
    )
    assert kept == [80, 110, 110, 190]
    assert "hint_wall_not_in_legend" not in _codes(doc)


# --- утеплитель по классу ИИ толщиной кладки легенды ----------------------------------------


def _insulation_doc(layer: str = INSULATION_AI_LAYER) -> Drawing:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 80)
    synth.add_rect(msp, layer, 0, 1000, 2000, 1190)  # 190 x 2000: толщина кладки легенды
    synth.add_rect(msp, layer, 4000, 1000, 6000, 1050)  # 50 x 2000: утеплитель
    return doc


def test_ai_insulation_with_legend_thickness_becomes_masonry(tmp_path: Path) -> None:
    pdf = make_page(tmp_path / "legend.pdf", LEGEND_80_190)
    doc = synth.run(tmp_path, _insulation_doc(), pdf, 0)
    insulation = _items(doc, "insulation")
    assert len(insulation) == 1
    assert abs(float(cast(float, insulation[0]["thickness_measured_mm"])) - 50) < 0.5
    masonry = [c for c in _items(doc, "constructions") if c["kind"] == "masonry"]
    moved = [c for c in masonry if AS_MASONRY_LAYER in cast(list[str], c["source_layers"])]
    assert len(moved) == 1
    assert moved[0]["thickness_nominal_mm"] == 190
    assert abs(float(cast(float, moved[0]["thickness_measured_mm"])) - 190) < 0.5
    warn = next(w for w in _items_checks(doc) if w["code"] == "insulation_reclassified_masonry")
    assert "1 шт." in str(warn["message"])
    assert "2.0 м" in str(warn["message"])


def test_engine_insulation_is_never_reclassified(tmp_path: Path) -> None:
    """Слой 05_УТЕПЛИТЕЛЬ (собственное распознавание движка): полоса 190 мм остаётся утеплителем."""
    pdf = make_page(tmp_path / "legend.pdf", LEGEND_80_190)
    doc = synth.run(tmp_path, _insulation_doc(INSULATION_LAYER), pdf, 0)
    assert len(_items(doc, "insulation")) == 2
    assert "insulation_reclassified_masonry" not in _codes(doc)
    for c in _items(doc, "constructions"):
        assert AS_MASONRY_LAYER not in cast(list[str], c["source_layers"])


def test_ai_insulation_without_legend_stays(tmp_path: Path) -> None:
    doc = synth.run(tmp_path, _insulation_doc())
    assert len(_items(doc, "insulation")) == 2
    assert "insulation_reclassified_masonry" not in _codes(doc)
    for c in _items(doc, "constructions"):
        assert AS_MASONRY_LAYER not in cast(list[str], c["source_layers"])


def test_thin_ai_insulation_matching_legend_thickness_stays(tmp_path: Path) -> None:
    """80 мм есть в легенде, но тоньше `insulation_as_masonry_min_mm`: утеплитель."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 190)
    synth.add_rect(msp, INSULATION_AI_LAYER, 0, 1000, 2000, 1080)
    pdf = make_page(tmp_path / "legend.pdf", LEGEND_80_190)
    out = synth.run(tmp_path, doc, pdf, 0)
    assert len(_items(out, "insulation")) == 1
    assert "insulation_reclassified_masonry" not in _codes(out)


def test_engine_and_ai_insulation_both_in_array(tmp_path: Path) -> None:
    """Оба слоя утеплителя попадают в insulation[]; 190 мм движка не трогается рядом со слоем ИИ."""
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 6000, 80)
    synth.add_rect(msp, INSULATION_LAYER, 0, 1000, 2000, 1190)  # движок, 190: утеплитель
    synth.add_rect(msp, INSULATION_AI_LAYER, 4000, 1000, 6000, 1190)  # ИИ, 190: кладка
    pdf = make_page(tmp_path / "legend.pdf", LEGEND_80_190)
    out = synth.run(tmp_path, doc, pdf, 0)
    insulation = _items(out, "insulation")
    assert len(insulation) == 1
    assert abs(float(cast(float, insulation[0]["thickness_measured_mm"])) - 190) < 0.5
    moved = [
        c
        for c in _items(out, "constructions")
        if AS_MASONRY_LAYER in cast(list[str], c["source_layers"])
    ]
    assert len(moved) == 1
