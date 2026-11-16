"""Фасады на синтетических листах: виды, оси, отметки, привязка, этажи, окна, растровый вид."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest

from cad_facades.axes import SUBSCRIPT
from cad_facades.errors import FacadesError
from cad_facades.marks import parse_value
from cad_facades.pipeline import extract_facades
from cad_facades.views import components
from tests.synth import FLOOR_MM, HEAD_MM, SILL_MM, WINDOWS_U_MM, K, make_pdf

View = dict[str, object]


def _views(path: Path, pages: list[int] | None = None) -> list[View]:
    data = extract_facades(path, pages, None)
    return cast(list[View], data["views"])


def _issues(path: Path) -> list[str]:
    data = extract_facades(path, None, None)
    return [str(cast(dict[str, object], i)["code"]) for i in cast(list[object], data["issues"])]


def _windows(view: View) -> list[dict[str, int]]:
    return cast(list[dict[str, int]], view["windows"])


def test_parse_value() -> None:
    assert parse_value("+12,350") == 12350
    assert parse_value("±0,000") == 0
    assert parse_value("-0,300") == -300
    assert parse_value("6.460") == 6460
    assert parse_value("12350") is None


def test_subscript_digits_map_to_plain_digits() -> None:
    assert "1₄".translate(SUBSCRIPT) == "14"


def test_components_split_separate_blobs() -> None:
    occ = np.zeros((6, 9), dtype=np.bool_)
    occ[1:3, 1:3] = True
    occ[3:5, 6:8] = True
    occ[2, 2:4] = True
    assert sorted(components(occ)) == [(1, 1, 2, 3), (3, 6, 4, 7)]


def test_vector_view_axes_scale_and_title(tmp_path: Path) -> None:
    [view] = _views(make_pdf(tmp_path / "f.pdf", [["vector"]]))
    assert (view["title"], view["axis_from"], view["axis_to"]) == ("Фасад в осях 1-3", "1", "3")
    assert view["body"] == "vector"
    scale = cast(dict[str, object], view["scale"])
    assert scale["status"] == "fitted" and scale["marks_used"] == 4
    assert abs(cast(float, scale["mm_per_pt"]) - K) < 0.05
    axes = cast(list[dict[str, object]], view["axes"])
    assert [a["label"] for a in axes] == ["1", "2", "3"]
    assert all(
        abs(cast(int, a["u_mm"]) - u) <= 20 for a, u in zip(axes, (0, 6000, 12000), strict=True)
    )
    marks = cast(list[dict[str, object]], view["marks"])
    absolute = [m for m in marks if m["value_mm"] == 127140]
    assert absolute and absolute[0]["used"] is False


def test_vector_view_windows_heights_and_positions(tmp_path: Path) -> None:
    [view] = _views(make_pdf(tmp_path / "f.pdf", [["vector"]]))
    windows = _windows(view)
    assert len(windows) == 6
    for w in windows:
        floor = round((w["z_bottom_mm"] - SILL_MM) / FLOOR_MM)
        assert abs(w["z_bottom_mm"] - (floor * FLOOR_MM + SILL_MM)) <= 20
        assert abs(w["z_top_mm"] - (floor * FLOOR_MM + HEAD_MM)) <= 20
        assert w["cells"] == 2
    spans = sorted({(round(w["u0_mm"] / 100), round(w["u1_mm"] / 100)) for w in windows})
    assert spans == sorted({(u0 // 100, u1 // 100) for u0, u1 in WINDOWS_U_MM})


def test_axis_bubbles_from_half_arcs_with_section_index(tmp_path: Path) -> None:
    [view] = _views(make_pdf(tmp_path / "f.pdf", [["split"]]))
    axes = cast(list[dict[str, object]], view["axes"])
    assert [(a["label"], a["label_full"]) for a in axes] == [("1", "14"), ("2", "24"), ("3", "34")]
    assert "facade_axis_from_missing" not in _issues(tmp_path / "f.pdf")


def test_open_sash_without_hatch_still_joins_the_window(tmp_path: Path) -> None:
    [view] = _views(make_pdf(tmp_path / "f.pdf", [["open"]]))
    windows = _windows(view)
    assert len(windows) == 6 and all(w["cells"] == 2 and w["sash"] >= 2 for w in windows)


def test_floor_labels(tmp_path: Path) -> None:
    [view] = _views(make_pdf(tmp_path / "f.pdf", [["vector"]]))
    floors = cast(list[dict[str, object]], view["floors"])
    assert [f["floor"] for f in floors] == [1, 2, 3]
    z1 = cast(int, floors[0]["label_z_mm"])
    assert abs(z1 - FLOOR_MM / 2) <= 300


def test_marks_without_tips_give_text_only_scale_and_no_windows(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "f.pdf", [["notips"]])
    [view] = _views(path)
    assert cast(dict[str, object], view["scale"])["status"] == "text_only"
    assert _windows(view) == []
    assert "facade_scale_text_only" in _issues(path)


def test_raster_view_reads_marks_only(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "f.pdf", [["raster"]])
    [view] = _views(path)
    assert view["body"] == "raster"
    assert (view["axis_from"], view["axis_to"]) == ("1", "13")
    assert _windows(view) == []
    values = sorted(cast(int, m["value_mm"]) for m in cast(list[dict[str, object]], view["marks"]))
    assert values == [0, 2400, 3000, 5400, 6000, 8400, 9000]
    codes = _issues(path)
    assert "facade_raster" in codes and "facade_scale_text_only" in codes


def test_sheet_list_rows_are_not_facade_views(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "f.pdf", [["sheetlist"], ["vector"]])
    views = _views(path)
    assert [v["page_index"] for v in views] == [1]


def test_two_views_on_one_sheet(tmp_path: Path) -> None:
    views = _views(make_pdf(tmp_path / "f.pdf", [["vector", "vector2"]]))
    assert [v["axis_from"] for v in views] == ["1", "3"]
    assert all(len(_windows(v)) == 6 for v in views)
    assert all(cast(dict[str, object], v["scale"])["marks_used"] == 4 for v in views)


def test_section_next_to_facade_is_not_a_facade(tmp_path: Path) -> None:
    views = _views(make_pdf(tmp_path / "f.pdf", [["vector", "section"]]))
    assert [v["title"] for v in views] == ["Фасад в осях 1-3"]


def test_rotated_sheet(tmp_path: Path) -> None:
    for rotation in (90, 270):
        [view] = _views(make_pdf(tmp_path / f"f{rotation}.pdf", [["vector"]], rotation=rotation))
        scale = cast(dict[str, object], view["scale"])
        assert scale["status"] == "fitted" and abs(cast(float, scale["mm_per_pt"]) - K) < 0.05
        assert len(_windows(view)) == 6
        assert [a["label"] for a in cast(list[dict[str, object]], view["axes"])] == ["1", "2", "3"]


def test_explicit_pages_and_bad_page(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "f.pdf", [["vector"], ["raster"]])
    assert [v["page_index"] for v in _views(path, [1])] == [1]
    with pytest.raises(FacadesError) as err:
        extract_facades(path, [5], None)
    assert err.value.code == "bad_page"


def test_no_facades(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "f.pdf", [["section"]])
    with pytest.raises(FacadesError) as err:
        extract_facades(path, None, None)
    assert err.value.code == "facades_not_found"
