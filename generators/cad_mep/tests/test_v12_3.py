"""cad_mep.v12.3: слой шахт DXF (09_ШАХТЫ) и изоляция сбоя поиска машино-мест."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ezdxf.document import Drawing
from ezdxf.filemanagement import new as new_dxf
from ezdxf.filemanagement import readfile
from shapely.geometry import Polygon, box

from cad_mep import dxfin, plan, rooms, zones
from cad_mep.errors import MepError
from cad_mep.labels import Labels, ShaftLabel, Word
from cad_mep.params import load_params
from cad_mep.raster import Grid
from cad_mep.zones import ZoneArgs, extract_zones
from tests import synth

PARAMS = load_params(None)
LAYER = "09_ШАХТЫ"
APPID = "AR_PLAN_PASS"


def _doc() -> Drawing:
    doc = new_dxf("R2018")
    doc.appids.new(APPID)
    doc.layers.new(LAYER)
    return doc


def _add_ring(
    doc: Drawing,
    ring: list[tuple[float, float]],
    role: str | None,
    words: tuple[str, ...] = (),
    layer: str = LAYER,
) -> None:
    e = doc.modelspace().add_lwpolyline(ring, close=True, dxfattribs={"layer": layer})
    if role is not None:
        e.set_xdata(APPID, [(1000, role), (1071, 7), *[(1000, f"label={w}") for w in words]])


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# --- wall_points ------------------------------------------------------------------------------


def test_wall_points_skips_shaft_layer_in_fallback_mode() -> None:
    doc = _doc()
    _add_ring(doc, _rect(0, 0, 1000, 1000), "shafts", ("ОВ",))  # контур шахты — не опора привязки
    _add_ring(doc, _rect(5000, 5000, 6000, 6000), None, layer="СТЕНЫ_ИНОЕ")
    pts, by_name = dxfin.wall_points(doc, PARAMS)
    assert not by_name  # слоёв стен по именам нет: запасной режим по всем полилиниям
    assert pts.shape == (4, 2)
    assert float(pts.min()) == 5000.0  # вершин слоя шахт среди точек нет


# --- shaft_polys ------------------------------------------------------------------------------


def test_shaft_polys_labels_holes_and_shift() -> None:
    doc = _doc()
    _add_ring(doc, _rect(1000, 2000, 3000, 4000), "shafts", ("ОВ", "ВК"))
    _add_ring(doc, _rect(1500, 2500, 2000, 3000), "hole")
    out = dxfin.shaft_polys(doc, PARAMS, (1000.0, 2000.0))
    assert len(out) == 1
    sh = out[0]
    assert sh.labels == ("ОВ", "ВК")
    assert sh.poly.bounds == (0.0, 0.0, 2000.0, 2000.0)  # сдвиг вычтен
    assert sh.poly.area == pytest.approx(2000.0 * 2000.0 - 500.0 * 500.0)  # отверстие вычтено
    assert not sh.poly.contains(box(600, 600, 800, 800).centroid)


def test_shaft_polys_without_xdata_and_other_layers() -> None:
    doc = _doc()
    _add_ring(doc, _rect(0, 0, 600, 600), None)  # XDATA нет: внешний контур без меток
    _add_ring(doc, _rect(9000, 9000, 9600, 9600), "shafts", ("ВК",), layer="02_МОНОЛИТ")
    out = dxfin.shaft_polys(doc, PARAMS, (0.0, 0.0))
    assert [(s.labels, s.poly.area) for s in out] == [((), 360000.0)]


def test_shaft_polys_hole_goes_to_smallest_containing_shell() -> None:
    doc = _doc()
    _add_ring(doc, _rect(0, 0, 4000, 4000), "shafts")
    _add_ring(doc, _rect(1000, 1000, 2000, 2000), "shafts", ("ОВ",))
    _add_ring(doc, _rect(1200, 1200, 1400, 1400), "hole")
    big, small = sorted(dxfin.shaft_polys(doc, PARAMS, (0.0, 0.0)), key=lambda s: -s.poly.area)
    assert big.poly.area == 4000.0 * 4000.0
    assert small.poly.area == pytest.approx(1000.0 * 1000.0 - 200.0 * 200.0)


# --- _link_shafts -----------------------------------------------------------------------------

STEP = 100.0


def _link_inputs(
    systems: list[tuple[str, tuple[float, float]]],
) -> tuple[Labels, dict[int, rooms.Comp], np.ndarray, Grid]:
    """Область растра 1: клетки 10..14 (500 x 500 мм, 0,25 м²) в сетке 100 мм."""
    gr = Grid(STEP, 40, 40)
    lab = np.zeros((40, 40), dtype=np.int32)
    lab[10:15, 10:15] = 1
    comp = rooms.Comp(1, 0.25, (1250.0, 1250.0), (1000.0, 1000.0, 1500.0, 1500.0))
    labels = Labels()
    for text, (x, y) in systems:
        w = Word(text, x - 50, y - 50, x + 50, y + 50, (0.0, 0.0, 0.0, 0.0))
        labels.shafts.append(ShaftLabel(w, [text]))
    return labels, {1: comp}, lab, gr


def test_link_shafts_dxf_contour_wins_over_raster_bbox() -> None:
    labels, comps, lab, gr = _link_inputs([("ОВ", (1250.0, 1250.0))])
    poly = box(900, 900, 1800, 1700)
    sh = rooms._link_shafts(labels, comps, lab, gr, PARAMS, [dxfin.DxfShaft(poly, ("ОВ",))])[0]
    assert sh.contour_status == "dxf" and sh.has_contour
    assert sh.contour is poly and sh.area_m2 == pytest.approx(0.72)
    assert sh.comp == 1  # помещение по растру сохранено: от него считается выход в МОП
    assert comps[1].shaft_labels == [labels.shafts[0]]


def test_link_shafts_without_dxf_keeps_raster_behaviour() -> None:
    labels, comps, lab, gr = _link_inputs([("ОВ", (1250.0, 1250.0))])
    sh = rooms._link_shafts(labels, comps, lab, gr, PARAMS, [])[0]
    assert sh.contour_status == "found" and sh.has_contour
    assert sh.contour is not None and sh.contour.bounds == (1000.0, 1000.0, 1500.0, 1500.0)
    assert sh.area_m2 == 0.25


def test_link_shafts_dxf_snaps_label_outside_and_skips_far_contour() -> None:
    near = box(2000, 2000, 2400, 2400)  # подпись в 300 мм от контура: в пределах 600 мм
    labels, comps, lab, gr = _link_inputs([("ВК", (1700.0, 2200.0)), ("ОВ", (1250.0, 1250.0))])
    shafts = rooms._link_shafts(labels, comps, lab, gr, PARAMS, [dxfin.DxfShaft(near, ())])
    assert [s.contour_status for s in shafts] == ["dxf", "found"]
    assert shafts[0].comp is None  # растровой области у контура DXF нет: помещение не определено
    assert shafts[0].centroid == pytest.approx((2200.0, 2200.0))


def test_link_shafts_contour_goes_to_nearest_label_when_both_outside() -> None:
    contour = box(2000, 2000, 2400, 2400)
    labels, comps, lab, gr = _link_inputs([("ОВ", (1600.0, 2200.0)), ("ВК", (1850.0, 2200.0))])
    shafts = rooms._link_shafts(labels, comps, lab, gr, PARAMS, [dxfin.DxfShaft(contour, ())])
    assert shafts[0].contour_status == "not_found"  # дальняя подпись — прежнее поведение
    assert shafts[1].contour_status == "dxf"  # ближняя забирает контур


def test_link_shafts_labels_inside_share_contour() -> None:
    contour = box(2000, 2000, 2800, 2800)
    labels, comps, lab, gr = _link_inputs([("ОВ", (2200.0, 2200.0)), ("ВК", (2500.0, 2500.0))])
    shafts = rooms._link_shafts(labels, comps, lab, gr, PARAMS, [dxfin.DxfShaft(contour, ())])
    assert [s.contour_status for s in shafts] == ["dxf", "dxf"]


def test_link_shafts_never_creates_shaft_without_pdf_label() -> None:
    labels, comps, lab, gr = _link_inputs([])
    shafts = rooms._link_shafts(
        labels, comps, lab, gr, PARAMS, [dxfin.DxfShaft(box(0, 0, 500, 500), ("ОВ",))]
    )
    assert shafts == []


def test_link_shafts_big_dxf_contour_is_ignored() -> None:
    labels, comps, lab, gr = _link_inputs([("ОВ", (1250.0, 1250.0))])
    big = Polygon(_rect(0, 0, 5000, 5000))  # 25 м² > shaft_max_area_m2
    sh = rooms._link_shafts(labels, comps, lab, gr, PARAMS, [dxfin.DxfShaft(big, ())])[0]
    assert sh.contour_status == "found"


# --- сквозной: контур DXF в синтетическом этаже -----------------------------------------------


def _shafts_by_status(folder: Path, with_layer: bool) -> list[rooms.Shaft]:
    floor = synth.build_floor()
    files = synth.write_inputs(floor, folder)
    if with_layer:
        doc = readfile(str(files["dxf"]))
        doc.appids.new(APPID)
        doc.layers.new(LAYER)
        sx, sy = synth.SHIFT
        for x0, y0, x1, y1 in floor.shaft_inner:
            ring = _rect(x0 + sx, y0 + sy, x1 + sx, y1 + sy)
            _add_ring(doc, ring, "shafts", ("ОВ",))
        doc.saveas(str(files["dxf"]))
    pl = plan.open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    return plan.build_plan_model(pl).model.shafts


def test_plan_model_uses_shaft_layer_and_keeps_tie(tmp_path: Path) -> None:
    base = _shafts_by_status(tmp_path / "base", False)
    with_dxf = _shafts_by_status(tmp_path / "dxf", True)
    assert {s.contour_status for s in base} <= {"found", "not_found"}
    assert len(with_dxf) == len(base)
    dxf = [s for s in with_dxf if s.contour_status == "dxf"]
    assert dxf, "ни одна шахта не получила контур слоя 09_ШАХТЫ"
    for s in dxf:
        assert s.contour is not None and s.contour.area / 1e6 == pytest.approx(s.area_m2)


# --- изоляция сбоя поиска мест ----------------------------------------------------------------


def _zone_args(folder: Path) -> ZoneArgs:
    floor, _ = synth.build_zones_floor()
    files = synth.write_inputs(floor, folder)
    out = folder / "zones.json"
    return ZoneArgs(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None, out)


def test_extract_zones_survives_parking_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> dict[str, object]:
        raise RuntimeError("сбой чтения путей")

    monkeypatch.setattr(zones, "find_parking", boom)
    result = extract_zones(_zone_args(tmp_path))
    assert result["zones"]  # квартиры построены как обычно
    assert result["parking_spaces"] == []
    assert result["warnings"] == ["поиск машино-мест не выполнен: RuntimeError: сбой чтения путей"]


def test_extract_zones_without_failure_has_empty_warnings(tmp_path: Path) -> None:
    assert extract_zones(_zone_args(tmp_path))["warnings"] == []


def test_parking_failure_keeps_original_frame_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mismatch(*_a: object, **_k: object) -> plan.PlanInput:
        raise MepError("frame_mismatch", "контуры не совпали")

    def boom(*_a: object, **_k: object) -> dict[str, object]:
        raise RuntimeError("сбой")

    monkeypatch.setattr(zones, "open_plan", mismatch)
    monkeypatch.setattr(zones, "find_parking", boom)
    with pytest.raises(MepError) as exc:
        extract_zones(_zone_args(tmp_path))
    assert exc.value.code == "frame_mismatch"


def test_parking_mep_error_is_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bad(*_a: object, **_k: object) -> dict[str, object]:
        raise MepError("pdf_unreadable", "нет файла")

    monkeypatch.setattr(zones, "find_parking", bad)
    with pytest.raises(MepError) as exc:
        extract_zones(_zone_args(tmp_path))
    assert exc.value.code == "pdf_unreadable"
