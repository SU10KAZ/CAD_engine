"""cad_mep.v12.2: красный пунктир и лоджия в резервном режиме марок, дуга двери из цепочки LINE."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from ezdxf.document import Drawing
from ezdxf.filemanagement import new as new_dxf

from cad_mep import dxfin, plan
from cad_mep.params import load_params
from cad_mep.zones import ZoneArgs, extract_zones
from tests import synth

PARAMS = load_params(None)
NAMES = {"1-1/1": "Спальня", "1-1/2": "Прихожая", "1-1/3": "Кухня"}
APT_MARKS = {"1-1/1": 1, "1-1/2": 2, "1-1/3": 3}
LOGGIA_BOX = (300.0, 5800.0, 2300.0, 7700.0)  # северо-западный угол спальни, огорожен перегородкой
LOGGIA_AREA = 3.6


def _num(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _floor_328(red: bool, loggia: bool = False) -> tuple[synth.Floor, dict[str, float]]:
    """Квартира с открытой парой «прихожая + кухня»: границы между ними нет, только пунктир (red).

    Метки «1-1/N» заменены на «Квартира №1» и номера комнат в кружках с площадью — как на листе
    328. loggia — к спальне пристроена огороженная ниша с кружком «4» и подписью шахты «ВК».
    """
    f, truth = synth.build_zones_floor()
    areas = {m: round(truth.shapes[m].area / 1e6, 2) for m in NAMES}
    marks = {m: (x, y) for m, x, y in f.labels}
    f.labels = []
    f.lines = []  # чёрной линии плана нет
    if red:
        f.red_dashes.append((6060.0, synth.SPLIT_Y, 11700.0, synth.SPLIT_Y))
    w1, w2 = synth.text_width("Квартира"), synth.text_width("№1")
    x0, y0 = 3000.0, 2500.0
    left = x0 - (w1 + 2 + w2) / 2 * synth.SCALE
    f.labels += [("Квартира", left + w1 / 2 * synth.SCALE, y0)]
    f.labels += [("№1", left + (w1 + 2 + w2 / 2) * synth.SCALE, y0)]
    for m, n in APT_MARKS.items():
        x, y = marks[m]
        f.labels += [(str(n), x, y), (_num(areas[m]), x, y - 7 * synth.SCALE)]
    if loggia:
        bx0, by0, bx1, by1 = LOGGIA_BOX
        f.walls += [(bx0, by0 - 120, bx1, by0), (bx1, by0 - 120, bx1 + 120, by1)]
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        f.labels += [("4", cx, cy + 300), (_num(LOGGIA_AREA), cx, cy + 300 - 7 * synth.SCALE)]
        f.labels += [("ВК", cx, cy - 500)]
    f.expl = []
    return f, areas


def _inputs(
    tmp: Path, floor: synth.Floor, areas: dict[str, float], loggia: bool = False
) -> dict[str, Path]:
    files = synth.write_inputs(floor, tmp)
    items: list[tuple[str, float, float]] = [
        ("Квартира", 450.0, 120.0),
        ("№1", 450.0 + synth.text_width("Квартира") + 2, 120.0),
    ]
    for m, n in APT_MARKS.items():
        y = 120.0 + 10.0 * n
        items += [(str(n), 450.0, y), (NAMES[m], 483.0, y), (_num(areas[m]), 618.0, y)]
    total = sum(areas.values())
    if loggia:
        items += [("4", 450.0, 160.0), ("Лоджия", 483.0, 160.0), (_num(LOGGIA_AREA), 618.0, 160.0)]
        total += LOGGIA_AREA
    items += [("Итого:", 450.0, 170.0), (_num(total), 618.0, 170.0)]
    synth.append_texts(files["pdf"], items)
    return files


def _extract(files: dict[str, Path], tmp: Path) -> dict[str, dict[str, object]]:
    data = extract_zones(
        ZoneArgs(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None, tmp / "z")
    )
    raw = data["zones"]
    assert isinstance(raw, list)
    return {str(z["room_mark"]): z for z in raw}


def _merged(zones: dict[str, dict[str, object]]) -> bool:
    notes = [n for z in zones.values() for n in _notes(z)]
    return any("НЕ РАЗДЕЛЕНО" in n for n in notes)


def _notes(zone: dict[str, object]) -> list[str]:
    raw = zone["notes"]
    assert isinstance(raw, list)
    return [str(n) for n in raw]


def _fallback(files: dict[str, Path]) -> bool:
    pl = plan.open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    return plan.build_plan_model(pl).lab.fallback


def test_fallback_without_dashes_keeps_pair_merged(tmp_path: Path) -> None:
    floor, areas = _floor_328(red=False)
    files = _inputs(tmp_path, floor, areas)
    assert _fallback(files)
    assert _merged(_extract(files, tmp_path))


def test_fallback_red_dashes_split_pair(tmp_path: Path) -> None:
    floor, areas = _floor_328(red=True)
    files = _inputs(tmp_path, floor, areas)
    assert _fallback(files)
    zones = _extract(files, tmp_path)
    assert set(zones) == {"1/1", "1/2", "1/3"}
    assert not _merged(zones)


def test_regular_marks_ignore_red_dashes(tmp_path: Path) -> None:
    """С марками «1-1/N» пунктир границей не служит: пара слита, как и без него."""
    result = []
    for red in (False, True):
        floor, _ = synth.build_zones_floor()
        floor.lines = []
        if red:
            floor.red_dashes.append((6060.0, synth.SPLIT_Y, 11700.0, synth.SPLIT_Y))
        files = synth.write_inputs(floor, tmp_path / str(red))
        zones = _extract(files, tmp_path / str(red))
        result.append({k: v["points"] for k, v in zones.items()})
        assert _merged(zones)
    assert result[0] == result[1]


def test_fallback_loggia_gets_zone(tmp_path: Path) -> None:
    """Малая ниша с подписью шахты и кружком комнаты из экспликации — зона лоджии, не шахта."""
    floor, areas = _floor_328(red=True, loggia=True)
    files = _inputs(tmp_path, floor, areas, loggia=True)
    zones = _extract(files, tmp_path)
    assert "1/4" in zones
    assert zones["1/4"]["name"] == "Лоджия" and zones["1/4"]["apartment_no"] == "1"
    ring = zones["1/4"]["points"]
    assert isinstance(ring, list) and len(ring) >= 3


# --- дуга створки из цепочки отрезков LINE


def _arc_points(r: float, n: int, a0: float = 0.0, a1: float = 90.0) -> list[tuple[float, float]]:
    ang = np.radians(np.linspace(a0, a1, n + 1))
    return [(float(r * np.cos(a)), float(r * np.sin(a))) for a in ang]


def _door_doc(chain: bool, leaf_tail: bool = False) -> Drawing:
    """Блок двери: полотно — прямоугольник из LINE вдоль оси X, дуга — от (R, 0) до (0, R)."""
    doc = new_dxf()
    blk = doc.blocks.new("AR_DOOR_BLOCK_001")
    doc.modelspace().add_blockref("AR_DOOR_BLOCK_001", (0.0, 0.0))
    radius = 800.0
    pts = _arc_points(radius, 8)
    if chain:
        for a, b in itertools.pairwise(pts):
            blk.add_line(a, b)
    else:
        blk.add_lwpolyline(pts)
    if leaf_tail:  # полотно — отрезок от конца дуги (0, R) к петле, стык с дугой — резкий излом
        blk.add_line((0.0, radius), (0.0, 0.0))
        return doc
    # полотно: прямоугольник вдоль X от петли (0, 0) до (R, 0); дуга замыкается на его углу (R, 0)
    for a, b in (
        ((0, -20), (radius, -20)),
        ((radius, -20), (radius, 20)),
        ((radius, 20), (0, 20)),
        ((0, 20), (0, -20)),
    ):
        blk.add_line(a, b)
    return doc


@pytest.mark.parametrize("chain", [False, True])
def test_door_arc_from_polyline_or_line_chain(chain: bool) -> None:
    doors = dxfin.load_doors(_door_doc(chain), PARAMS, (0.0, 0.0))
    assert len(doors) == 1
    d = doors[0]
    assert d.a == pytest.approx((0.0, 0.0), abs=1.0)  # петля — центр дуги
    assert d.b == pytest.approx((0.0, 800.0), abs=1.0)  # кончик — конец дуги вдали от полотна
    assert d.note == ""


def test_door_arc_chain_stops_at_sharp_turn() -> None:
    d = dxfin.load_doors(_door_doc(True, leaf_tail=True), PARAMS, (0.0, 0.0))
    assert len(d) == 1 and d[0].note == ""
    assert d[0].a == pytest.approx((0.0, 0.0), abs=1.0)
    assert d[0].b == pytest.approx((800.0, 0.0), abs=1.0)  # кончик — конец дуги вдали от полотна


def test_closed_rectangle_of_lines_is_not_an_arc() -> None:
    doc = new_dxf()
    blk = doc.blocks.new("B")
    for a, b in (
        ((0, 0), (800, 0)),
        ((800, 0), (800, 40)),
        ((800, 40), (0, 40)),
        ((0, 40), (0, 0)),
    ):
        blk.add_line(a, b)
    doc.modelspace().add_blockref("B", (0.0, 0.0))
    assert dxfin.load_doors(doc, PARAMS, (0.0, 0.0)) == []
