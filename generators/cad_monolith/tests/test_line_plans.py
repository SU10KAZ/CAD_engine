from itertools import pairwise
from types import SimpleNamespace
from typing import cast

import pymupdf
from shapely.geometry import LineString, Polygon, box

from cad_monolith.line_plans import Ctx, closed_by_underlay, stable_outline, strokes_of
from cad_monolith.params import load_params
from cad_monolith.pipeline import sheet_kind


def test_light_gray_underlay_is_not_own_linework() -> None:
    def line(y: float, color: tuple[float, ...] | None) -> dict[str, object]:
        item = ("l", pymupdf.Point(0, y), pymupdf.Point(50, y))
        return {"type": "s", "dashes": "[] 0", "color": color, "width": 0.7, "items": [item]}

    drawings = [line(1, (0.0,) * 3), line(2, (0.67,) * 3), line(3, (0.75,) * 3), line(4, None)]
    ctx = SimpleNamespace(drawings=drawings)

    def rows(underlay: bool | None) -> list[float]:
        return [a[1] for a, _, _ in strokes_of(cast(Ctx, ctx), underlay=underlay)]

    assert rows(False) == [1, 2, 4]
    assert rows(True) == [3]
    assert rows(None) == [1, 2, 3, 4]


def test_underlay_closes_short_gap_but_does_not_lead_outline() -> None:
    window, walls = box(0, 0, 100, 100), box(20, 20, 30, 30)
    ring = [(5.0, 5.0), (95.0, 5.0), (95.0, 95.0), (5.0, 95.0), (5.0, 5.0)]

    def closed(gap: float) -> Polygon | None:
        own = [(LineString(p), 1.0) for p in pairwise([(5.0 + gap, 5.0), *ring[1:]])]
        gray = [(LineString([(5.0, 5.0), (5.0 + gap, 5.0)]), 1.0)]
        assert stable_outline(own, window, walls, round_pens=False) == (None, False)
        found = closed_by_underlay(own, gray, window, walls, round_pens=False, max_run=1000)
        return found[0] if found else None

    short = closed(10.0)
    assert short is not None and short.symmetric_difference(Polygon(ring)).area < 20
    assert closed(60.0) is None


def test_fragment_title_not_in_drawing_directory() -> None:
    params = load_params()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_font(fontname="cyr", fontbuffer=pymupdf.Font("cjk").buffer)
        title = "Фрагмент фундаментной плиты в осях А-Б"
        page.insert_text((20, 70), title, fontname="cyr")
        assert sheet_kind(page, params) == ("foundation", title)
        page.insert_text((20, 30), "Ведомость графической части", fontname="cyr")
        page.insert_text((20, 90), "Плита перекрытия в осях 1-4", fontname="cyr")
        page.insert_text((20, 110), "Фрагмент плиты покрытия в осях А-Б", fontname="cyr")
        assert sheet_kind(page, params) == (None, None)


def test_outline_requires_closed_linework_and_vertical_support() -> None:
    window = box(0, 0, 1200, 1200)
    shell = box(120, 120, 1080, 1080)
    edge = [(LineString([a, b]), 1.0) for a, b in pairwise(shell.exterior.coords)]
    wall = box(200, 200, 220, 280)
    shape, rescued = stable_outline(edge, window, wall, round_pens=True)
    assert shape is not None and shape.symmetric_difference(shell).area < 1e-6 and not rescued
    assert stable_outline(edge[:-1], window, wall, round_pens=True)[0] is None
    outside = box(0, 0, 50, 50)
    assert stable_outline(edge, window, outside, round_pens=True)[0] is None


Lines = list[tuple[LineString, float]]
WINDOW = box(0, 0, 1200, 1200)
SHELL = box(120, 120, 1080, 1080)
WALL = box(200, 200, 220, 280)


def _path(points: list[tuple[float, float]], pen: float) -> Lines:
    return [(LineString([a, b]), pen) for a, b in pairwise(points)]


def _short(shape: Polygon, gap: float) -> Lines:
    """Стороны контура, у которых один конец не дотянут до угла."""
    result: Lines = []
    for a, b in pairwise(shape.exterior.coords):
        side = LineString([a, b])
        result.append((LineString([side.interpolate(gap), b]), 1.0))
    return result


def _broken_side(gap: float) -> tuple[Lines, Lines]:
    """Толстая рамка, правая сторона которой идёт кусками по 40 pt с просветом gap."""
    thick = _path([(1080, 120), (120, 120), (120, 1080), (1080, 1080)], 1.0)
    y = 120.0
    while y < 1080:
        thick.append((LineString([(1080, y), (1080, min(y + 40, 1080))]), 1.0))
        y += 40 + gap
    return thick, [(LineString([(1080, 120), (1080, 1080)]), 0.48)]


def test_round_pens_touch_but_axes_do_not_meet() -> None:
    shape, rescued = stable_outline(_short(SHELL, 0.45), WINDOW, WALL, round_pens=True)
    assert shape is not None and rescued
    assert shape.symmetric_difference(SHELL).area < 0.005 * SHELL.area
    assert stable_outline(_short(SHELL, 0.45), WINDOW, WALL, round_pens=False)[0] is None
    # Просвет больше половины пера — линии не соприкасаются.
    assert stable_outline(_short(SHELL, 0.9), WINDOW, WALL, round_pens=True)[0] is None


def test_underground_slab_may_extend_beyond_axis_window() -> None:
    wide = box(-60, -60, 1240, 1240)
    assert 1.15 < wide.area / WINDOW.area < 1.2
    edge = _path(list(wide.exterior.coords), 1.0)
    assert stable_outline(edge, WINDOW, WALL, round_pens=True)[0] is not None
    sheet = _path(list(box(-70, -70, 1270, 1270).exterior.coords), 1.0)
    assert stable_outline(sheet, WINDOW, WALL, round_pens=True)[0] is None


def test_medium_pen_only_closes_short_gaps_of_thick_edge() -> None:
    thick, medium = _broken_side(4)
    # Терраса ниже и размерная цепочка тем же средним пером в плиту не входят.
    medium += _path([(120, 300), (60, 300), (60, 700), (120, 700)], 0.48)
    medium += _path([(300, 1080), (300, 1110), (800, 1110), (800, 1080)], 0.48)
    shape, rescued = stable_outline(
        thick, WINDOW, WALL, round_pens=True, medium=medium, max_gap=5
    )
    assert shape is not None and rescued
    assert shape.symmetric_difference(SHELL).area < 1
    assert stable_outline(thick, WINDOW, WALL, round_pens=True)[0] is None
    assert stable_outline(thick, WINDOW, WALL, round_pens=True, medium=medium)[0] is None


def test_medium_pen_does_not_replace_missing_edge() -> None:
    thick, medium = _broken_side(12)
    assert stable_outline(
        thick, WINDOW, WALL, round_pens=True, medium=medium, max_gap=5
    )[0] is None
    assert stable_outline(
        thick[:3], WINDOW, WALL, round_pens=True, medium=medium, max_gap=5
    )[0] is None
    # Без сплошной линии под просветами контур не достраивается.
    thick, _ = _broken_side(4)
    stray = _path([(300, 300), (500, 300), (500, 500), (300, 500), (300, 300)], 0.48)
    assert stable_outline(
        thick, WINDOW, WALL, round_pens=True, medium=stray, max_gap=5
    )[0] is None
