"""Линейный план целиком: знаки проёмов, приямки, подложка и просветы периметра плиты."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import pymupdf
import pytest
from shapely import union_all
from shapely.geometry import LineString, Polygon, box

from cad_monolith import page_cache
from cad_monolith.axes import Axes
from cad_monolith.context import Ctx
from cad_monolith.elements import El
from cad_monolith.line_plans import Plan, _settle, closed_by_underlay, extract, unconfirmed_outline
from cad_monolith.params import load_params
from cad_monolith.plan_masks import Fragment, Layers
from tests.test_plan_field import INNER, NET, SLAB, STYLE, K, _concrete, _line

type Draw = Callable[[pymupdf.Page], None]
SHAFT = box(280, 275, 320, 325)
GRAY = (0.75, 0.75, 0.75)


@dataclass
class Sheet:
    items: list[El]
    log: dict[str, object]

    def of(self, cls: str, reason: str | None = None) -> list[Polygon]:
        return [e.geom for e in self.items
                if e.cls == cls and (reason is None or e.details.get("reason") == reason)]

    @property
    def reasons(self) -> list[object]:
        return sorted(str(e.details["reason"]) for e in self.items if e.cls == "review")


def _sheet(*draw: Draw, edge: Draw | None = None, k: float = K) -> Sheet:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in INNER:
            _concrete(page, shape)
        (edge or _outline(SLAB))(page)
        for step in draw:
            step(page)
        x0, y0, x1, y1 = NET
        window = (x0 - 28, y0 - 28, x1 + 28, y1 + 28)
        axes = Axes({1: x0, 2: x1}, {"А": y1, "Б": y0}, [y0], [x0])
        ctx = Ctx(page, load_params(None), page_cache.drawings(page), window, k, None)
        return Sheet(extract(ctx, Plan(axes, window, NET, window, STYLE, (1, 2, 3)), k), ctx.log)


def _outline(shape: Polygon) -> Draw:
    def draw(page: pymupdf.Page) -> None:
        for a, b in pairwise(shape.exterior.coords):
            _line(page, a, b, 1.0)
    return draw


def _mark(shape: Polygon, *, gap: float = 0, sides: int = 4, gray: int = 0) -> Draw:
    """Знак отверстия и рамка из `sides` сторон с просветом `gap`; первые `gray` — серые."""
    def draw(page: pymupdf.Page) -> None:
        x0, y0, x1, y1 = shape.bounds
        joint = (x0 + 0.2 * (x1 - x0), y0 + 0.9 * (y1 - y0))
        _line(page, (x0, y0), joint, 0.3)
        _line(page, joint, (x1, y1), 0.3)
        for i, (a, b) in enumerate(list(pairwise(shape.exterior.coords))[:sides]):
            side = LineString([a, b])
            page.draw_line(side.interpolate(gap).coords[0], b, width=0.9,
                           color=GRAY if i < gray else (0, 0, 0))
    return draw


def _text(x: float, y: float, text: str) -> Draw:
    def draw(page: pymupdf.Page) -> None:
        page.insert_text((x, y), text, fontsize=8)
    return draw


def _same(found: Sequence[Polygon], shape: Polygon) -> bool:
    return union_all(list(found)).symmetric_difference(shape).area < 0.02 * shape.area


def test_framed_mark_is_a_hole_and_nothing_is_left_to_check() -> None:
    sheet = _sheet(_mark(SHAFT))
    assert _same(sheet.of("slab_hole"), SHAFT) and not sheet.reasons
    slab, = sheet.of("slab")
    assert slab.area == pytest.approx(SLAB.area - SHAFT.area, rel=1e-3)
    assert "line_warning" not in sheet.log


def test_gray_side_of_own_shaft_still_proves_the_hole() -> None:
    assert _same(_sheet(_mark(SHAFT, gray=1)).of("slab_hole"), SHAFT)


@pytest.mark.parametrize(
    "draw",
    [
        [_mark(SHAFT, sides=0)],
        [_mark(box(280, 275, 290, 325), sides=3)],  # узкая ниша с неполной рамкой
        [_mark(SHAFT, gap=2)],  # стороны закрыты на 0,95, стен вокруг нет
        [_mark(SHAFT), lambda page: _concrete(page, box(294, 294, 306, 306))],
    ],
    ids=["no_frame", "narrow", "no_walls", "concrete_inside"],
)
def test_unproven_mark_is_shown_not_lost(draw: list[Draw]) -> None:
    sheet = _sheet(*draw)
    assert not sheet.of("slab_hole") and len(sheet.of("slab")) == 1
    shown = sheet.of("review", "opening_unconfirmed")
    assert len(shown) == 1 and shown[0].intersection(SHAFT).area > 0.99 * shown[0].area


def test_walls_around_the_mark_prove_an_incomplete_frame() -> None:
    around = SHAFT.buffer(6, join_style="mitre").difference(SHAFT)
    x0, y0, x1, y1 = SHAFT.bounds

    def walls(share: float) -> list[Draw]:
        parts = [box(x0 - 6, y0, x0, y0 + share * (y1 - y0)), box(x1, y0, x1 + 6, y1),
                 box(x0, y1, x1, y1 + 6)]
        assert all(p.within(around.buffer(0.1)) for p in parts)
        return [lambda page, p=p: _concrete(page, p) for p in parts]

    # Опора стен 0,78 и 0,53 при рамке 0,95.
    assert _same(_sheet(_mark(SHAFT, gap=2), *walls(1)).of("slab_hole"), SHAFT)
    weak = _sheet(_mark(SHAFT, gap=2), *walls(0.1))
    assert not weak.of("slab_hole") and weak.of("review", "opening_unconfirmed")


def test_mark_across_the_slab_edge() -> None:
    mostly = _sheet(_mark(box(90, 420, 130, 470).intersection(box(0, 0, 800, 800)), sides=0),
                    _mark(box(70, 300, 110, 350), sides=0))
    assert len(mostly.of("review", "opening_unconfirmed")) == 2
    # Большая часть знака за плитой: к ней он не относится.
    assert not _sheet(_mark(box(50, 300, 90, 350), sides=0)).reasons


def test_repeated_mark_is_shown_once() -> None:
    sheet = _sheet(_mark(SHAFT, sides=0), _mark(box(281, 276, 319, 324), sides=0))
    assert len(sheet.of("review", "opening_unconfirmed")) == 1


def test_pit_among_holes_is_always_on_review() -> None:
    second, pit = box(380, 275, 420, 325), box(480, 275, 520, 325)
    sheet = _sheet(_mark(SHAFT), _mark(second), _mark(pit), _text(488, 305, "t=900"))
    assert _same(sheet.of("slab_hole"), SHAFT.union(second))
    assert _same(sheet.of("review", "pit_or_opening"), pit) and sheet.log["pits"] == 1


def test_foundation_slab_has_no_through_holes() -> None:
    pits = [box(380, 275, 420, 325), box(480, 275, 520, 325)]
    sheet = _sheet(_mark(SHAFT), *map(_mark, pits),
                   _text(388, 305, "t=900"), _text(488, 305, "t=900"))
    assert not sheet.of("slab_hole") and len(sheet.of("slab")) == 1
    assert _same(sheet.of("review", "pit_or_opening"), union_all([SHAFT, *pits]))


def test_holes_that_tear_the_slab_are_reported() -> None:
    """Четыре шахты кольцом вокруг колонны: внутри остаётся остров, плиту выдать нельзя."""
    ring = [box(300, 300, 330, 404), box(374, 300, 404, 404),
            box(330, 300, 374, 330), box(330, 374, 374, 404)]
    sheet = _sheet(*map(_mark, ring))
    assert not sheet.of("slab") and not sheet.of("slab_hole")
    assert sheet.log["line_warning"] == "slab_holes_conflict"
    assert _same(sheet.of("review", "opening_unconfirmed"), union_all(ring))


def test_far_contour_across_the_slab_edge_is_on_review() -> None:
    crossing, section = box(60, 300, 90, 324), box(20, 300, 50, 324)
    layers = Layers("hatch", review=[
        Fragment("vertical", "outside_grid", g) for g in (crossing, section)])
    assert crossing.distance(box(*NET)) * K > 3700
    assert _settle(layers, SLAB, box(*NET), K) == 1
    assert [f.shape for f in layers.review] == [crossing] and not layers.vertical


def _split_edge(
    gap: float, *, color: tuple[float, ...], width: float, slab: Polygon = SLAB
) -> Draw:
    """Нижняя сторона плиты: своя линия, затем участок `gap` другим пером или цветом."""
    def draw(page: pymupdf.Page) -> None:
        x0, y0, x1, y1 = slab.bounds
        for a, b in pairwise([(300 + gap, y1), (x1, y1), (x1, y0), (x0, y0), (x0, y1), (300, y1)]):
            _line(page, a, b, 1.0)
        page.draw_line((300, y1), (300 + gap, y1), width=width, color=color)
        # Круглые перья на всём листе, как в чертежах томов.
        pymupdf.TOOLS._insert_contents(page, b"1 J\n", False)
    return draw


def test_neighbour_underlay_does_not_widen_the_slab() -> None:
    def neighbour(page: pymupdf.Page) -> None:
        page.draw_rect(pymupdf.Rect(620, 180, 700, 620), color=GRAY, width=1.0)
    slab, = _sheet(neighbour).of("slab")
    assert slab.symmetric_difference(SLAB).area < 0.001 * SLAB.area


def test_edge_taken_from_the_underlay_is_shown() -> None:
    sheet = _sheet(edge=_split_edge(90, color=GRAY, width=1.0))
    assert sheet.log["line_warning"] == "underlay_perimeter" and len(sheet.of("slab")) == 1
    edge, = sheet.of("review", "underlay_edge")
    x0, y0, x1, y1 = edge.bounds
    assert 299 < x0 < 302 and 388 < x1 < 391 and y0 < 620 < y1
    # Тот же участок на листе 1:200 — 6,2 м: чужой край плиты не подтверждает.
    far = _sheet(edge=_split_edge(90, color=GRAY, width=1.0), k=2 * K)
    assert far.log["line_warning"] == "unstable_perimeter" and not far.of("slab")


def test_underlay_run_is_limited_in_millimetres() -> None:
    lines = [(LineString(p), 1.0) for p in pairwise(
        [(110, 100), (900, 100), (900, 900), (100, 900), (100, 100)])]
    gray = [(LineString([(100, 100), (110, 100)]), 1.0)]
    window, walls = box(100, 100, 900, 900), box(200, 200, 230, 230)

    def closed(max_run: float) -> object:
        return closed_by_underlay(lines, gray, window, walls, round_pens=False, max_run=max_run)
    assert closed(9.0) is not None and closed(7.0) is None


def test_thick_edge_gap_closed_by_a_medium_pen() -> None:
    """Предел 150 мм считается от краёв пятна пера: оно шире концов линии на 1 pt."""
    near = _sheet(edge=_split_edge(6, color=(0, 0, 0), width=0.5))
    assert near.log["line_warning"] == "contact_perimeter" and len(near.of("slab")) == 1
    far = _sheet(edge=_split_edge(7, color=(0, 0, 0), width=0.5))
    assert far.log["line_warning"] == "unstable_perimeter" and not far.of("slab")


def test_unconfirmed_slab_edge_is_shown_but_gives_no_slab() -> None:
    """Край, замкнутый средней линией дальше предела, виден в спорных вместе с просветом."""
    sheet = _sheet(edge=_split_edge(90, color=(0, 0, 0), width=0.5))
    assert not sheet.of("slab") and not sheet.of("slab_hole")
    rim, = sheet.of("review", "slab_unconfirmed")
    assert rim.covers(SLAB.exterior) and rim.area < 0.02 * SLAB.area
    gap, = sheet.of("review", "slab_edge_gap")
    x0, y0, x1, y1 = gap.bounds
    assert 297 < x0 < 301 and 389 < x1 < 393 and y0 < 620 < y1
    # Подтверждённый край и край без средней линии ничего нового не показывают.
    near = _split_edge(6, color=(0, 0, 0), width=0.5)
    for edge in (None, near, _split_edge(90, color=GRAY, width=1.0)):
        shown = _sheet(edge=edge)
        for reason in ("slab_unconfirmed", "slab_edge_gap"):
            assert not shown.of("review", reason)


def test_unconfirmed_edge_that_leaves_walls_outside_is_not_shown() -> None:
    def line(*points: tuple[float, float]) -> tuple[LineString, float]:
        return LineString(points), 1.08

    thick = [line((0, 0), (300, 0)), line((300, 0), (300, 200)), line((0, 200), (0, 0))]
    medium = [line((300, 200), (0, 200))]
    window = box(-20, -20, 320, 320)
    inside, wing = box(100, 50, 200, 100), box(100, 250, 140, 270)
    shown = unconfirmed_outline(thick, medium, window, inside)
    assert shown is not None and shown.area > 0.99 * 300 * 200
    assert unconfirmed_outline(thick, medium, window, union_all([inside, wing])) is None


def _strips(page: pymupdf.Page) -> None:
    for x in (264, 364, 464):
        for a, b in pairwise([(x, 246), (x + 60, 246), (x + 60, 258), (x, 258)]):
            _line(page, a, b, 1.08)


NARROW = box(80, 180, 590, 620)


@pytest.mark.parametrize("edge", [
    _outline(NARROW),
    _split_edge(60, color=GRAY, width=1.0, slab=NARROW),
])
def test_unhatched_strips_still_support_the_slab_outline(edge: Draw) -> None:
    """Контур плиты обязан накрыть почти всё начерченное; полосы на проверке в счёт входят."""
    def outside(page: pymupdf.Page) -> None:
        _concrete(page, box(594, 300, 618, 324))
    assert not _sheet(outside, edge=edge).of("slab")
    sheet = _sheet(outside, _strips, edge=edge)
    assert len(sheet.of("slab")) == 1
    found = sheet.of("review", "unhatched_strip")
    assert len(found) == 3
    assert union_all(found).intersection(union_all(sheet.of("vertical"))).area < 1


@pytest.mark.parametrize(("color", "found"), [(GRAY, 1), ((0, 0, 0), 0)])
def test_strip_drawn_by_the_underlay_does_not_bind_the_outline(
    color: tuple[float, ...], found: int
) -> None:
    """Стена соседнего корпуса у края плиты — подложка; такая же своя полоса края требует."""
    def strip(page: pymupdf.Page) -> None:
        # Стена того же листа 210 мм задаёт толщину: полоса такой же толщины считается стеной.
        _concrete(page, box(300, 200, 420, 206))
        page.draw_rect(pymupdf.Rect(621.3, 182, 627.3, 618), color=color, width=1.08)
    sheet = _sheet(strip)
    assert len(sheet.of("review", "unhatched_strip")) == 1
    assert len(sheet.of("slab")) == found
