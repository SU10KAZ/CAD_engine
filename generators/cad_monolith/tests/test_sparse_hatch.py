"""Зона плиты тем же штрихом, но реже — не бетон; концы контура, разошедшиеся при округлении."""

from __future__ import annotations

from itertools import pairwise

import pymupdf
import pytest
from shapely.geometry import Polygon, box

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.elements import El
from cad_monolith.params import load_params
from cad_monolith.vertical import Seg, _mixed_step, _weld_ends, extract_vertical
from tests.test_plan_field import INNER, SLAB, _class_of, _concrete, _extract, _line

ZONE = box(264, 264, 340, 340)


def _sheet(zone: Polygon, step: float, wall: Polygon | None = None) -> list[El]:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in [*INNER, *([wall] if wall else [])]:
            _concrete(page, shape)
        _concrete(page, zone, step=step)
        for a, b in pairwise(SLAB.exterior.coords):
            _line(page, a, b, 1.0)
        return _extract(page)[0]


def _reasons(items: list[El], shape: Polygon) -> set[object]:
    return {
        e.details.get("reason") for e in items
        if e.cls == "review" and e.geom.intersection(shape).area > 0.9 * shape.area
    }


def test_sparse_zone_goes_to_review_and_wall_beside_it_stays() -> None:
    wall = box(264, 340, 340, 352)
    items = _sheet(ZONE, 8.5, wall)
    assert _class_of(items, ZONE) == {"review"}
    assert _reasons(items, ZONE) == {"sparse_hatch"}
    assert _class_of(items, wall) == {"vertical"}


@pytest.mark.parametrize("step", [3.0, 4.5, 5.5])
def test_large_concrete_with_ordinary_step_is_vertical(step: float) -> None:
    items = _sheet(ZONE, step)
    assert _class_of(items, ZONE) == {"vertical"}


def test_short_section_with_missing_stroke_is_concrete() -> None:
    post = box(400, 292.5, 406, 318)
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in INNER:
            _concrete(page, shape)
        # Из четырёх штрихов один пропущен: просветы в один и в два шага.
        _concrete(page, post, blank=box(399, 298.8, 407, 305))
        for a, b in pairwise(SLAB.exterior.coords):
            _line(page, a, b, 1.0)
        assert _class_of(_extract(page)[0], post) == {"vertical"}


@pytest.mark.parametrize(("frame", "expected"), [
    (box(290, 290, 303, 303), "review"),  # рамка отметки внутри зоны
    (box(390, 290, 403, 303), "vertical"),  # такое же сечение отдельно от зоны
])
def test_two_strokes_are_foreign_only_inside_zone(frame: Polygon, expected: str) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in INNER:
            _concrete(page, shape)
        _concrete(page, ZONE, step=8.5, blank=frame)
        _concrete(page, frame, step=8.5)
        for a, b in pairwise(SLAB.exterior.coords):
            _line(page, a, b, 1.0)
        assert _class_of(_extract(page)[0], frame) == {expected}


def _seg(a: tuple[float, float], b: tuple[float, float]) -> Seg:
    return (*a, *b, 1.08, (0.0, 0.0, 0.0))


def _joined(second: tuple[float, float], *more: Seg) -> bool:
    first, other = _seg((0, 0), (10, 0)), _seg(second, (10, 9))
    a, b, *_ = _weld_ends([first, other, *more])
    return a[2:4] == b[:2]


def test_rounded_ends_are_joined() -> None:
    assert _joined((10.02, 0.02))


def test_visible_gap_stays_open() -> None:
    assert not _joined((10.1, 0))


def test_ambiguous_node_is_not_guessed() -> None:
    assert not _joined((10.02, 0), _seg((10.0, 0.02), (20, 5)))


def test_half_of_faces_with_sparse_step_do_not_become_concrete() -> None:
    """Медиана шести колонн и шести зон лежит между шагами и пропускала бы зоны как бетон."""
    columns, zones = INNER[:6], [box(x, y, x + 60, y + 24) for x in (390, 470) for y in (
        300, 390, 480)]
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        for shape in columns:
            _concrete(page, shape)
        for zone in zones:
            _concrete(page, zone, step=7.8)
        for a, b in pairwise(SLAB.exterior.coords):
            _line(page, a, b, 1.0)
        items, log = _extract(page)
        assert log["line_warning"] == "mixed_hatch_step"
        for zone in zones:
            assert _class_of(items, zone) == {"review"}
            assert _reasons(items, zone) == {"sparse_hatch"}
        assert sum(e.geom.area for e in items if e.cls == "vertical") == pytest.approx(
            sum(c.area for c in columns), rel=0.01)
        # Без семейства листов: тот же спор виден и общему разбору вертикалей.
        ctx = Ctx(page, load_params(None), page_cache.drawings(page), (0, 0, 800, 800), 35.28, None)
        found = extract_vertical(ctx, "hatch")
        assert all(_class_of(found, zone) == {"review"} for zone in zones)
        assert ctx.log["mixed_hatch_step"] is True


@pytest.mark.parametrize("steps", [
    [4.5] * 23 + [6.28] * 64 + [9.44] * 3,  # К5 11: два шага бетона, пропуски штрихов
    [4.5] * 59 + [6.28] * 64,  # К5 26
    [2.28] * 8 + [6.28] * 97,  # К5 7: мелкие детали частым шагом
    [4.5] * 126 + [8.49] * 5 + [21.3],  # К7 11: зоны видны и по медиане листа
])
def test_two_steps_of_concrete_are_not_mixed(steps: list[float]) -> None:
    assert _mixed_step(steps) is None


def test_mixed_limit_follows_the_dense_group() -> None:
    assert _mixed_step([4.5] * 3 + [8.5] * 12) == pytest.approx(1.65 * 4.5)
    assert _mixed_step([]) is None
