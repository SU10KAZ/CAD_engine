import numpy as np
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from cad_monolith.plan_evidence import Line, Tag
from cad_monolith.zone_review import (
    dashed_frame,
    dashed_tracks,
    leader_targets,
    local_heights,
    stable_zones,
)


def test_leader_needs_center_and_unique_target() -> None:
    tags = [Tag(220, Line("label", (0, 20, 20, 24)), Line("+1.000", (5, 12, 15, 16)))]
    dots = [(60., 18.), (10., 40.)]
    segments = [((22., 18.), dots[0]), ((10., 25.), (10., 39.))]
    targets = leader_targets(tags, dots, segments)
    assert targets == {0: (dots[0],)}
    slab = box(45, 0, 80, 50)
    gray = np.full((100, 160), 233, dtype=np.uint8)
    assert stable_zones(gray, 0, 0, 2, slab, tags, targets=targets).zones[0].shape.equals(slab)
    segments.append((dots[1], (10., 25.)))
    both = leader_targets(tags, dots, segments)
    assert stable_zones(gray, 0, 0, 2, slab, tags, targets=both).rejected == {0: "ambiguous_leader"}


def tag(x: int, thickness: int) -> Tag:
    return Tag(thickness, Line("label", (x-2, 20, x+2, 24)), None)


def test_zone_boundary_must_survive_both_segmentations() -> None:
    gray = np.full((100, 160), 233, dtype=np.uint8)
    gray[:, 79:81] = 0
    gray[40:48, 79:81] = 233
    tags = [tag(15, 200), tag(60, 300)]
    slab = box(0, 0, 80, 50)
    ambiguous = stable_zones(gray, 0, 0, 2, slab, tags)
    assert not ambiguous.zones and ambiguous.remaining.equals(slab)
    assert ambiguous.rejected == {0: "conflict", 1: "conflict"}
    gray[:, 79:81] = 0
    result = stable_zones(gray, 0, 0, 2, slab, tags)
    a, b = result.zones
    assert a.thickness_mm == 200 and b.thickness_mm == 300
    assert a.shape.disjoint(b.shape)
    assert unary_union([a.shape, b.shape, result.remaining]).equals(slab)


def test_opening_cannot_seed_or_become_slab() -> None:
    gray = np.full((100, 160), 233, dtype=np.uint8)
    opening = box(55, 15, 65, 30)
    slab = box(0, 0, 80, 50).difference(opening)
    result = stable_zones(gray, 0, 0, 2, slab, [tag(15, 200), tag(60, 300)])
    assert result.rejected == {1: "off_slab"}
    assert result.zones[0].shape.equals(slab)
    with pytest.raises(ValueError, match="kernels"):
        stable_zones(gray, 0, 0, 2, slab, [], (7, 7))


def test_closed_dash_frame_requires_four_sides() -> None:
    gray = np.full((90, 90), 233, dtype=np.uint8)
    for pos in range(13, 77, 9):
        gray[10, pos:pos+6] = gray[79, pos:pos+6] = 0
        gray[pos:pos+6, 10] = gray[pos:pos+6, 79] = 0
    h = dashed_tracks(gray, 1)
    v = dashed_tracks(gray.T, 1)
    frame = dashed_frame(h, v, 45, 45, 40)
    assert frame is not None and frame.equals(box(10.5, 10.5, 79.5, 79.5))
    assert dashed_frame(h, v[:1], 45, 45, 40) is None
    assert dashed_frame(h, v, 5, 45, 40) is None


def test_local_height_requires_units_and_whole_line() -> None:
    lines = [Line(t, (0, 0, 20, 10)) for t in ("h=450мм", "H=500 mm", "h=900", "балка h=400мм")]
    assert [mm for mm, _ in local_heights(lines)] == [450, 500]
