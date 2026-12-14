from shapely.geometry import box

from cad_monolith.fragment_review import Matrix, aligned_matches, paired_voids, section_changes
from cad_monolith.plan_masks import Fragment


def test_nested_section_is_not_a_split_or_a_shift() -> None:
    wide = box(0, 0, 700, 700)
    small = box(50, 50, 650, 650)
    assert section_changes([wide], [small])[0].score == 1
    assert section_changes([small], [wide])[0].score == 1
    assert not section_changes([wide], [wide])
    assert not section_changes([wide], [box(200, 0, 800, 600)])
    halves = [box(0, 0, 350, 700), box(350, 0, 700, 700)]
    assert not section_changes([wide], halves)
    assert not section_changes(halves, [wide])


def test_ring_needs_unique_insert_and_rejects_competing_layers() -> None:
    small = box(0, 0, 9, 9)
    ring = Fragment("ring", "small_ring", box(0, 0, 10, 10))
    vertical = Fragment("vertical", "small_component", small)
    slab = Fragment("slab", "small_component", small)
    neighbour = Fragment("slab", "small_component", box(11, 0, 20, 9))
    pairs = paired_voids([neighbour, ring, vertical])
    assert pairs[1].index == 2 and pairs[2].index == 1
    assert pairs[1].score == 0.81
    assert paired_voids([slab, ring])[0].index == 1
    assert not paired_voids([slab, ring, vertical])
    assert not paired_voids([neighbour, ring])
    assert not paired_voids([vertical, ring, vertical])


def test_shared_grids_must_identify_the_same_reference() -> None:
    source = [box(10, 10, 20, 20)]
    refs = [box(0, 0, 5, 5), box(10, 10, 15, 15)]
    first: Matrix = (2, 0, 0, 2, 10, 10)
    other: Matrix = (2, 0, 0, 2, -10, -10)
    assert aligned_matches(source, refs, [first])[0].index == 0
    assert not aligned_matches(source, refs, [first, other])
    assert not aligned_matches(source, refs * 2, [first])


def test_display_rotation_and_worst_overlap() -> None:
    subject = [box(10, 10, 20, 30)]
    refs = [box(0, 0, 20, 10)]
    rotation: Matrix = (0, 1, -1, 0, 20, 10)
    shifted: Matrix = (0, 1, -1, 0, 21, 10)
    assert aligned_matches(subject, refs, [rotation, shifted])[0].score == 9 / 11
