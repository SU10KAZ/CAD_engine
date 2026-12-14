from cad_monolith.boxed_leaders import Segment, boxed_leaders

LABEL = (4.0, 0.0, 31.0, 22.0)
FRAME: list[Segment] = [((35, 10), (0, 10)), ((0, 10), (0, 22)), ((35, 10), (35, 0))]


def test_reverse_and_bent_leaders() -> None:
    lines = [*FRAME, ((-12, 10), (0, 10)), ((14, 58), (-12, 10))]
    assert boxed_leaders(LABEL, lines) == [((0, 10), (-12, 10), (14, 58))]
    assert not boxed_leaders(LABEL, [*lines, ((-12, 10), (-25, 30))])


def test_competing_leaders_are_not_ranked() -> None:
    lines = [*FRAME, ((-24, 45), (0, 10)), ((35, 10), (62, -5))]
    assert len(boxed_leaders(LABEL, lines)) == 2
    assert not boxed_leaders(LABEL, lines[1:])
    assert not boxed_leaders(LABEL, FRAME)
