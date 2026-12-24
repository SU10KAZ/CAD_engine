"""Подбор штриховки однотипных планов без переноса координат между листами."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from math import atan2, degrees, isfinite

from cad_monolith.context import Ctx
from cad_monolith.vertical import Seg, _hatch_signature, _lines_in_window

# Стыков на штрих: у засечек 0,36–0,47, у штриховки бетона до 0,08 (18 листов шести томов).
_TICK_JOINTS = 0.25


@dataclass(frozen=True)
class HatchStyle:
    pen: float
    angle: int
    color: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isfinite(self.pen) or self.pen <= 0 or not 0 < self.angle < 180 or self.angle == 90:
            raise ValueError("invalid_hatch")
        if not self.color or not all(0 <= c <= 1 for c in self.color):
            raise ValueError("invalid_color")

    def hints(self) -> dict[str, float]:
        return {"hatch_target_pen_pt": self.pen, "hatch_target_angle_deg": float(self.angle)}


def _is_tick(segs: list[Seg], pen: float, angle: int, color: tuple[float, ...]) -> bool:
    """Засечка размера — две половины встык на размерной линии. Штрихи бетона не стыкуются."""
    # Один и тот же штрих бывает прочерчен дважды, туда и обратно: повтор — не стык.
    strokes = {
        frozenset({(round(x0, 1), round(y0, 1)), (round(x1, 1), round(y1, 1))})
        for x0, y0, x1, y1, width, col in segs
        if width == pen and col == color and round(degrees(atan2(y1 - y0, x1 - x0)) % 180) == angle
    }
    ends = Counter(end for stroke in strokes for end in stroke)
    return sum(n > 1 for n in ends.values()) >= _TICK_JOINTS * len(strokes)


def leading_style(ctx: Ctx) -> HatchStyle | None:
    """Голос одного плана. Одинаковая частота не разрешается порядком путей PDF."""
    segs = _lines_in_window(ctx)
    ranked = [vote for vote in _hatch_signature(segs, ctx) if not _is_tick(segs, *vote[0])]
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return None
    (pen, angle, color), count = ranked[0]
    if pen <= 0 or count < ctx.p.count("hatch_face_min_strokes"):
        return None
    return HatchStyle(pen, angle, color)


def family_style(
    votes: Mapping[int, HatchStyle | None], target: int
) -> tuple[HatchStyle | None, list[int]]:
    """Исключить проверяемый лист. Не смешивать повороты и семейства оформления."""
    if target not in votes:
        raise ValueError("unknown_page")
    peers = {n: v for n, v in votes.items() if n != target}
    counts = Counter(v for v in peers.values() if v is not None)
    if not counts:
        return None, []
    style, count = counts.most_common(1)[0]
    if count < 3 or 4 * count < 3 * len(peers):
        return None, []
    return style, sorted(n for n, v in peers.items() if v == style)
