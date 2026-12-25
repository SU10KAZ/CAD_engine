"""Подбор штриховки однотипных планов без переноса координат между листами."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite

from cad_monolith.context import Ctx
from cad_monolith.vertical import Signature, _hatch_signature, _lines_in_window

# Угол штриховки округлён до градуса.
_TILT_DEG = 1.0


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

    @property
    def signature(self) -> Signature:
        return self.pen, self.angle, self.color

    def hints(self) -> dict[str, float]:
        return {"hatch_target_pen_pt": self.pen, "hatch_target_angle_deg": float(self.angle)}


def leading_style(ctx: Ctx, tilt: float | None = None) -> HatchStyle | None:
    """Голос одного плана. Одинаковая частота не разрешается порядком путей PDF.

    tilt — наклон второй сетки: линии вдоль её осей, как и прямые, штриховкой не бывают.
    """
    segs = _lines_in_window(ctx)
    ranked = _hatch_signature(segs, ctx)
    if tilt is not None:
        ranked = [row for row in ranked if abs((row[0][1] - tilt + 45) % 90 - 45) > _TILT_DEG]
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


# Одно перо 0,1 мм печатают как 0,24 или 0,28 pt; ближайшее чужое перо на листах — 0,48 (вдвое).
_PEN_RATIO = 1.34


def upright(style: HatchStyle, rotation: int) -> HatchStyle:
    """Штриховка в видимом положении листа: угол в PDF меняется вместе с поворотом страницы.

    Угол задан к листу, а не к осям: на восьми томах он виден одинаково и при цифрах вдоль
    листа, и при цифрах поперёк.
    """
    return replace(style, angle=(style.angle + rotation) % 180)


def same_family(own: HatchStyle | None, family: HatchStyle | None) -> bool:
    """Тот же стиль с точностью до толщины печати; оба — в видимом положении листа."""
    return (
        own is not None and family is not None
        and (own.angle, own.color) == (family.angle, family.color)
        and 1 / _PEN_RATIO < own.pen / family.pen < _PEN_RATIO
    )
