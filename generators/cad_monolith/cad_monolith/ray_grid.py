"""Сетка вида по лучам марок: своя линия от обода каждой марки, в том числе наклонная.

Последний запасной путь, когда рядов и длинных прямых линий на виде нет. Подпись ничего не
доказывает, доказывает луч: штрихи начинаются на ободе и идут через центр кольца. Марки с общим
наклоном образуют семейство; у одного вида их бывает два, если пристройка сломана в плане.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median
from typing import Final

from cad_monolith import page_cache
from cad_monolith.mark_grid import MIN_AXES, Point, Refusal, Ring
from cad_monolith.second_grid import rays, segments

# Луч короче этого бывает выноской, pt.
_CHAIN_PT: Final = 60.0
# Разброс наклона марок одного семейства, градусы: замер СТ 13–52 — до 0,15.
_SPREAD_DEG: Final = 0.2
# Меньший наклон — точность координат листа.
_STRAIGHT_DEG: Final = 0.1
# Одно положение оси при повторе марки на другом конце, pt.
_SAME_PT: Final = 0.5
_SAME_RADIUS: Final = 0.1
# Осей в направлении у второй сетки вида: сама она вид не доказывает, только дополняет.
_MIN_SECOND: Final = 2
_CLEAR: Final = 2 * MIN_AXES
# Контракт портала: основная сетка вида и не больше восьми вторых.
_MAX_TILTS: Final = 9


@dataclass(frozen=True)
class Family:
    """Оси одного наклона. Координаты — в осях, повёрнутых на tilt_deg вокруг начала листа."""

    tilt_deg: float
    x: dict[str, float]
    y: dict[str, float]

    @property
    def labels(self) -> set[str]:
        return self.x.keys() | self.y.keys()

    def corners(self) -> list[Point]:
        """Углы сетки в пунктах листа."""
        return [turn((u, v), -self.tilt_deg)
                for u in (min(self.x.values()), max(self.x.values()))
                for v in (min(self.y.values()), max(self.y.values()))]


@dataclass(frozen=True)
class RayGrid:
    families: tuple[Family, ...]
    loose: tuple[str, ...]
    loose_at: tuple[Point, ...]

    @property
    def labels(self) -> set[str]:
        return set().union(*(f.labels for f in self.families))


def turn(point: Point, deg: float) -> Point:
    """Пункты листа → оси семейства с наклоном deg."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return point[0]*c + point[1]*s, point[1]*c - point[0]*s


def locate(
    found: Mapping[str, Sequence[Ring]], drawings: Sequence[page_cache.Record],
) -> RayGrid | Refusal:
    lines = segments(drawings)
    tilts: list[tuple[float, bool, str, Ring]] = []
    bare: list[tuple[str, Ring]] = []
    for label, group in found.items():
        for ring in group:
            own = rays(ring, lines, _CHAIN_PT)
            for ux, uy in own:
                deg = math.degrees(math.atan2(uy, ux))
                tilt = (deg+45) % 90 - 45
                tilts.append((tilt, round((deg-tilt)/90) % 2 == 0, label, ring))
            if not own:
                bare.append((label, ring))
    if not tilts:
        return Refusal("few_rays", ["0"])
    # Чужой размер марки — другая схема на том же виде.
    sizes = Counter(round(ring.radius, 1) for *_, ring in tilts)
    size = sizes.most_common(1)[0][0]
    tilts = [row for row in tilts if abs(row[3].radius-size) <= _SAME_RADIUS*size]
    groups: list[list[tuple[float, bool, str, Ring]]] = []
    for row in sorted(tilts, key=lambda item: item[0]):
        if groups and row[0]-groups[-1][-1][0] <= _SPREAD_DEG:
            groups[-1].append(row)
        else:
            groups.append([row])
    if len(groups) > 1 and groups[0][0][0]+90-groups[-1][-1][0] <= _SPREAD_DEG:
        # −45° и 45° — одно направление: стык записи углов семейство не делит.
        groups[-1] += [_turned(row, 90) for row in groups.pop(0)]
    families: list[Family] = []
    short: list[Family] = []
    for group in groups:
        family = _family(group)
        if isinstance(family, Refusal):
            return family
        if len(family.x) >= MIN_AXES and len(family.y) >= MIN_AXES:
            families.append(family)
        elif min(len(family.x), len(family.y)) >= _MIN_SECOND and len(family.labels) >= _CLEAR:
            short.append(family)
    if not families:
        return Refusal("few_rays", [f"{len(tilts)}"])
    families += short
    if len(families) > _MAX_TILTS:
        return Refusal("too_many_tilts", [f"{len(families)}"])
    families.sort(key=lambda f: (f in short, -len(f.labels), abs(f.tilt_deg)))
    known = set().union(*(f.labels for f in families))
    # Луч вне семейств тоже ничего не доказал: такая ось остаётся непрочитанной.
    stray = [(label, ring) for *_, label, ring in tilts]
    loose = [(label, ring) for label, ring in dict.fromkeys([*bare, *stray])
             if label not in known and abs(ring.radius-size) <= _SAME_RADIUS*size]
    return RayGrid(tuple(families), tuple(sorted({label for label, _ in loose})),
                   tuple((ring.x, ring.y) for _, ring in loose))


def _turned(
    row: tuple[float, bool, str, Ring], deg: int,
) -> tuple[float, bool, str, Ring]:
    """Тот же луч при наклоне сетки на четверть оборота больше или меньше."""
    return row[0]+deg, not row[1], row[2], row[3]


def _family(group: Sequence[tuple[float, bool, str, Ring]]) -> Family | Refusal:
    tilt = median(row[0] for row in group)
    if group[-1][0]-group[0][0] > 2*_SPREAD_DEG:
        return Refusal("ray_spread", [f"{group[0][0]:.2f}", f"{group[-1][0]:.2f}"])
    tilt = 0.0 if abs(tilt) <= _STRAIGHT_DEG else round(tilt, 4)
    # Запись наклона одна: (−45°, 45°].
    if quarter := 90 if tilt <= -45 else -90 if tilt > 45 else 0:
        tilt, group = round(tilt+quarter, 4), [_turned(row, quarter) for row in group]
    places: dict[bool, dict[str, list[float]]] = {True: defaultdict(list), False: defaultdict(list)}
    for _, horizontal, label, ring in group:
        u, v = turn((ring.x, ring.y), tilt)
        places[horizontal][label].append(v if horizontal else u)
    both = places[True].keys() & places[False].keys()
    if both:
        return Refusal("mark_two_directions", sorted(both))
    axes: dict[bool, dict[str, float]] = {}
    for horizontal, named in places.items():
        for label, values in named.items():
            if max(values)-min(values) > _SAME_PT:
                return Refusal("mark_repeated", [label])
        order = sorted(((label, median(values)) for label, values in named.items()),
                       key=lambda item: item[1])
        same = [f"{a[0]}={b[0]}" for a, b in pairwise(order) if b[1]-a[1] <= _SAME_PT]
        if same:
            return Refusal("marks_on_one_line", same)
        axes[horizontal] = dict(order)
    return Family(tilt, axes[False], axes[True])


def replace_candidate(candidate: Mapping[str, object], grid: RayGrid) -> dict[str, object]:
    """Кандидат вида с сеткой по лучам. Остальные наклоны того же вида — в second_axes."""
    first = grid.families[0]
    labels = sorted(grid.labels)

    def out(family: Family) -> dict[str, object]:
        return {
            "x_pt": {label: round(v, 3) for label, v in family.x.items()},
            "y_pt": {label: round(v, 3) for label, v in family.y.items()},
            "rotation_deg": 0,
            **({"tilt_deg": family.tilt_deg} if family.tilt_deg else {}),
        }

    loose = [turn(point, first.tilt_deg) for point in grid.loose_at]
    return {
        "roi": candidate["roi"],
        "bounds_norm": candidate["bounds_norm"],
        "axes": out(first),
        **({"second_axes": [out(f) for f in grid.families[1:]]} if grid.families[1:] else {}),
        "building_axes": {},
        "circle_marks": labels,
        "line_confirmed_marks": labels,
        "mark_grid": {
            "replaced": str(candidate.get("reason") or "unconfirmed_axes"),
            "loose_marks": list(grid.loose),
            **({"loose_pt": [[round(x, 3), round(y, 3)] for x, y in loose]} if loose else {}),
        },
    }

