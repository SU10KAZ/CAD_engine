"""Рамки известного размера вокруг точки: капители и колонны плана по сечению из ведомости."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import atan2, degrees, pi

from shapely import STRtree
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith.sheet_marks import THIN, PointXY, Seg

type Bounds = tuple[float, float, float, float]
type Lane = list[tuple[float, float]]
# Рамка чертится пером от тонкого до среднего; контур плиты и стен — толще.
_PENS = (0.8, 4.2)
# Сторона рамки и размер ведомости: на П совпадают до 0,1 pt.
_SIDE_PT = 0.45
# Штрихи закрывают половину стороны; у пустого места — не больше 0,2.
_DRAWN = 0.35
_CORNER_PT = 1.5
_ASIDE_PT = 12.0


@dataclass(frozen=True)
class Frame:
    bounds: Bounds
    drawn: float


class Lanes:
    """Горизонтальные и вертикальные отрезки листа, разложенные по координате."""

    def __init__(self, segs: Iterable[Seg]) -> None:
        rows: tuple[dict[float, Lane], dict[float, Lane]] = (defaultdict(list), defaultdict(list))
        for s in segs:
            if not _PENS[0] <= s.pen <= _PENS[1]:
                continue
            (ax, ay), (bx, by) = s.line.coords
            if abs(ay - by) < 0.05:
                rows[0][round((ay + by) / 2, 1)].append((min(ax, bx), max(ax, bx)))
            elif abs(ax - bx) < 0.05:
                rows[1][round((ax + bx) / 2, 1)].append((min(ay, by), max(ay, by)))
        self.rows = rows
        self.keys = (sorted(rows[0]), sorted(rows[1]))

    def between(self, axis: int, low: float, high: float) -> list[float]:
        keys = self.keys[axis]
        return keys[bisect_left(keys, low) : bisect_right(keys, high)]

    def side(self, axis: int, at: float, low: float, high: float) -> tuple[float, bool, bool]:
        """Доля стороны под линиями и дошли ли линии до обоих углов."""
        spans = sorted(
            (max(a, low), min(b, high))
            for key in self.between(axis, at - 0.15, at + 0.15)
            for a, b in self.rows[axis][key]
            if a < high + _CORNER_PT and b > low - _CORNER_PT
        )
        done, total = low, 0.0
        for a, b in spans:
            total += max(0.0, b - max(a, done))
            done = max(done, b)
        near = [
            any(a - _CORNER_PT <= corner <= b + _CORNER_PT for a, b in spans)
            for corner in (low, high)
        ]
        return total / (high - low), near[0], near[1]


def _pairs(lanes: Lanes, axis: int, at: float, size: float) -> list[tuple[float, float]]:
    """Пары параллельных линий с шагом size по обе стороны от точки."""
    keys = lanes.between(axis, at - size - 1, at + 1)
    found = []
    for low in keys:
        far = lanes.between(axis, low + size - _SIDE_PT, low + size + _SIDE_PT)
        if far:
            found.append((low, min(far, key=lambda v: abs(v - low - size))))
    return found


def around(lanes: Lanes, at: PointXY, sizes: Sequence[tuple[float, float]]) -> Frame | None:
    """Рамка одного из размеров (ширина, высота в pt), внутри которой стоит точка."""
    best: Frame | None = None
    for wide, high in sizes:
        rows = _pairs(lanes, 0, at[1], high)
        for x0, x1 in _pairs(lanes, 1, at[0], wide):
            for y0, y1 in rows:
                sides = (
                    lanes.side(0, y0, x0, x1),
                    lanes.side(0, y1, x0, x1),
                    lanes.side(1, x0, y0, y1),
                    lanes.side(1, x1, y0, y1),
                )
                drawn = min(s[0] for s in sides)
                closed = all(s[1] and s[2] for s in sides)
                if closed and drawn >= _DRAWN and (best is None or drawn > best.drawn):
                    best = Frame((x0, y0, x1, y1), drawn)
    return best


def inside(lanes: Lanes, field: Bounds, sizes: Sequence[tuple[float, float]]) -> list[Bounds]:
    """Все рамки данных размеров, целиком лежащие в прямоугольнике, без наложений."""
    found: list[Frame] = []
    for wide, high in sizes:
        for x0 in lanes.between(1, field[0] - _SIDE_PT, field[2]):
            for y0 in lanes.between(0, field[1] - _SIDE_PT, field[3]):
                x1, y1 = x0 + wide, y0 + high
                if x1 > field[2] + _SIDE_PT or y1 > field[3] + _SIDE_PT:
                    continue
                frame = around(lanes, ((x0 + x1) / 2, (y0 + y1) / 2), [(wide, high)])
                if frame and abs(frame.bounds[0] - x0) < 0.3 and abs(frame.bounds[1] - y0) < 0.3:
                    found.append(frame)
    result: list[Frame] = []
    for frame in sorted(found, key=lambda f: -f.drawn):
        a = frame.bounds
        if all(
            min(a[2], b[2]) - max(a[0], b[0]) <= 1 or min(a[3], b[3]) - max(a[1], b[1]) <= 1
            for b in (f.bounds for f in result)
        ):
            result.append(frame)
    return [f.bounds for f in result]


class Frames:
    """Поиск рамок по марке: вдоль листа, затем вдоль повёрнутых линий рядом с маркой."""

    def __init__(self, segs: Sequence[Seg]) -> None:
        self.segs = [s for s in segs if _PENS[0] <= s.pen <= _PENS[1]]
        self.tree = STRtree([s.line for s in self.segs])
        self.flat = Lanes(self.segs)
        self.thin = Lanes(s for s in self.segs if s.pen <= THIN)

    def find(
        self,
        label: Polygon,
        sizes: Sequence[tuple[float, float]],
        within: Sequence[tuple[float, float]] = (),
    ) -> tuple[Polygon, list[Polygon]] | None:
        """Рамка марки и лежащие в ней рамки размеров within (колонны под капителью)."""
        x0, y0, x1, y1 = label.bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        # Марка у края стоит рядом с рамкой, а не в ней.
        spots = [
            (cx, cy),
            (x0 - _ASIDE_PT, cy),
            (x1 + _ASIDE_PT, cy),
            (cx, y0 - _ASIDE_PT),
            (cx, y1 + _ASIDE_PT),
        ]
        for angle in (0.0, *self._skews(label, max(map(max, sizes)))):
            near = self._turned(label, angle, max(map(max, sizes))) if angle else []
            lanes = Lanes(near) if angle else self.flat
            for spot in spots:
                point = rotate(Point(spot), -angle, (cx, cy)) if angle else Point(spot)
                frame = around(lanes, (point.x, point.y), sizes)
                if frame:
                    shapes = [frame.bounds, *inside(lanes, frame.bounds, within)]
                    turned = [rotate(box(*b), angle, (cx, cy)) for b in shapes]
                    return turned[0], turned[1:]
        return None

    def crossing(self, strip: Polygon, sizes: Sequence[tuple[float, float]]) -> list[Polygon]:
        """Рамки данных размеров (колонны), которые заходят в полосу балки."""
        reach = max((max(size) for size in sizes), default=0.0)
        x0, y0, x1, y1 = strip.bounds
        field = (x0 - reach, y0 - reach, x1 + reach, y1 + reach)
        thin = [box(*b) for b in inside(self.thin, field, sizes)]
        # Две грани балки и две черты поперёк тоже дают рамку: колонну такой ширины
        # доказывает только её собственный тонкий пунктир.
        core = strip.buffer(-_CORNER_PT)
        wide = min(x1 - x0, y1 - y0)
        other = [
            g
            for g in (box(*b) for b in inside(self.flat, field, sizes))
            if not any(g.intersects(own) for own in thin)
            and abs(min(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) - wide) > 1
        ]
        return [g for g in [*thin, *other] if g.intersection(core).area > 1]

    def _near(self, label: Polygon, reach: float) -> list[Seg]:
        return [self.segs[int(i)] for i in self.tree.query(label, "dwithin", reach)]

    def _skews(self, label: Polygon, reach: float) -> list[float]:
        """Направления повёрнутых линий рядом с маркой, градусы в пределах четверти."""
        length: dict[float, float] = defaultdict(float)
        for s in self._near(label, reach):
            (ax, ay), (bx, by) = s.line.coords
            angle = round(degrees(atan2(by - ay, bx - ax) % (pi / 2)), 1) % 90
            if 0.3 < angle < 89.7:
                length[angle] += s.line.length
        return sorted(length, key=lambda a: -length[a])[:3]

    def _turned(self, label: Polygon, angle: float, reach: float) -> list[Seg]:
        center = ((label.bounds[0] + label.bounds[2]) / 2, (label.bounds[1] + label.bounds[3]) / 2)
        return [
            Seg(LineString(rotate(s.line, -angle, center).coords), s.pen, s.solid, s.gray)
            for s in self._near(label, reach + _ASIDE_PT)
        ]
