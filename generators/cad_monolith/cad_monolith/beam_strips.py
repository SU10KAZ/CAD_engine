"""Полоса балки на плане: две параллельные линии с шагом b от острия выноски до опор."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, copysign, cos, degrees, dist, hypot, radians, sin

from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import polygons_of
from cad_monolith.sheet_marks import THIN, PointXY, Seg, dashed

_LINK_PT = 6.5
# Перо грани: тонкая линия — размер или выноска, толще 7,3 пера — знак разреза.
_FACE = (0.8, 7.3)
_DASHED = 2.0
# Хотя бы одна грань — средняя или толстая линия.
STRONG = 1.9
STEP_PT = 2.5
# Штрих с просветом 17 pt; грань, пропавшая дольше, кончилась.
LOST_PT = 16.0
# Доля длины, на которой видны обе грани.
_SEEN = 0.45
_MAX_STEPS = 1500
# Доля ширины балки, которую закрывает черта её торца.
_CLOSING = 0.6
# Марка стоит у грани балки: до 6 pt на П.
BESIDE_PT = 14.0
_PROBE_PT = 2.0


@dataclass(frozen=True)
class Face:
    """Линия вдоль балки в сечении поперёк неё: смещение от оси, перо, направление."""

    offset: float
    pen: float
    along: PointXY
    line: LineString


class Lines:
    """Отрезки листа с поиском по месту: тонкие для выносок, прочие для граней."""

    def __init__(self, segs: Sequence[Seg]) -> None:
        self.segs = segs
        self.tree = STRtree([s.line for s in segs])

    @classmethod
    def joined(cls, segs: Sequence[Seg]) -> Lines:
        """Пунктир обеих граней идёт вразбежку: для поиска пары штрихи склеиваются."""
        middle = [Seg(g, _DASHED, True, 0.0) for g in dashed(segs)]
        return cls([*segs, *middle])

    def near(self, shape: BaseGeometry, reach: float) -> list[int]:
        return [int(i) for i in self.tree.query(shape, "dwithin", reach)]

    def tips(self, label: Polygon, along: PointXY) -> list[PointXY]:
        """Концы выносок: от концов полки, параллельной тексту."""
        ux, uy = along
        ends = [x * ux + y * uy for x, y in label.exterior.coords]
        low, high = min(ends), max(ends)
        wide = high - low
        shelves: list[int] = []
        for i in self.near(label, 10.0):
            line = self.segs[i].line
            if self.segs[i].pen > THIN or not 0.5 * wide <= line.length <= 3 * wide + 40:
                continue
            (ax, ay), (bx, by) = line.coords
            if abs((bx - ax) * uy - (by - ay) * ux) > 0.02 * line.length:
                continue
            p, q = sorted((ax * ux + ay * uy, bx * ux + by * uy))
            if min(q, high) - max(p, low) > 0.6 * wide:
                shelves.append(i)
        found: list[PointXY] = []
        for shelf in shelves:
            for end in self.segs[shelf].line.coords:
                for i in self.near(Point(end), _LINK_PT):
                    seg = self.segs[i]
                    if i in shelves or seg.pen > THIN or seg.line.length < 8:
                        continue
                    a, b = seg.line.coords
                    if abs((b[0] - a[0]) * uy - (b[1] - a[1]) * ux) < 0.05 * seg.line.length:
                        continue
                    for start, tip in ((a, b), (b, a)):
                        # Поводок продолжает полку до 5,4 pt; рядом с ним выноска не начинается.
                        aside = abs((start[0] - end[0]) * uy - (start[1] - end[1]) * ux)
                        if (
                            dist(start, end) <= _LINK_PT
                            and (aside < 0.5 or dist(start, end) < 3)
                            and all(dist(tip, q) > 1 for q in found)
                        ):
                            found.append(tip)
        return found

    def faces(self, at: PointXY, along: PointXY, reach: float) -> list[Face]:
        """Линии, идущие вдоль балки, на перпендикуляре через точку оси."""
        nx, ny = -along[1], along[0]
        ray = LineString(
            [(at[0] - nx * reach, at[1] - ny * reach), (at[0] + nx * reach, at[1] + ny * reach)]
        )
        found: list[Face] = []
        for i in self.tree.query(ray, "intersects"):
            seg = self.segs[int(i)]
            if not _FACE[0] < seg.pen <= _FACE[1] or seg.line.length < 0.4:
                continue
            (ax, ay), (bx, by) = seg.line.coords
            ex, ey = (bx - ax) / seg.line.length, (by - ay) / seg.line.length
            turn = ex * along[0] + ey * along[1]
            cut = seg.line.intersection(ray)
            if abs(turn) < 0.94 or not isinstance(cut, Point):
                continue
            sign = copysign(1.0, turn)
            offset = (cut.x - at[0]) * nx + (cut.y - at[1]) * ny
            found.append(Face(offset, seg.pen, (ex * sign, ey * sign), seg.line))
        return found

    def closing(self, at: PointXY, way: PointXY, wide: float) -> float | None:
        """Черта поперёк балки у места, где кончились грани: расстояние до неё по оси.

        Торец бывает из нескольких отрезков: пунктир и грань колонны на одной прямой.
        """
        ahead = [(at[0] + way[0] * t, at[1] + way[1] * t) for t in (-LOST_PT / 2, LOST_PT)]
        body = LineString(ahead).buffer(wide / 2, cap_style="flat")
        rows: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        for i in self.tree.query(body, "intersects"):
            seg = self.segs[int(i)]
            if not 1.25 < seg.pen <= _FACE[1]:
                continue
            (la, oa), (lb, ob) = (_place(q, at, way) for q in seg.line.coords)
            if abs(oa - ob) < 0.5 or abs(la - lb) > 0.35 * abs(oa - ob):
                continue
            # Где прямая отрезка пересекает ось балки.
            on_axis = la + (lb - la) * -oa / (ob - oa)
            span = sorted(max(-wide / 2, min(wide / 2, v)) for v in (oa, ob))
            for lane in (round(on_axis), round(on_axis) + 1):
                rows[lane].append((span[0], span[1], on_axis))
        found = []
        for row in rows.values():
            done, total = -wide / 2, 0.0
            for low, high, _ in sorted(row):
                total += max(0.0, high - max(low, done))
                done = max(done, high)
            if total >= _CLOSING * wide:
                found.append(sum(q[2] for q in row) / len(row))
        return min((v for v in found if -LOST_PT / 2 <= v <= LOST_PT), key=abs, default=None)


def _place(point: PointXY, at: PointXY, way: PointXY) -> PointXY:
    """Точка в осях балки: вдоль и поперёк."""
    dx, dy = point[0] - at[0], point[1] - at[1]
    return dx * way[0] + dy * way[1], dy * way[0] - dx * way[1]


def pair_at(
    faces: Sequence[Face],
    widths: tuple[float, float],
    *,
    centred: bool,
    before: tuple[Face, Face] | None = None,
) -> tuple[Face, Face] | None:
    """Две грани с шагом балки: вокруг острия выноски либо вокруг уже найденной оси.

    У балки переменной ширины рядом идёт край нижней плиты: держаться той же линии (before),
    а начинать с самой длинной.
    """
    best: tuple[float, Face, Face] | None = None
    for a in faces:
        for b in faces:
            gap = b.offset - a.offset
            slack = 0.04 * widths[1] + 0.2
            miss = max(widths[0] - gap, gap - widths[1], 0.0)
            if gap <= 0 or miss > slack or max(a.pen, b.pen) < STRONG:
                continue
            middle = abs(a.offset + b.offset) / 2
            if centred:
                if middle > 0.8:
                    continue
                cost = miss + 0.6 * middle
                if before:
                    cost += (a.line is not before[0].line) + (b.line is not before[1].line)
            elif a.offset <= 1.2 and b.offset >= -1.2:
                cost = 3 * miss + (0.0 if min(a.pen, b.pen) > 1.25 else 0.6)
                if widths[0] < widths[1]:
                    cost -= 0.02 * min(max(a.line.length, b.line.length), 100.0)
            else:
                continue
            if best is None or cost < best[0]:
                best = cost, a, b
    return None if best is None else (best[1], best[2])


type _Cut = tuple[PointXY, PointXY, float]


@dataclass(frozen=True)
class _Path:
    """Сечения вдоль балки: точка оси, направление, ширина."""

    cuts: list[_Cut]
    seen: int
    end: str


def _march(
    lines: Lines,
    start: PointXY,
    along: PointXY,
    wide: float,
    widths: tuple[float, float],
    solid: BaseGeometry,
) -> _Path:
    """От точки оси вдоль граней до опоры или до места, где грани кончились."""
    at, way = start, along
    cuts: list[_Cut] = [(start, along, wide)]
    lost, seen = 0.0, 0
    # Ширина «200...400» меняется плавно, у прочих балок она постоянна.
    drift = 1.0 if widths[0] < widths[1] else 0.0
    kept: tuple[Face, Face] | None = None
    for _ in range(_MAX_STEPS):
        step = (at[0] + way[0] * STEP_PT, at[1] + way[1] * STEP_PT)
        if solid.contains(Point(step)):
            return _Path([*cuts, (step, way, wide)], seen, "support")
        faces = lines.faces(step, way, wide * 0.8 + 1)
        allowed = (max(widths[0], wide - drift), min(widths[1], wide + drift))
        pair = pair_at(faces, allowed if drift else (wide, wide), centred=True, before=kept)
        nx, ny = -way[1], way[0]
        if pair:
            shift = (pair[0].offset + pair[1].offset) / 2
            if drift:
                wide, kept = pair[1].offset - pair[0].offset, pair
            ex = pair[0].along[0] + pair[1].along[0]
            ey = pair[0].along[1] + pair[1].along[1]
            size = hypot(ex, ey)
            way, seen, lost = (ex / size, ey / size), seen + 1, 0.0
        else:
            one = [f for f in faces if abs(abs(f.offset) - wide / 2) < 0.5 and f.pen > 1.25]
            lost += STEP_PT * (0.5 if one else 1)
            shift = one[0].offset - copysign(wide / 2, one[0].offset) if one else 0.0
            way = one[0].along if one else way
            if kept:
                # В просвете пунктира грань переменной балки идёт дальше по своей прямой.
                low, high = (_reach(f.line, step, (nx, ny)) for f in kept)
                if low is not None and high is not None and allowed[0] <= high - low <= allowed[1]:
                    shift, wide, way = (low + high) / 2, high - low, kept[0].along
        at = (step[0] + nx * shift, step[1] + ny * shift)
        cuts.append((at, way, wide))
        if lost > LOST_PT:
            cuts = cuts[: max(1, len(cuts) - int(LOST_PT / STEP_PT))]
            at, way, wide = cuts[-1]
            rest = lines.closing(at, way, wide)
            if rest is None:
                return _Path(cuts, seen, "open")
            end = (at[0] + way[0] * rest, at[1] + way[1] * rest)
            while len(cuts) > 1 and _place(cuts[-1][0], at, way)[0] > rest - 0.1:
                cuts = cuts[:-1]
            return _Path([*cuts, (end, way, wide)], seen, "drawn")
    return _Path(cuts, seen, "open")


def _reach(line: LineString, at: PointXY, across: PointXY) -> float | None:
    """Смещение прямой, продолженной за отрезок, на перпендикуляре к оси."""
    (ax, ay), (bx, by) = line.coords
    ex, ey = bx - ax, by - ay
    turn = across[0] * ey - across[1] * ex
    if abs(turn) < 1e-6:
        return None
    return ((ax - at[0]) * ey - (ay - at[1]) * ex) / turn


@dataclass(frozen=True)
class Strip:
    shape: Polygon
    wide: float
    length: float
    ends: tuple[str, str]
    seen: float
    outlets: tuple[tuple[PointXY, PointXY], tuple[PointXY, PointXY]]

    @property
    def tips(self) -> tuple[PointXY, PointXY]:
        return self.outlets[0][0], self.outlets[1][0]


def strip_from(
    lines: Lines,
    centre: PointXY,
    along: PointXY,
    wide: float,
    widths: tuple[float, float],
    solid: BaseGeometry,
) -> Strip | None:
    ahead = _march(lines, centre, along, wide, widths, solid)
    back = _march(lines, centre, (-along[0], -along[1]), wide, widths, solid)
    behind = [(p, (-w[0], -w[1]), b) for p, w, b in reversed(back.cuts)]
    cuts = [*behind, *ahead.cuts[1:]]
    if len(cuts) < 3:
        return None
    axis = LineString([p for p, _, _ in cuts])
    seen = (ahead.seen + back.seen) * STEP_PT / axis.length
    if axis.length < wide or seen < _SEEN:
        return None
    body = _body(cuts, axis, variable=widths[0] < widths[1]).difference(solid)
    parts = [g for g in polygons_of(body) if g.distance(Point(centre)) < 1]
    if not parts:
        return None
    mean = sum(b for _, _, b in cuts) / len(cuts)
    return Strip(
        parts[0],
        mean,
        parts[0].area / mean,
        (back.end, ahead.end),
        min(seen, 1.0),
        (
            (back.cuts[-1][0], back.cuts[-1][1]),
            (ahead.cuts[-1][0], ahead.cuts[-1][1]),
        ),
    )


def _body(cuts: Sequence[_Cut], axis: LineString, *, variable: bool) -> BaseGeometry:
    if not variable:
        return axis.simplify(0.2).buffer(cuts[0][2] / 2, cap_style="flat")
    sides = [
        [(p[0] - sign * w[1] * b / 2, p[1] + sign * w[0] * b / 2) for p, w, b in cuts]
        for sign in (1, -1)
    ]
    return Polygon([*sides[0], *reversed(sides[1])]).buffer(0).simplify(0.1)


def strip_at(
    lines: Lines, tip: PointXY, widths: tuple[float, float], solid: BaseGeometry
) -> Strip | None:
    """Лучшая полоса у острия выноски: направления — от линий рядом с ним."""
    angles: Counter[int] = Counter()
    for i in lines.near(Point(tip), widths[1] + 2):
        seg = lines.segs[i]
        if seg.pen > 1.25 and seg.line.length > 0.8:
            (ax, ay), (bx, by) = seg.line.coords
            angle = round(degrees(atan2(by - ay, bx - ax)) % 180 / 3) * 3 % 180
            angles[angle] += round(10 * min(seg.line.length, 20))
    best: tuple[float, Strip] | None = None
    for angle, _ in angles.most_common(10):
        along = (cos(radians(angle)), sin(radians(angle)))
        spare: tuple[PointXY, tuple[Face, Face]] | None = None
        for shift in (0, 6, -6, 12, -12):
            at = (tip[0] + along[0] * shift, tip[1] + along[1] * shift)
            pair = pair_at(lines.faces(at, along, widths[1] + 1.5), widths, centred=False)
            if pair and min(pair[0].pen, pair[1].pen) > 1.25:
                break
            # Тонкая грань — чаще размерная линия: в просвете пунктира она не заменяет его.
            spare = spare or (pair and (at, pair))
        else:
            if spare is None:
                continue
            at, pair = spare
        middle = (pair[0].offset + pair[1].offset) / 2
        wide = pair[1].offset - pair[0].offset
        centre = (at[0] - along[1] * middle, at[1] + along[0] * middle)
        if solid.contains(Point(centre)):
            continue
        strip = strip_from(lines, centre, along, wide, widths, solid)
        if strip is None:
            continue
        miss = max(widths[0] - wide, wide - widths[1], 0.0)
        score = (
            strip.seen
            - 0.9 * miss
            + 0.1 * min(strip.length / wide, 4)
            + 0.1 * strip.ends.count("support")
        )
        if best is None or score > best[0]:
            best = score, strip
    return None if best is None else best[1]


def strip_beside(
    lines: Lines, label: Polygon, along: PointXY, wide: float, solid: BaseGeometry
) -> Strip | None:
    """Полоса ширины wide вдоль марки, которая стоит рядом с балкой или на ней."""
    middle, across = label.centroid, (-along[1], along[0])
    best: tuple[float, Strip] | None = None
    for step in range(int((BESIDE_PT + wide) / _PROBE_PT) + 1):
        for sign in (1, -1) if step else (1,):
            shift = sign * step * _PROBE_PT
            at = (middle.x + across[0] * shift, middle.y + across[1] * shift)
            pair = pair_at(lines.faces(at, along, wide + 1.5), (wide, wide), centred=False)
            # Грани марки — не тоньше пунктира: тонкая линия рядом с ней — размер или выноска.
            if not pair or min(pair[0].pen, pair[1].pen) <= 1.25:
                continue
            off = (pair[0].offset + pair[1].offset) / 2
            centre = (at[0] + across[0] * off, at[1] + across[1] * off)
            if solid.contains(Point(centre)):
                continue
            strip = strip_from(lines, centre, along, wide, (wide, wide), solid)
            if strip is None:
                continue
            away = strip.shape.distance(label)
            if away <= BESIDE_PT and (best is None or away < best[0] - 0.5):
                best = away, strip
    return None if best is None else best[1]
