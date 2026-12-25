"""Признаки шахт и лестниц на линейном плане. Не вычитать из плиты автоматически."""
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, isfinite

from shapely import union_all
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize
from shapely.strtree import STRtree

from cad_monolith.geom import parts_of

PointXY = tuple[float, float]
Stroke = tuple[PointXY, PointXY, float]
TextBox = tuple[float, float, float, float, str]
Lead = tuple[Polygon, list[tuple[PointXY, PointXY]]]
_LEVEL = re.compile(r"[+\-−±]?\d+[.,]\d{3}")
# Просвет между строками одной подписи; строка высотой около 10 pt.
_ROW_GAP_PT = 3.
# Начало прямой выноски от текста: у выносок 3,4 и 4,4 pt, у размерных линий от 7,9.
_STRAIGHT_LEAD_PT = 6.
# Сторона рамки, закрытая толстыми линиями: у нарисованных рамок от 0,999, у прочих знаков до 0,952.
_FRAME_SHARE = .98


@dataclass(frozen=True)
class ShaftMark:
    shape: Polygon
    elbow: PointXY
    sides: tuple[float, ...]
    wall_share: float
    overlap: float
    # Весь контур нарисован линией толще знака: отверстие подтверждает сама рамка.
    framed: bool = False


def _parts(geom: BaseGeometry) -> list[BaseGeometry]:
    """Отрезки без крошек, которые остаются в углах после вычитания полосы линий."""
    return [g for g in parts_of(geom) if g.length > .35]


def _doorway(side: LineString, left: BaseGeometry, walls: BaseGeometry, reach: float) -> bool:
    """Просвет стороны — один проём между простенками, которые подходят от обоих углов шахты."""
    gaps = _parts(left)
    if len(gaps) != 1:
        return False
    stubs = _parts(side.difference(gaps[0].buffer(.01)))
    return all(
        any(p.length >= reach and p.distance(Point(end)) < .4
            and p.difference(walls).length < .1*p.length for p in stubs)
        for end in (side.coords[0], side.coords[-1])
    )


# Проём в стене толстым пунктиром: просвет между штрихами и доля штрихов на стороне шахты.
_DASH_GAP_MM = 300.
_DASH_SHARE = .6


def _dashed_opening(
    side: LineString, share: float, left: BaseGeometry, walls: BaseGeometry, mm_per_pt: float,
) -> bool:
    """Сторону между двумя стенами закрывает проём, начерченный пунктиром."""
    gaps = _parts(left)
    return (
        share >= _DASH_SHARE
        and len(gaps) >= 2
        and all(g.length*mm_per_pt <= _DASH_GAP_MM for g in gaps)
        and all(walls.distance(Point(end)) < .5 for end in (side.coords[0], side.coords[-1]))
    )


def _cell(
    rect: Polygon, mark: LineString, edges: Sequence[LineString], slack: float
) -> Polygon | None:
    """Замкнутая ячейка толстых линий под знаком, когда шахта не прямоугольная.

    Знак целиком внутри и концами стоит на границе у углов. Ячейка вдвое больше или меньше
    прямоугольника знака — уже другое помещение или обрезок.
    """
    tips = [Point(mark.coords[0]), Point(mark.coords[-1])]
    for face in polygonize(union_all(list(edges), grid_size=.12)):
        cell = Polygon(face.exterior)
        if (.5*rect.area <= cell.area <= 2*rect.area and cell.buffer(.5).covers(mark)
                and all(cell.exterior.distance(t) < .5
                        and MultiPoint(cell.exterior.coords).distance(t) <= slack for t in tips)):
            return cell
    return None


def shaft_marks(
    strokes: Sequence[Stroke], walls: BaseGeometry, mm_per_pt: float, *,
    min_side_mm: float = 500., min_framed_mm: float = 100.,
    unframed: list[Polygon] | None = None,
) -> list[ShaftMark]:
    """Два наклонных отрезка с общим изломом и независимая опора четырёх сторон.

    Полная рамка сама подтверждает отверстие, поэтому для неё предел стороны ниже: min_framed_mm.
    В `unframed` попадают прямоугольники знаков, у которых рамка не собралась.
    """
    if not isfinite(mm_per_pt) or mm_per_pt <= 0:
        raise ValueError("invalid_scale")
    if not (isfinite(min_side_mm) and 0 < min_framed_mm <= min_side_mm <= 6500):
        raise ValueError("invalid_side")
    joints: dict[tuple[PointXY, float], set[PointXY]] = defaultdict(set)
    edges: list[tuple[LineString, float]] = []
    for a, b, pen in strokes:
        dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
        if min(dx, dy) < .1:
            if max(dx, dy) > 1:
                edges.append((LineString([a, b]), pen))
        elif hypot(dx, dy)*mm_per_pt >= .7*min_framed_mm:
            # Общий конец двух отрезков CAD пишет с шумом в пятом знаке.
            p, q = (round(a[0], 2), round(a[1], 2)), (round(b[0], 2), round(b[1], 2))
            joints[p, pen].add(q)
            joints[q, pen].add(p)
    result: dict[tuple[float, ...], ShaftMark] = {}
    tree = STRtree([edge for edge, _ in edges])
    wall_band = walls.buffer(.5)
    for (joint, pen), tips in joints.items():
        if len(tips) != 2:
            continue
        a, b = sorted(tips)
        dx, dy = b[0]-a[0], b[1]-a[1]
        small, large = sorted((abs(dx)*mm_per_pt, abs(dy)*mm_per_pt))
        if small < min_framed_mm:
            continue
        u, v = (joint[0]-a[0])/dx, (joint[1]-a[1])/dy
        if not (.025 < min(u, v) < .35 and .65 < max(u, v) < .975):
            continue
        shape = box(a[0], min(a[1], b[1]), b[0], max(a[1], b[1]))
        sides, gaps, dashed = [], [], []
        for start, end in pairwise(shape.exterior.coords):
            side = LineString([start, end])
            left = side
            bold = side
            for idx in tree.query(side.buffer(.35)):
                edge, width = edges[int(idx)]
                if width > pen and edge.distance(side) < .35:
                    left = left.difference(edge.buffer(.35, cap_style=2))
                    if width >= 3*pen:
                        bold = bold.difference(edge.buffer(.35, cap_style=2))
            sides.append(1-left.length/side.length)
            # Пунктир обязан быть толстым, как обводка стен; сплошной средней линией чертят край.
            dashed.append(_dashed_opening(
                side, 1-bold.length/side.length, left, wall_band, mm_per_pt))
            if sides[-1] < .90 and not dashed[-1]:
                gaps.append((side, left))
        framed = all(s >= _FRAME_SHARE or d for s, d in zip(sides, dashed, strict=True))
        if not framed and small < min_side_mm:
            if unframed is not None:
                unframed.append(shape)
            continue
        # У проходного лифта проёмы с двух сторон, все четыре угла держат простенки от 100 мм.
        doors = large <= 6500 and all(
            _doorway(side, left, wall_band, 100/mm_per_pt) for side, left in gaps
        )
        if gaps and not (len(gaps) <= 2 and doors):
            near = [edges[int(i)] for i in tree.query(shape.buffer(2000/mm_per_pt))]
            frame = [edge for edge, width in near if width > pen]
            cell = _cell(shape, LineString([a, joint, b]), frame, 500/mm_per_pt)
            if cell is None:
                if unframed is not None:
                    unframed.append(shape)
                continue
            shape, framed = cell, True
        result[shape.bounds] = ShaftMark(
            shape, joint, tuple(sides),
            shape.boundary.intersection(wall_band).length/shape.length,
            shape.intersection(walls).area/shape.area,
            framed,
        )
    return list(result.values())


def level_labels(words: Sequence[TextBox], thickness: re.Pattern[str]) -> list[Polygon]:
    """Подписи «отметка / t=…» целиком: выноска приходит и к строке толщины, и к строке отметки."""
    levels = [box(*w[:4]) for w in words if _LEVEL.fullmatch(w[4])]
    return [
        box(*union_all([label, *(v for v in levels if v.distance(label) <= _ROW_GAP_PT)]).bounds)
        for label in (box(*w[:4]) for w in words if thickness.fullmatch(w[4]))
    ]


def label_leads(labels: Sequence[Polygon], strokes: Sequence[Stroke]) -> list[Lead]:
    """К каждой подписи — её выноски: первым стоит конец у подписи.

    Наклонная выноска начинается рядом с подписью. Прямую отличает от размерной линии начало
    вплотную к рамке подписи напротив текста.
    """
    result: list[Lead] = []
    for label in labels:
        x0, y0, x1, y1 = label.bounds
        reach = .6*max(x1-x0, y1-y0)
        lines: list[tuple[PointXY, PointXY]] = []
        for a, b, _ in strokes:
            straight = min(abs(a[0]-b[0]), abs(a[1]-b[1])) < .1
            for tip, end in ((a, b), (b, a)):
                dx, dy = max(x0-tip[0], 0, tip[0]-x1), max(y0-tip[1], 0, tip[1]-y1)
                if hypot(dx, dy) > (_STRAIGHT_LEAD_PT if straight else reach):
                    continue
                along = dy if abs(a[0]-b[0]) < .1 else dx
                if not straight or 0 < along == hypot(dx, dy):
                    lines.append((tip, end))
        result.append((label, lines))
    return result


def is_pit(shape: Polygon, leads: Sequence[Lead]) -> bool:
    """Приямок: у ячейки своя подпись толщины «t=…», значит плита там есть, но ниже.

    Подпись стоит в самой ячейке или связана с ней выноской. Подпись внутри с выноской
    наружу относится к соседней площадке и ничего не говорит о ячейке.
    """
    around, inside = shape.buffer(.5), shape.buffer(-.5)
    for label, lines in leads:
        own = shape.contains(label.centroid)
        # Штрих соседней стены и знак отверстия — не выноски: они целиком по одну сторону рамки.
        crossing = any(
            inside.contains(Point(tip)) and not around.contains(Point(end)) if own
            else inside.contains(Point(end)) and not around.contains(Point(tip))
            for tip, end in lines
        )
        if own != crossing:
            return True
    return False


def stair_runs(strokes: Sequence[Stroke], mm_per_pt: float) -> list[Polygon]:
    """Полоса регулярных ступеней — только ориентир для проверки лестницы."""
    if not isfinite(mm_per_pt) or mm_per_pt <= 0:
        raise ValueError("invalid_scale")
    groups: dict[tuple[int, float, float, float], set[float]] = defaultdict(set)
    for a, b, pen in strokes:
        for axis in (0, 1):
            if abs(a[axis]-b[axis]) > .1:
                continue
            lo, hi = sorted((a[1-axis], b[1-axis]))
            if 750 <= (hi-lo)*mm_per_pt <= 2400:
                groups[axis, round(lo, 1), round(hi, 1), pen].add(a[axis])
    found: list[Polygon] = []
    for (axis, lo, hi, _), values in groups.items():
        positions = sorted(values)
        first = 0
        for i in range(1, len(positions)+1):
            if i < len(positions):
                gap = (positions[i]-positions[i-1])*mm_per_pt
                pitch = (positions[first+1]-positions[first])*mm_per_pt
                if 220 <= gap <= 360 and abs(gap-pitch) <= 15:
                    continue
            if i-first >= 6:
                x, y = positions[first], positions[i-1]
                found.append(box(x, lo, y, hi) if axis == 0 else box(lo, x, hi, y))
            first = i
    return found
