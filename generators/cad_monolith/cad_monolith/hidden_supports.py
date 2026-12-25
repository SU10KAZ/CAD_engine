"""Колонны и пилоны под балкой, начерченные невидимыми линиями поперёк неё.

Размер берётся с самого листа: пара черт обязана повторить длину заштрихованной вертикали.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from math import dist

from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import polygons_of
from cad_monolith.sheet_marks import THIN, Seg, dashed

# Перо невидимых линий: на К1–К8 и П — 2 пера штриховки.
_HIDDEN = (THIN, 2.9)
# Черта от грани до грани: концы не дальше от них.
_AT_FACE_PT = 1.2
# Длина пары черт и вертикали листа: на К1–К8 расходятся до 5 мм, у чужих пар — от 20 мм.
_SIZE_MM = 12.0
_WIDTH_MM = 30.0
# Размер, встреченный на листе один раз, колонну под балкой не доказывает.
_SEEN = 2


def _sizes(walls: BaseGeometry, k: float) -> Counter[tuple[int, int]]:
    """Стороны прямоугольных вертикалей листа, мм с шагом 10: короткая и длинная."""
    found: Counter[tuple[int, int]] = Counter()
    for shape in polygons_of(walls):
        frame = shape.minimum_rotated_rectangle
        if not isinstance(frame, Polygon) or shape.area < 0.97 * frame.area:
            continue
        a, b, c = frame.exterior.coords[:3]
        low, high = sorted((dist(a, b) * k, dist(b, c) * k))
        found[round(low / 10) * 10, round(high / 10) * 10] += 1
    return found


def _across(strip: Polygon, lines: Sequence[LineString], tree: STRtree) -> list[LineString]:
    """Черты поперёк полосы от грани до грани."""
    edge = strip.exterior
    found: list[LineString] = []
    for i in tree.query(strip, "intersects"):
        line = lines[int(i)]
        a, b = (Point(p) for p in line.coords)
        middle = line.interpolate(0.5, normalized=True)
        if (
            edge.distance(a) <= _AT_FACE_PT
            and edge.distance(b) <= _AT_FACE_PT
            and strip.contains(middle)
            and edge.distance(middle) > 0.35 * line.length
            and not any(line.hausdorff_distance(g) < 0.6 for g in found)
        ):
            found.append(line)
    return found


def _pair(
    a: LineString, b: LineString, strip: Polygon, sizes: Iterable[tuple[int, int]], k: float
) -> Polygon | None:
    """Место между чертами, если они стоят друг против друга на длину вертикали листа."""
    gap = a.centroid.distance(b.centroid)
    if not any(
        abs(gap * k - long) <= _SIZE_MM and a.length * k <= short + _WIDTH_MM
        for short, long in sizes
    ):
        return None
    hull = a.union(b).convex_hull
    # У параллельных черт друг против друга площадь равна длине на просвет.
    if not isinstance(hull, Polygon) or hull.area <= 0.95 * gap * max(a.length, b.length):
        return None
    return hull if hull.intersection(strip).area > 0.95 * hull.area else None


def find(
    strips: Iterable[Polygon], segs: Sequence[Seg], walls: BaseGeometry, k: float
) -> list[Polygon]:
    """Места опор внутри полос балок. Черта с двумя возможными парами опору не доказывает."""
    sizes = [size for size, n in _sizes(walls, k).items() if n >= _SEEN]
    if not sizes:
        return []
    hidden = [s.line for s in segs if s.solid and _HIDDEN[0] < s.pen <= _HIDDEN[1]]
    lines = [g for g in [*hidden, *dashed(segs)] if len(g.coords) == 2]
    tree = STRtree(lines)
    result: list[Polygon] = []
    for strip in strips:
        across = _across(strip, lines, tree)
        pairs = [
            (i, j, shape)
            for i, a in enumerate(across)
            for j in range(i + 1, len(across))
            if (shape := _pair(a, across[j], strip, sizes, k)) is not None
        ]
        uses = Counter(n for i, j, _ in pairs for n in (i, j))
        result += [shape for i, j, shape in pairs if uses[i] == uses[j] == 1]
    return result
