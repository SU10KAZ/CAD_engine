"""Геометрия на модели листа cad_mep: точки на лицевой грани стены, узлы сетки, пути и длины."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from itertools import pairwise

from shapely.errors import GEOSException
from shapely.geometry import LineString

from cad_eom.model import Pt
from cad_mep.rooms import Model
from cad_mep.route import RouteGrid

AXES: tuple[Pt, ...] = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))


def add(a: Pt, b: Pt, k: float = 1.0) -> Pt:
    return (a[0] + b[0] * k, a[1] + b[1] * k)


def sub(a: Pt, b: Pt) -> Pt:
    return (a[0] - b[0], a[1] - b[1])


def dot(a: Pt, b: Pt) -> float:
    return a[0] * b[0] + a[1] * b[1]


def dist(a: Pt, b: Pt) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(v: Pt) -> Pt:
    n = math.hypot(v[0], v[1]) or 1.0
    return (v[0] / n, v[1] / n)


def perp(v: Pt) -> Pt:
    return (-v[1], v[0])


def axis_snap(v: Pt) -> Pt:
    """Ближайшее к v направление оси (план листа — в осях)."""
    if abs(v[0]) >= abs(v[1]):
        return (1.0 if v[0] >= 0 else -1.0, 0.0)
    return (0.0, 1.0 if v[1] >= 0 else -1.0)


def comp_at(m: Model, p: Pt) -> int:
    """Помещение растра помещений (шаг grid_room_mm) в точке; 0 — стена, проём или вне плана."""
    iy, ix = m.gr.ij(p[0], p[1])
    if not m.gr.inside(iy, ix):
        return 0
    return int(m.lab[iy, ix])


def face_along(m: Model, comp: int, start: Pt, d: Pt, max_mm: float) -> Pt | None:
    """Из точки start внутри помещения comp по направлению d до выхода из помещения: граница.

    Граница помещения на растре — лицевая грань стены с точностью до половины клетки растра.
    """
    if comp_at(m, start) != comp:
        return None
    step = m.gr.step / 2
    k = 1
    while k * step <= max_mm:
        q = add(start, d, k * step)
        if comp_at(m, q) != comp:
            return add(start, d, (k - 0.5) * step)
        k += 1
    return None


def wall_near(m: Model, comp: int, p: Pt, reach: float) -> tuple[Pt, Pt] | None:
    """Ближайшая по осям лицевая грань стены помещения от точки p: (точка грани, нормаль в помещение)."""
    best: tuple[float, Pt, Pt] | None = None
    for d in AXES:
        f = face_along(m, comp, p, d, reach)
        if f is None:
            continue
        r = dist(f, p)
        if best is None or r < best[0] - 1e-6:
            best = (r, f, (-d[0], -d[1]))
    return (best[1], best[2]) if best is not None else None


def flat_face(m: Model, comp: int, face: Pt, normal: Pt, half_w: float, tol: float) -> bool:
    """Под краями прибора шириной 2·half_w лицевая грань на той же глубине (ровная стена)."""
    t = perp(normal)
    for s in (-1.0, 1.0):
        edge = add(face, t, s * half_w)
        start = add(edge, normal, 300.0)
        f = face_along(m, comp, start, (-normal[0], -normal[1]), 600.0)
        if f is None or abs(dot(sub(f, face), normal)) > tol:
            return False
    return True


def node_xy(rg: RouteGrid, node: int) -> Pt:
    return (float(rg.xy[node][0]), float(rg.xy[node][1]))


def path_pts(rg: RouteGrid, path: Sequence[int], tol: float) -> list[Pt]:
    """Узлы пути -> точки, упрощённые с допуском tol (концы сохраняются)."""
    pts = [node_xy(rg, n) for n in path]
    if len(pts) <= 2 or tol <= 0:
        return pts
    line = LineString(pts)
    with contextlib.suppress(GEOSException):
        simple = line.simplify(tol, preserve_topology=False)
        if isinstance(simple, LineString) and len(simple.coords) >= 2:
            return [(float(x), float(y)) for x, y in simple.coords]
    return pts


def plan_len(pts: Sequence[Pt]) -> float:
    return float(sum(dist(a, b) for a, b in pairwise(pts)))


class GridTree:
    """Дерево трассы на узлах сетки: каждый новый путь от корня обрезается у первого узла, который
    уже в дереве (идя от цели к корню). Объединение путей Дейкстры по состояниям (клетка,
    направление) деревом не обязано быть: к одной клетке пути приходят разными предшественниками."""

    def __init__(self, root: int) -> None:
        self.root = root
        self.parent: dict[int, int] = {root: -1}
        self.tails: list[list[int]] = []

    def add(self, path: Sequence[int]) -> bool:
        """Путь от корня до цели; False — путь не касается дерева."""
        j = len(path) - 1
        while j >= 0 and path[j] not in self.parent:
            j -= 1
        if j < 0:
            return False
        tail = list(path[j:])
        for a, b in pairwise(tail):
            self.parent[b] = a
        if len(tail) > 1:
            self.tails.append(tail)
        return True

    def path_to(self, node: int) -> list[int]:
        """Путь по дереву от корня до узла (пусто, если узла нет в дереве)."""
        if node not in self.parent:
            return []
        out = [node]
        while self.parent[out[-1]] >= 0:
            out.append(self.parent[out[-1]])
        return out[::-1]
