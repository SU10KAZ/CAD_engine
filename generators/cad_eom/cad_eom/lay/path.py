"""Ломаная трассы: рамка сечения, смещение линий внутри лотка, повороты, фасонные детали.

Координаты - мм. Рамка сечения: `side` - вправо по ходу, `up` - куда открыт лоток.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from cad_mep.errors import MepError

Vec = tuple[float, float, float]
EPS = 1e-6


def sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a: Sequence[float], b: Sequence[float], k: float = 1.0) -> Vec:
    return (a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def unit(a: Sequence[float]) -> Vec:
    n = norm(a)
    if n < EPS:
        raise MepError("path_zero", "участок трассы нулевой длины")
    return (a[0] / n, a[1] / n, a[2] / n)


def clean(pts: Sequence[Sequence[float]], tol: float = 0.5) -> list[Vec]:
    """Без повторов и точек на прямой."""
    out: list[Vec] = []
    for p in pts:
        q = (float(p[0]), float(p[1]), float(p[2]))
        if out and norm(sub(q, out[-1])) < tol:
            continue
        if len(out) > 1:
            a, b = unit(sub(out[-1], out[-2])), unit(sub(q, out[-1]))
            if dot(a, b) > 1 - 1e-9:
                out.pop()
        out.append(q)
    return out


def length(pts: Sequence[Sequence[float]]) -> float:
    return sum(norm(sub(b, a)) for a, b in itertools.pairwise(pts))


def rotate(v: Vec, axis: Vec, cos: float, sin: float) -> Vec:
    c = cross(axis, v)
    k = dot(axis, v) * (1 - cos)
    return (
        v[0] * cos + c[0] * sin + axis[0] * k,
        v[1] * cos + c[1] * sin + axis[1] * k,
        v[2] * cos + c[2] * sin + axis[2] * k,
    )


def frames(pts: Sequence[Vec], up: Vec | None = None) -> list[tuple[Vec, Vec, Vec]]:
    """Рамка (ход, вправо, вверх) каждого участка: перенос без закручивания.

    На горизонтальных участках `up` всегда вертикальна: лоток не ложится на бок.
    """
    out: list[tuple[Vec, Vec, Vec]] = []
    cur = up
    prev: Vec | None = None
    for a, b in itertools.pairwise(pts):
        d = unit(sub(b, a))
        if abs(d[2]) < 1e-3:
            cur = (0.0, 0.0, 1.0)
        elif cur is None:
            cur = (0.0, 1.0, 0.0) if abs(d[2]) > 0.999 else (0.0, 0.0, 1.0)
        elif prev is not None:
            ax = cross(prev, d)
            s = norm(ax)
            if s > EPS:
                cur = rotate(cur, unit(ax), dot(prev, d), s)
        k = dot(cur, d)
        flat = add(cur, d, -k)
        if norm(flat) < 1e-3:
            flat = (0.0, 1.0, 0.0) if abs(d[2]) > 0.9 else (0.0, 0.0, 1.0)
            flat = add(flat, d, -dot(flat, d))
        cur = unit(flat)
        out.append((d, cross(d, cur), cur))
        prev = d
    return out


def offset(pts: Sequence[Vec], u: float, v: float, up: Vec | None = None) -> list[Vec]:
    """Линия, идущая вдоль трассы со сдвигом `u` вправо и `v` вверх: в вершинах - усовка.

    Если лоток в вершине разворачивается (после стояка выходит в другую сторону), место кабеля до
    и после неё разное: переход делается в самой вершине, а не наискось через весь участок.
    """
    fr = frames(pts, up)
    if not fr:
        return []
    shift = [add(add((0.0, 0.0, 0.0), s, u), n, v) for _, s, n in fr]
    out = [add(pts[0], shift[0])]
    for i in range(1, len(pts) - 1):
        d0, d1 = fr[i - 1][0], fr[i][0]
        bis = add(d0, d1)
        if norm(bis) < 1e-3:
            out += [add(pts[i], shift[i - 1]), add(pts[i], shift[i])]
            continue
        m = unit(bis)
        # точки линии предыдущего и следующего участков в плоскости биссектрисы
        k0 = -dot(shift[i - 1], m) / max(dot(d0, m), 0.2)
        k1 = -dot(shift[i], m) / max(dot(d1, m), 0.2)
        before = add(add(pts[i], shift[i - 1]), d0, k0)
        after = add(add(pts[i], shift[i]), d1, k1)
        out.append(before)
        if norm(sub(after, before)) > 0.5:
            out.append(after)
    out.append(add(pts[-1], shift[-1]))
    return out


@dataclass(frozen=True)
class Joint:
    """Фасонная деталь в вершине ломаной."""

    at: int
    kind: str  # bend_h | bend_in | bend_out
    angle: int
    first: int = -1  # вершины, где деталь начинается и кончается
    last: int = -1


def round_bends(
    pts: Sequence[Vec], radius: float, *, min_angle: float = 10.0
) -> tuple[list[Vec], list[Joint]]:
    """Повороты фасонной деталью: вершина -> дуга из хорд по 30-45°, радиус - по оси лотка.

    Радиус уменьшается, если соседние участки короче касательной. Вид детали: поворот в плане -
    `bend_h`, подъём - `bend_in` (внутренний), опуск - `bend_out` (наружный).
    """
    p = clean(pts)
    out: list[Vec] = [p[0]]
    joints: list[Joint] = []
    for i in range(1, len(p) - 1):
        a, b = sub(p[i], p[i - 1]), sub(p[i + 1], p[i])
        da, db = unit(a), unit(b)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, dot(da, db)))))
        if ang < min_angle:
            out.append(p[i])
            continue
        half = math.tan(math.radians(min(ang, 170)) / 2)
        t = min(radius * half, 0.45 * norm(a), 0.45 * norm(b))
        n = max(1, round(ang / 45)) if ang > 30 else 1
        first = add(p[i], da, -t)
        if ang > 179:
            raise MepError("path_reversal", f"трасса разворачивается назад в точке {i}")
        axis = unit(cross(da, db))
        r = t / half
        centre_dir = unit(cross(axis, da))
        c = add(first, centre_dir, r)
        idx = len(out)
        for k in range(n + 1):
            w = math.radians(ang * k / n)
            out.append(add(c, rotate(sub(first, c), axis, math.cos(w), math.sin(w))))
        dz = db[2] - da[2]
        plan = abs(da[2]) < 0.2 and abs(db[2]) < 0.2
        kind = "bend_h" if plan else ("bend_in" if dz > 0 else "bend_out")
        joints.append(Joint(idx + n // 2, kind, round(ang), idx, idx + n))
    out.append(p[-1])
    return out, joints


def at(pts: Sequence[Vec], s: float) -> tuple[Vec, int]:
    """Точка на расстоянии `s` от начала и номер участка."""
    for i, (a, b) in enumerate(itertools.pairwise(pts)):
        q = norm(sub(b, a))
        if s <= q or i == len(pts) - 2:
            return add(a, sub(b, a), min(1.0, max(0.0, s / q)) if q > EPS else 0.0), i
        s -= q
    raise MepError("path_empty", "в трассе меньше двух точек")


def cut(pts: Sequence[Vec], s0: float, s1: float) -> list[Vec]:
    """Часть ломаной от `s0` до `s1`; `s0 > s1` - в обратную сторону."""
    if s0 > s1:
        return cut(pts, s1, s0)[::-1]
    out = [at(pts, s0)[0]]
    s = 0.0
    for a, b in itertools.pairwise(pts):
        s += norm(sub(b, a))
        if s0 + 0.5 < s < s1 - 0.5:
            out.append(b)
    out.append(at(pts, s1)[0])
    return out


def nearest(pts: Sequence[Vec], p: Sequence[float], *, plan: bool = False) -> tuple[float, float]:
    """(расстояние вдоль, расстояние до ломаной) ближайшей точки; `plan` - без высоты."""
    best = (0.0, math.inf)
    s = 0.0
    for a, b in itertools.pairwise(pts):
        d = sub(b, a)
        q = sub(p, a)
        if plan:
            d, q = (d[0], d[1], 0.0), (q[0], q[1], 0.0)
        n = norm(d)
        full = norm(sub(b, a))
        k = min(1.0, max(0.0, dot(q, d) / (n * n))) if n > EPS else 0.0
        r = norm(add(q, d, -k))
        if r < best[1] - 1e-9:
            best = (s + k * full, r)
        s += full
    return best
