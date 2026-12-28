"""Раскладка труб, лотков и коробов под плитой: рядом друг с другом, пересечение - обходом снизу.

Как в жизни: труба крепится к плите, соседние лежат рядом с зазором, на пересечении одна опускается
под другую (или сразу под весь ряд) и поднимается обратно. Результат - ломаные без пересечения тел и
глубина, на которую они опускают потолок.

Метод. У прямого участка одна степень свободы - смещение поперёк. Параллельные участки с общим
промежутком раздвигаются до суммы полуширин и зазора, не заходя в стены (`Walls`). Затем каждому
пересечению назначаются уровни: ниже идёт то тело, для которого обход один на несколько соседних.
Глубина считается вниз от опорной плоскости (низ плиты), мм.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from cad_mep.errors import MepError

from .trays import params

XY = tuple[float, float]
_P = params()["layout"]
CLIP = float(_P["clip"])  # скоба между плитой и трубой
GAP = float(_P["gap"])  # между трубами в ряду
DIP_GAP = float(_P["dip_gap"])  # между телами на пересечении
JOIN = 140.0  # обходы ближе этого делаются одним опуском
MAX_SHIFT = 450.0
LIMIT = float(_P["limit"])
STRAIGHT = math.radians(2.0)


@dataclass
class Body:
    """Труба, лоток или короб: `xy` - план оси, `w` - поперёк, `h` - по высоте."""

    id: str
    xy: list[XY]
    w: float
    h: float
    base: float | None = None  # глубина оси; None - прижато к плите
    zones: list[tuple[XY, XY, float]] = field(default_factory=list)  # участок с другой глубиной
    rank: int = 1  # больше - охотнее обходит других
    fixed: bool = False
    pin: tuple[bool, bool] = (True, True)
    gap: float = GAP
    slim: tuple[float, float] | None = (
        None  # ширина и высота у концов: в щитовой лоток идёт без короба
    )
    ends: tuple[float, float] = (0.0, 0.0)  # сколько тонкого участка от начала и от конца
    home: list[XY] = field(default_factory=list)  # ось до раскладки: от неё считаются `ends`
    out: list[tuple[float, float, float]] = field(default_factory=list)  # x, y, глубина оси

    def size(self, p: XY) -> tuple[float, float]:
        """Ширина и высота тела в этом месте плана."""
        if self.slim is None:
            return self.w, self.h
        s = _along(self.home, p)
        total = sum(math.dist(a, b) for a, b in zip(self.home, self.home[1:], strict=False))
        return self.slim if s < self.ends[0] or s > total - self.ends[1] else (self.w, self.h)

    @property
    def top(self) -> float:
        return CLIP + self.h / 2 if self.base is None else self.base


class Walls:
    """Стены плана. Сдвиг участка не должен добавлять стен на его пути."""

    def __init__(self, wall: NDArray[np.bool_], step: float, x0: float, y0: float) -> None:
        self.wall, self.step, self.x0, self.y0 = wall, step, x0, y0

    def hits(self, a: XY, b: XY) -> int:
        n = max(2, int(math.dist(a, b) / self.step) + 1)
        t = np.linspace(0.0, 1.0, n)
        i = ((a[0] + (b[0] - a[0]) * t - self.x0) // self.step).astype(int)
        j = ((a[1] + (b[1] - a[1]) * t - self.y0) // self.step).astype(int)
        ny, nx = self.wall.shape
        ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
        return int(self.wall[j[ok], i[ok]].sum()) + int((~ok).sum())

    def room(self, a: XY, b: XY, n: XY, r: float) -> tuple[float, float]:
        """На сколько участок можно сдвинуть против нормали `n` и по ней."""
        now = self.hits(a, b)
        out = []
        for sign in (-1.0, 1.0):
            q = 0.0
            while q < MAX_SHIFT:
                e = sign * (q + self.step + r)
                if (
                    self.hits(
                        (a[0] + n[0] * e, a[1] + n[1] * e), (b[0] + n[0] * e, b[1] + n[1] * e)
                    )
                    > now + 1
                ):
                    break
                q += self.step
            out.append(sign * q)
        return out[0], out[1]


@dataclass
class _Seg:
    body: int
    i: int
    k: int  # направление
    u: XY
    n: XY
    c: float
    a: float
    b: float
    r: float
    lo: float
    hi: float
    mass: float
    fwd: bool


def _clean(p: Body) -> None:
    """Без повторов, точек на прямой и ходов «туда и обратно» по одной линии."""
    out = [p.xy[0]]
    for q in p.xy[1:]:
        while len(out) > 1:
            a = math.atan2(out[-1][1] - out[-2][1], out[-1][0] - out[-2][0])
            b = math.atan2(q[1] - out[-1][1], q[0] - out[-1][0])
            turn = abs(math.remainder(b - a, 2 * math.pi))
            if math.dist(q, out[-1]) < 0.5 or not (turn < 1e-4 or math.pi - turn < 1e-3):
                break
            out.pop()
        if math.dist(q, out[-1]) >= 0.5:
            out.append(q)
    p.xy = out


def _segments(bodies: Sequence[Body], walls: Walls | None) -> list[_Seg]:
    out: list[_Seg] = []
    dirs: list[float] = []
    for m, p in enumerate(bodies):
        last = len(p.xy) - 2
        for i, (a, b) in enumerate(zip(p.xy, p.xy[1:], strict=False)):
            q = math.dist(a, b)
            if q < 1:
                continue
            ang = math.atan2(b[1] - a[1], b[0] - a[0]) % math.pi
            k = next(
                (n for n, d in enumerate(dirs) if abs(math.remainder(ang - d, math.pi)) < STRAIGHT),
                -1,
            )
            if k < 0:
                k = len(dirs)
                dirs.append(ang)
            u = (math.cos(dirs[k]), math.sin(dirs[k]))
            n = (-u[1], u[0])
            pa, pb = a[0] * u[0] + a[1] * u[1], b[0] * u[0] + b[1] * u[1]
            c = ((a[0] + b[0]) * n[0] + (a[1] + b[1]) * n[1]) / 2
            lo, hi = (
                (0.0, 0.0)
                if p.fixed
                else ((-MAX_SHIFT, MAX_SHIFT) if walls is None else walls.room(a, b, n, p.w / 2))
            )
            pinned = (i == 0 and p.pin[0]) or (i == last and p.pin[1])
            mass = 1e6 if p.fixed else (3.0 if pinned else 1.0)
            out.append(
                _Seg(
                    m,
                    i,
                    k,
                    u,
                    n,
                    c,
                    min(pa, pb),
                    max(pa, pb),
                    p.w / 2,
                    c + lo,
                    c + hi,
                    mass,
                    pb > pa,
                )
            )
    return out


def _turn(p: Body, s: _Seg, end: int) -> int:
    """Куда тело уходит с участка на его начале (-1) или конце (+1): +1 - по нормали."""
    k = s.i + 1 if (end > 0) == s.fwd else s.i
    m = k + 1 if k == s.i + 1 else k - 1
    if not 0 <= m < len(p.xy):
        return 0
    d = (p.xy[m][0] - p.xy[k][0]) * s.n[0] + (p.xy[m][1] - p.xy[k][1]) * s.n[1]
    return (d > 1) - (d < -1)


def _order(s: _Seg, t: _Seg, bodies: Sequence[Body]) -> int:
    """Кто из двух наложенных участков лежит дальше по нормали: +1 - `t`."""
    score = 0.0
    for end in (-1, 1):
        es, et = (s.b, t.b) if end > 0 else (s.a, t.a)
        ts, tt = _turn(bodies[s.body], s, end), _turn(bodies[t.body], t, end)
        if abs(es - et) < 60:
            score += (tt - ts) * 0.5
        elif es * end < et * end:
            score -= ts
        else:
            score += tt
    return 1 if score > 0 else (-1 if score < 0 else 0)


def _together(a: Body, b: Body) -> bool:
    """Тела на одной высоте: рядом им тесно. На разной - друг над другом не мешают."""
    return bool(a.zones or b.zones) or abs(a.top - b.top) < (a.h + b.h) / 2 + DIP_GAP


def _halves(s: _Seg, t: _Seg, a: Body, b: Body) -> float:
    """Сумма полуширин двух параллельных участков там, где они идут рядом."""
    if a.slim is None and b.slim is None:
        return s.r + t.r
    lo, hi = max(s.a, t.a), min(s.b, t.b)
    best = 0.0
    for k in (0.05, 0.5, 0.95):
        q = lo + (hi - lo) * k
        w = [
            p.size((g.u[0] * q + g.n[0] * g.c, g.u[1] * q + g.n[1] * g.c))[0]
            for p, g in ((a, s), (b, t))
        ]
        best = max(best, (w[0] + w[1]) / 2)
    return best


def _spread(segs: list[_Seg], bodies: Sequence[Body], rounds: int = 240) -> None:
    by: dict[int, list[_Seg]] = defaultdict(list)
    for s in segs:
        by[s.k].append(s)
    for g in by.values():
        order = sorted(range(len(g)), key=lambda k: g[k].c)
        rmax = max(s.r for s in g)
        pairs: list[tuple[int, int, float, float]] = []
        for x, i in enumerate(order):
            for j in order[x + 1 :]:
                if g[j].c - g[i].c > 2 * MAX_SHIFT + 2 * rmax:
                    break
                if g[i].body == g[j].body or min(g[i].b, g[j].b) - max(g[i].a, g[j].a) < 2:
                    continue
                a, b = bodies[g[i].body], bodies[g[j].body]
                if not _together(a, b):
                    continue
                need = _halves(g[i], g[j], a, b) + max(a.gap, b.gap)
                side = 1
                if g[j].c - g[i].c < need * 0.5:
                    side = _order(g[i], g[j], bodies) or (1 if g[i].body <= g[j].body else -1)
                pairs.append((i, j, need, side))
        if not pairs:
            continue
        c = np.array([s.c for s in g])
        lo, hi = np.array([s.lo for s in g]), np.array([s.hi for s in g])
        m = 1 / np.array([s.mass for s in g])
        pi, pj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        need_, sg = np.array([p[2] for p in pairs]), np.array([float(p[3]) for p in pairs])
        share = m[pi] / (m[pi] + m[pj])
        for _ in range(rounds):
            miss = need_ - sg * (c[pj] - c[pi])
            bad = miss > 0.2
            if not bad.any():
                break
            mv = np.where(bad, miss, 0.0) * sg
            delta, hits = np.zeros(len(g)), np.zeros(len(g))
            np.add.at(delta, pi, -mv * share)
            np.add.at(delta, pj, mv * (1 - share))
            np.add.at(hits, pi, bad)
            np.add.at(hits, pj, bad)
            c = np.clip(c + 1.3 * delta / np.maximum(hits, 1), lo, hi)
        for k, s in enumerate(g):
            s.c = float(c[k])


def _rebuild(bodies: Sequence[Body], segs: Sequence[_Seg]) -> None:
    """Вершины по сдвинутым участкам; у закреплённых концов - короткий отвод вбок."""
    by: dict[int, list[_Seg]] = defaultdict(list)
    for s in segs:
        by[s.body].append(s)

    def on(s: _Seg, p: XY) -> XY:
        t = p[0] * s.u[0] + p[1] * s.u[1]
        return s.u[0] * t + s.n[0] * s.c, s.u[1] * t + s.n[1] * s.c

    for m, p in enumerate(bodies):
        g = by.get(m)
        if p.fixed or not g:
            continue
        old = p.xy
        out: list[XY] = [on(g[0], old[g[0].i])]
        for s, t in itertools.pairwise(g):
            det = s.n[0] * t.n[1] - s.n[1] * t.n[0]
            corner = old[t.i]
            if abs(det) > 0.1:
                out.append(
                    ((s.c * t.n[1] - t.c * s.n[1]) / det, (s.n[0] * t.c - t.n[0] * s.c) / det)
                )
            else:
                out += [on(s, corner), on(t, corner)]
        out.append(on(g[-1], old[g[-1].i + 1]))
        if p.pin[0]:
            out.insert(0, old[0])
        if p.pin[1]:
            out.append(old[-1])
        res = [out[0]]
        for q in out[1:]:
            if math.dist(q, res[-1]) > 0.5:
                res.append(q)
        if len(res) > 1:
            p.xy = [(round(x, 1), round(y, 1)) for x, y in res]
            _clean(p)


@dataclass
class Cross:
    """Место, где тела встречаются в плане: по длине каждого - от и до."""

    i: int
    j: int
    si: tuple[float, float]
    sj: tuple[float, float]
    need: float = 0.0  # разность высот осей, при которой тела расходятся


def _crossings(bodies: Sequence[Body]) -> list[Cross]:
    rows, start = [], []
    for m, p in enumerate(bodies):
        s = 0.0
        for a, b in zip(p.xy, p.xy[1:], strict=False):
            q = math.dist(a, b)
            if q > 0.5:
                rows.append((m, a[0], a[1], (b[0] - a[0]) / q, (b[1] - a[1]) / q, q, p.w / 2))
                start.append(s)
            s += q
    if not rows:
        return []
    r = np.array(rows)
    st = np.array(start)
    total = np.array(
        [sum(math.dist(a, b) for a, b in zip(p.xy, p.xy[1:], strict=False)) for p in bodies]
    )
    out: list[Cross] = []
    x1 = np.minimum(r[:, 1], r[:, 1] + r[:, 3] * r[:, 5]) - r[:, 6]
    x2 = np.maximum(r[:, 1], r[:, 1] + r[:, 3] * r[:, 5]) + r[:, 6]
    y1 = np.minimum(r[:, 2], r[:, 2] + r[:, 4] * r[:, 5]) - r[:, 6]
    y2 = np.maximum(r[:, 2], r[:, 2] + r[:, 4] * r[:, 5]) + r[:, 6]
    for k in range(len(r)):
        near = (
            np.nonzero(
                (x1[k + 1 :] < x2[k])
                & (x2[k + 1 :] > x1[k])
                & (y1[k + 1 :] < y2[k])
                & (y2[k + 1 :] > y1[k])
                & (r[k + 1 :, 0] != r[k, 0])
            )[0]
            + k
            + 1
        )
        for q in near:
            hit = _meet(r[k], r[q])
            if hit is None:
                continue
            i, j = int(r[k, 0]), int(r[q, 0])
            one, two = bodies[i], bodies[j]
            mid = (hit[0] + hit[1]) / 2
            at = (float(r[k, 1] + r[k, 3] * mid), float(r[k, 2] + r[k, 4] * mid))
            (wa, ha), (wb, hb) = one.size(at), two.size(at)
            if wa + wb < one.w + two.w:
                pr, qr = r[k].copy(), r[q].copy()
                pr[6], qr[6] = wa / 2, wb / 2
                hit = _meet(pr, qr)
                if hit is None:
                    continue
            si = (st[k] + hit[0], st[k] + hit[1])
            sj = (st[q] + hit[2], st[q] + hit[3])
            # касание концом (ответвление из коробки, общий прибор) - не пересечение
            tip = 2 + r[k, 6] + r[q, 6]
            end_i = min(max(si[1], 0.0), max(total[i] - si[0], 0.0))
            end_j = min(max(sj[1], 0.0), max(total[j] - sj[0], 0.0))
            if min(end_i, end_j) < tip + (r[q, 6] if end_i < end_j else r[k, 6]):
                continue
            out.append(Cross(i, j, si, sj, (ha + hb) / 2 + DIP_GAP))
    return out


def _meet(
    p: NDArray[np.float64], q: NDArray[np.float64]
) -> tuple[float, float, float, float] | None:
    """Участки двух отрезков, где их полосы накладываются (от-до по каждому)."""
    det = p[3] * q[4] - p[4] * q[3]
    dx, dy = q[1] - p[1], q[2] - p[2]
    if abs(det) > 0.09:
        s = (dx * q[4] - dy * q[3]) / det
        t = (dx * p[4] - dy * p[3]) / det
        a, b = q[6] / abs(det), p[6] / abs(det)
        if not (-a < s < p[5] + a and -b < t < q[5] + b):
            return None
        return s - a, s + a, t - b, t + b
    # почти параллельные: участок, где поперёк между осями меньше суммы полуширин
    side, w = p[3] * dy - p[4] * dx, p[6] + q[6] - 0.5
    t0, t1 = 0.0, float(q[5])
    if abs(det) < 1e-9:
        if abs(side) >= w:
            return None
    else:
        e0, e1 = sorted(((-w - side) / det, (w - side) / det))
        t0, t1 = max(t0, e0), min(t1, e1)
        if t1 <= t0:
            return None
    along, c = dx * p[3] + dy * p[4], p[3] * q[3] + p[4] * q[4]
    s0, s1 = sorted((along + t0 * c, along + t1 * c))
    lo, hi = max(0.0, s0), min(float(p[5]), s1)
    if hi - lo < 1:
        return None
    a, b = sorted(((lo - along) / c, (hi - along) / c))
    return lo, hi, a, b


class Profile:
    """Глубина оси вдоль тела: база и обходы (от, до, глубина), подходы к обходу - под 45°."""

    def __init__(self, p: Body) -> None:
        self.p = p
        self.total = sum(math.dist(a, b) for a, b in zip(p.xy, p.xy[1:], strict=False))
        if self.total < 1:
            raise MepError("body_zero", f"{p.id}: трасса нулевой длины")
        self.dips: list[tuple[float, float, float]] = []
        self.up: list[tuple[float, float, float]] = []  # места, где тело поднято выше базы
        for a, b, z in p.zones:
            s = sorted((_along(p.xy, a), _along(p.xy, b)))
            (self.dips if z >= p.top else self.up).append((s[0], s[1], z))

    def at(self, s: float) -> float:
        z = self.p.top
        for a, b, d in self.up:
            z = min(z, d + max(a - s, s - b, 0.0))
        for a, b, d in self.dips:
            z = max(z, d - max(a - s, s - b, 0.0))
        return z

    def knots(self) -> list[float]:
        top, out = self.p.top, {0.0, self.total}
        every = sorted([*self.dips, *self.up])
        for a, b, d in every:
            r = abs(d - top)
            out |= {a, b, a - r, b + r}
        for (_, b, d), (a, _, e) in itertools.pairwise(every):
            out.add((d - e + b + a) / 2)
            out.add((e - d + b + a) / 2)
        return sorted(s for s in out if 0.0 <= s <= self.total)

    def _range(self, a: float, b: float) -> list[float]:
        a, b = max(0.0, a), min(self.total, b)
        return [self.at(a), self.at(b), *(self.at(s) for s in self.knots() if a < s < b)]

    def low(self, a: float, b: float) -> float:
        """Самая глубокая точка оси на участке."""
        return max(self._range(a, b))

    def high(self, a: float, b: float) -> float:
        return min(self._range(a, b))

    def dip(self, a: float, b: float, z: float) -> None:
        if any(q[0] <= a and q[1] >= b and q[2] >= z for q in self.dips):
            return
        # перекрывающиеся обходы одной глубины - один обход: иначе их число растёт с каждым проходом
        same = True
        while same:
            same = False
            for q in self.dips:
                if q[2] == z and q[0] <= b and q[1] >= a and (q[0] < a or q[1] > b):
                    a, b, same = min(a, q[0]), max(b, q[1]), True
        self.dips = [q for q in self.dips if not (q[0] >= a and q[1] <= b and q[2] <= z)]
        for x, y, d in list(self.dips):
            # соседний обход ближе, чем стоит подниматься, - между ними труба остаётся внизу
            if 0 < a - y < JOIN:
                self.dips.append((y, a, min(d, z)))
            elif 0 < x - b < JOIN:
                self.dips.append((b, x, min(d, z)))
        self.dips = sorted({*self.dips, (a, b, z)})


def _along(xy: Sequence[XY], p: XY) -> float:
    best, s0 = (math.inf, 0.0), 0.0
    for a, b in itertools.pairwise(xy):
        q = math.dist(a, b)
        t = (
            0.0
            if q == 0
            else min(
                1.0,
                max(0.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / q**2),
            )
        )
        d = math.hypot(a[0] + (b[0] - a[0]) * t - p[0], a[1] + (b[1] - a[1]) * t - p[1])
        if d < best[0] - 1e-6:
            best = (d, s0 + t * q)
        s0 += q
    return best[1]


def _levels(
    bodies: Sequence[Body], cr: Sequence[Cross], limit: float, rounds: int = 16
) -> list[Profile]:
    prof = [Profile(p) for p in bodies]
    near: dict[int, list[float]] = defaultdict(list)
    for c in cr:
        near[c.i].append(sum(c.si) / 2)
        near[c.j].append(sum(c.sj) / 2)

    def bundle(n: int, s: tuple[float, float]) -> int:
        m = (s[0] + s[1]) / 2
        return sum(1 for q in near[n] if abs(q - m) < JOIN)

    rank = sorted(
        range(len(cr)),
        key=lambda k: (-max(bundle(cr[k].i, cr[k].si), bundle(cr[k].j, cr[k].sj)), k),
    )
    lower: dict[int, bool] = {}  # решённое место: ниже идёт первое тело
    for _ in range(rounds):
        moved = False
        for k in rank:
            c = cr[k]
            a, b = bodies[c.i], bodies[c.j]
            need = c.need
            pa, pb = prof[c.i], prof[c.j]
            if (
                pa.high(*c.si) >= pb.low(*c.sj) + need - 0.5
                or pb.high(*c.sj) >= pa.low(*c.si) + need - 0.5
            ):
                continue
            if k not in lower:
                da, db = pa.high(*c.si), pb.high(*c.sj)
                if a.fixed != b.fixed:
                    lower[k] = b.fixed
                elif abs(da - db) > 1:
                    lower[k] = da > db
                else:
                    lower[k] = (a.rank, bundle(c.i, c.si), -a.w) >= (
                        b.rank,
                        bundle(c.j, c.sj),
                        -b.w,
                    )
            low, hi, s, o = (c.i, c.j, c.si, c.sj) if lower[k] else (c.j, c.i, c.sj, c.si)
            z = prof[hi].low(*o) + need
            if bodies[low].fixed or z + bodies[low].h / 2 > limit:
                continue
            pad = bodies[low].h / 2 * 0.42 + DIP_GAP
            prof[low].dip(s[0] - pad, s[1] + pad, z)
            moved = True
        if not moved:
            break
    return prof


def _emit(p: Body, prof: Profile) -> None:
    """Вершины с глубиной по длине тела."""
    verts = [0.0]
    for a, b in zip(p.xy, p.xy[1:], strict=False):
        verts.append(verts[-1] + math.dist(a, b))
    cuts = sorted({round(v, 2) for v in verts} | {round(k, 2) for k in prof.knots()})
    out: list[tuple[float, float, float]] = []
    i = 0
    for s in cuts:
        while i < len(verts) - 2 and s > verts[i + 1] + 1e-6:
            i += 1
        q = verts[i + 1] - verts[i]
        t = min(1.0, max(0.0, (s - verts[i]) / q)) if q > 0 else 0.0
        a, b = p.xy[i], p.xy[i + 1]
        v = (
            round(a[0] + (b[0] - a[0]) * t, 1),
            round(a[1] + (b[1] - a[1]) * t, 1),
            round(prof.at(s), 1),
        )
        if out and math.dist(v, out[-1]) <= 0.5:
            continue
        if len(out) > 1:
            u, w = np.subtract(out[-1], out[-2]), np.subtract(v, out[-1])
            if np.dot(u, w) > (1 - 1e-7) * np.linalg.norm(u) * np.linalg.norm(w):
                out.pop()
        out.append(v)
    p.out = out


def _samples(p: Body, step: float) -> NDArray[np.float64]:
    """Точки сечений тела: x, y, глубина, половина высоты в этой точке."""
    rows: list[tuple[float, float, float, float]] = []
    circle = p.w == p.h and p.slim is None
    for a, b in zip(p.out, p.out[1:], strict=False):
        q = math.dist(a[:2], b[:2])
        if q < 1:
            continue
        n = (-(b[1] - a[1]) / q, (b[0] - a[0]) / q)
        k = max(1, math.ceil(q / step))
        for t in range(k + 1):
            x, y, z = (a[i] + (b[i] - a[i]) * t / k for i in range(3))
            w, h = p.size((x, y))
            m = max(1, math.ceil(w / 2 / step))
            for e in range(-m, m + 1):
                u = 0.97 * w / 2 * e / m
                half = math.sqrt(max(0.0, (w / 2) ** 2 - u * u)) if circle else h / 2
                rows.append((x + n[0] * u, y + n[1] * u, z, half))
    return np.array(rows).reshape(-1, 4)


def _inside(pts: NDArray[np.float64], p: Body) -> tuple[float, tuple[int, int, int]] | None:
    """Насколько точки другого тела входят в это тело по высоте; место самой глубокой."""
    best: tuple[float, tuple[int, int, int]] | None = None
    circle = p.w == p.h and p.slim is None
    for a, b in zip(p.out, p.out[1:], strict=False):
        q = math.dist(a[:2], b[:2])
        if q < 1:
            continue
        u = ((b[0] - a[0]) / q, (b[1] - a[1]) / q)
        dx, dy = pts[:, 0] - a[0], pts[:, 1] - a[1]
        t, lat = dx * u[0] + dy * u[1], np.abs(-dx * u[1] + dy * u[0])
        w, h = p.size(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        ok = (t > 0) & (t < q) & (lat < w / 2)
        if not ok.any():
            continue
        g = pts[ok]
        half = np.sqrt(np.maximum(0.0, (w / 2) ** 2 - lat[ok] ** 2)) if circle else h / 2
        deep = g[:, 3] + half - np.abs(g[:, 2] - (a[2] + (b[2] - a[2]) * t[ok] / q))
        k = int(np.argmax(deep))
        if deep[k] > 0 and (best is None or deep[k] > best[0]):
            best = (float(deep[k]), (round(g[k, 0]), round(g[k, 1]), round(g[k, 2])))
    return best


def clashes(
    bodies: Sequence[Body], tol: float = 1.5, step: float = 25.0
) -> list[tuple[str, str, float, tuple[int, int, int]]]:
    """Пары тел, которые входят друг в друга в готовой раскладке: насколько по высоте и где.

    Проверяются сами сечения: точки поперёк каждого тела через `step` мм против тела соседа. У
    общего прибора, щита или коробки линии сходятся - это не столкновение.
    """
    pts = [_samples(p, step) for p in bodies]
    box = np.array(
        [
            [*q[:, :2].min(0), *q[:, :2].max(0)] if len(q) else [1e12, 1e12, -1e12, -1e12]
            for q in pts
        ]
    ).reshape(-1, 4)
    out = []
    for i, p in enumerate(bodies):
        near = np.nonzero(
            (box[i + 1 :, 0] < box[i, 2])
            & (box[i + 1 :, 2] > box[i, 0])
            & (box[i + 1 :, 1] < box[i, 3])
            & (box[i + 1 :, 3] > box[i, 1])
        )[0]
        for j in near + i + 1:
            b = bodies[j]
            tips = np.array([q[:2] for q in (p.out[0], p.out[-1], b.out[0], b.out[-1])])
            reach = 90.0 + (p.w + b.w) / 2
            found = None
            for src, dst in ((pts[i], b), (pts[j], p)):
                bb = box[j] if dst is b else box[i]
                g = src[
                    (src[:, 0] > bb[0])
                    & (src[:, 0] < bb[2])
                    & (src[:, 1] > bb[1])
                    & (src[:, 1] < bb[3])
                ]
                if len(g):
                    far = (
                        np.min(
                            np.hypot(
                                g[:, None, 0] - tips[None, :, 0], g[:, None, 1] - tips[None, :, 1]
                            ),
                            axis=1,
                        )
                        > reach
                    )
                    g = g[far]
                hit = _inside(g, dst) if len(g) else None
                if hit and hit[0] > tol and (found is None or hit[0] > found[0]):
                    found = hit
            if found:
                out.append((p.id, b.id, round(found[0], 1), found[1]))
    return out


def arrange(
    bodies: list[Body], walls: Walls | None = None, *, passes: int = 2, limit: float = LIMIT
) -> dict[str, float]:
    """Разложить тела под одной плитой; ломаные - в `out`. Возвращает числа для отчёта.

    `limit` - глубже этого обход не опускается: лучше назвать место тесным, чем уронить потолок.
    """
    for p in bodies:
        _clean(p)
        p.home = p.home or list(p.xy)
    for _ in range(passes):
        segs = _segments(bodies, walls)
        _spread(segs, bodies)
        _rebuild(bodies, segs)
    cr = _crossings(bodies)
    prof = _levels(bodies, cr, limit)
    for p, q in zip(bodies, prof, strict=True):
        _emit(p, q)
    low = max((z + p.h / 2 for p in bodies for _, _, z in p.out), default=0.0)
    return {
        "bodies": len(bodies),
        "crossings": len(cr),
        "dips": sum(len(q.dips) for q in prof),
        "depth_mm": round(low, 1),
    }
