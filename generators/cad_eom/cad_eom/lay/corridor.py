"""Лоток в коридоре жилого этажа: общий путь линий, отводы труб, места кабелей.

Признак нужды в лотке - `need`: ряд труб в самом нагруженном сечении занимает больше доли ширины
прохода (остальное - светильникам, оросителям, воздуховодам). Лоток идёт по пути, где вместе идут
хотя бы `MIN_LINES` линии; дальше линии расходятся трубами.

Сеть - дерево кратчайших путей от места выхода линий из щитовой по клеткам свободной полосы
коридора: полоса на своём расстоянии от стены дешевле, поворот стоит как `TURN` мм пути.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .path import Vec, at, clean, length, nearest

XY = tuple[float, float]
CELL = 50.0
TURN = 500.0
MIN_LINES = 3
MIN_CHAIN = 900.0
MIN_RUN = 1200.0
ROW_GAP = 12.0
REUSE = 0.1
SHARE = 0.5


@dataclass(frozen=True)
class Run:
    """Участок линии внутри коридора: от входа `a` до выхода `b`."""

    id: str
    a: XY
    b: XY
    long: float  # длина, которую линия проходит в коридоре сейчас


@dataclass
class Chain:
    """Ветвь лотка: ломаная в плане и линии на ней (от, до по длине)."""

    xy: list[XY]
    parent: int = -1
    lines: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass
class Route:
    """Путь линии: отвод к входу, участки лотка (ветвь, от, до), отвод к выходу."""

    head: list[XY]
    legs: list[tuple[int, float, float]]
    tail: list[XY]


@dataclass
class Net:
    chains: list[Chain]
    routes: dict[str, Route]
    skipped: dict[str, str]


def row_width(ods: Sequence[float]) -> float:
    return sum(d + ROW_GAP for d in ods)


def need(
    sections: Sequence[tuple[Sequence[float], float]], share: float = SHARE
) -> tuple[bool, float, float]:
    """(нужен ли лоток, ряд труб, ширина прохода) по сечениям коридора: наружные Ø и ширина, мм."""
    worst = max(sections, key=lambda q: row_width(q[0]) / q[1], default=((), 1.0))
    w = row_width(worst[0])
    return w > share * worst[1], round(w), round(worst[1])


def clearance(mask: NDArray[np.bool_], reach: int) -> NDArray[np.float64]:
    """Расстояние клетки до края свободной зоны в клетках, не больше `reach`."""
    ny, nx = mask.shape
    row = np.full((ny, nx), float(reach))
    run = np.zeros(ny)
    for order in (range(nx), range(nx - 1, -1, -1)):
        run[:] = 0
        for x in order:
            run = np.where(mask[:, x], run + 1, 0)
            row[:, x] = np.minimum(row[:, x], run)
    best = row**2
    for dy in range(1, reach + 1):
        up = np.zeros_like(best)
        dn = np.zeros_like(best)
        up[dy:] = row[:-dy] ** 2 + dy * dy
        dn[:-dy] = row[dy:] ** 2 + dy * dy
        up[:dy] = np.arange(1, dy + 1)[:, None] ** 2 if dy <= ny else 0
        dn[-dy:] = np.arange(dy, 0, -1)[:, None] ** 2 if dy <= ny else 0
        best = np.minimum(best, np.minimum(up, dn))
    return np.where(mask, np.sqrt(best), 0.0)


class Grid:
    """Клетки коридора шагом `CELL`: маска плана мельче, клетка свободна, если свободна вся."""

    def __init__(self, mask: NDArray[np.bool_], step: float, x0: float, y0: float) -> None:
        k = max(1, round(CELL / step))
        ny, nx = mask.shape[0] // k, mask.shape[1] // k
        m = mask[: ny * k, : nx * k].reshape(ny, k, nx, k).all(axis=(1, 3))
        self.mask, self.g, self.x0, self.y0 = m, k * step, x0, y0
        self.d = clearance(m, 16) * self.g

    def cell(self, p: XY) -> tuple[int, int]:
        return int((p[1] - self.y0) // self.g), int((p[0] - self.x0) // self.g)

    def xy(self, c: tuple[int, int]) -> XY:
        return self.x0 + (c[1] + 0.5) * self.g, self.y0 + (c[0] + 0.5) * self.g

    def snap(self, p: XY, ok: NDArray[np.bool_], reach: float = 900.0) -> tuple[int, int] | None:
        """Ближайшая разрешённая клетка."""
        j, i = self.cell(p)
        r = int(reach // self.g)
        if j + r < 0 or i + r < 0:
            return None
        j0, i0 = max(0, j - r), max(0, i - r)
        part = ok[j0 : j + r + 1, i0 : i + r + 1]
        js, is_ = np.nonzero(part)
        if not len(js):
            return None
        d = (js + j0 - j) ** 2 + (is_ + i0 - i) ** 2
        k = int(np.argmin(d))
        return int(js[k]) + j0, int(is_[k]) + i0


_DIR = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _join(
    grid: Grid,
    ok: NDArray[np.bool_],
    cost: NDArray[np.float64],
    start: tuple[int, int],
    tree: dict[tuple[int, int], float],
    longest: float,
) -> list[tuple[int, int]] | None:
    """Самый дешёвый путь от клетки до проложенного дерева: Дейкстра по (клетка, направление).

    Цена места стыка - остаток пути по дереву с долей `REUSE`: линия входит в общий лоток сразу, а
    не идёт рядом с ним своей полосой. `longest` - больше этого путь до корня (в клетках) не нужен:
    линия не должна обходить этаж кругом ради общего лотка.
    """
    ny, nx = ok.shape
    turn = TURN / grid.g
    free, price = ok.ravel(), cost.ravel()
    goal = {c[0] * nx + c[1]: REUSE * d for c, d in tree.items()}
    dist: dict[int, float] = {}
    prev: dict[int, int] = {}
    q: list[tuple[float, int]] = []
    r = start[0] * nx + start[1]
    for k in range(4):
        dist[r * 4 + k] = 0.0
        prev[r * 4 + k] = -1
        q.append((0.0, r * 4 + k))
    steps = {r * 4 + k: 0 for k in range(4)}
    rest = {c[0] * nx + c[1]: d for c, d in tree.items()}
    step = [dy * nx + dx for dy, dx in _DIR]
    best, end = math.inf, -1
    while q:
        d, s = heapq.heappop(q)
        if d >= best:
            break
        if d > dist[s]:
            continue
        c, k = divmod(s, 4)
        if c in goal and d + goal[c] < best and steps[s] + rest[c] <= longest:
            best, end = d + goal[c], s
        x = c % nx
        for t in range(4):
            if t == (k + 2) % 4:
                continue
            n = c + step[t]
            if not 0 <= n < ny * nx or not free[n] or abs(n % nx - x) > 1:
                continue
            e = d + price[n] + (0.0 if t == k else turn)
            u = n * 4 + t
            if e < dist.get(u, math.inf) - 1e-9:
                dist[u] = e
                prev[u] = s
                steps[u] = steps[s] + 1
                heapq.heappush(q, (e, u))
    if end < 0:
        return None
    walk: list[int] = []
    while end != -1:
        if not walk or walk[-1] != end // 4:
            walk.append(end // 4)
        end = prev[end]
    return [(v // nx, v % nx) for v in reversed(walk)]


def _reach(ok: NDArray[np.bool_], root: tuple[int, int]) -> dict[tuple[int, int], int]:
    """Кратчайшее число клеток от корня: волной по свободной полосе."""
    ny, nx = ok.shape
    seen = {root: 0}
    front = [root]
    while front:
        nxt = []
        for c in front:
            for dy, dx in _DIR:
                n = (c[0] + dy, c[1] + dx)
                if 0 <= n[0] < ny and 0 <= n[1] < nx and ok[n] and n not in seen:
                    seen[n] = seen[c] + 1
                    nxt.append(n)
        front = nxt
    return seen


def _tree(
    grid: Grid,
    ok: NDArray[np.bool_],
    cost: NDArray[np.float64],
    root: tuple[int, int],
    goals: set[tuple[int, int]],
) -> dict[tuple[int, int], tuple[int, int]]:
    """Дерево лотка: клетка -> предыдущая к корню. Сначала самая дальняя цель, прочие - к нему."""
    far = sorted(goals - {root}, key=lambda c: (-abs(c[0] - root[0]) - abs(c[1] - root[1]), c))
    near = _reach(ok, root)
    tree = {root: 0.0}
    up: dict[tuple[int, int], tuple[int, int]] = {}
    for g in far:
        if g in tree:
            continue
        walk = _join(grid, ok, cost, g, tree, 1.25 * near.get(g, math.inf) + 1500 / grid.g)
        if walk is None:
            continue
        d = tree[walk[-1]]
        for a, b in zip(walk[::-1], walk[-2::-1], strict=False):
            d += 1.0
            if b not in tree:
                tree[b] = d
                up[b] = a
    return up


def _corners(cells: Sequence[tuple[int, int]], grid: Grid) -> list[XY]:
    pts = [grid.xy(c) for c in cells]
    flat = clean([(x, y, 0.0) for x, y in pts])
    return [(p[0], p[1]) for p in flat]


def build(
    grid: Grid,
    runs: Sequence[Run],
    width: float,
    *,
    lane: float,
    avoid: Sequence[tuple[Sequence[XY], float]] = (),
    side: float = 40.0,
    min_lines: int = MIN_LINES,
) -> Net:
    """Сеть лотка шириной `width` по линиям `runs`.

    `avoid` - уже проложенные лотки (ось, полуширина запретной полосы): вдоль них дорого, поперёк
    можно. `lane` - любимое расстояние оси от стены.
    """
    net = Net([], {}, {})
    if len(runs) < min_lines:
        net.skipped = {r.id: "мало линий" for r in runs}
        return net
    ok = grid.d >= width / 2 + side
    dev = np.clip(np.abs(grid.d - lane) / lane, 0.0, 1.0)
    cost = 1.0 + 0.6 * dev
    for axis, half in avoid:
        for a, b in itertools.pairwise(axis):
            lo = grid.cell((min(a[0], b[0]) - half, min(a[1], b[1]) - half))
            hi = grid.cell((max(a[0], b[0]) + half, max(a[1], b[1]) + half))
            cost[max(0, lo[0]) : hi[0] + 1, max(0, lo[1]) : hi[1] + 1] += 5.0
    ends = {r.id: (grid.snap(r.a, ok), grid.snap(r.b, ok)) for r in runs}
    lost = [k for k, v in ends.items() if v[0] is None or v[1] is None]
    for k in lost:
        net.skipped[k] = "нет свободной полосы у входа или выхода"
    live = [r for r in runs if r.id not in net.skipped]
    if len(live) < min_lines:
        return net
    starts: dict[tuple[int, int], int] = defaultdict(int)
    for r in live:
        first = ends[r.id][0]
        if first is not None:
            starts[first] += 1
    root = max(starts, key=lambda c: (starts[c], c))
    goals = {c for r in live for c in ends[r.id] if c is not None}
    up = _tree(grid, ok, cost, root, goals)

    def climb(c: tuple[int, int]) -> list[tuple[int, int]]:
        out = [c]
        while out[-1] in up and out[-1] != root:
            out.append(up[out[-1]])
        return out

    use: dict[tuple[tuple[int, int], tuple[int, int]], set[str]] = defaultdict(set)
    trace: dict[str, list[tuple[int, int]]] = {}
    for r in live:
        ca, cb = ends[r.id]
        if ca is None or cb is None:
            continue
        if (ca not in up and ca != root) or (cb not in up and cb != root):
            net.skipped[r.id] = "нет прохода по коридору"
            continue
        pa, pb = climb(ca), climb(cb)
        sa = {c: k for k, c in enumerate(pa)}
        meet = next((n for n, c in enumerate(pb) if c in sa), None)
        if meet is None:
            net.skipped[r.id] = "нет прохода по коридору"
            continue
        cells = pa[: sa[pb[meet]] + 1] + pb[:meet][::-1]
        if (len(cells) - 1) * grid.g > 1.35 * r.long + 1500:
            net.skipped[r.id] = "путь по лотку длиннее своего"
            continue
        trace[r.id] = cells
        for u, v in itertools.pairwise(cells):
            use[(u, v) if u < v else (v, u)].add(r.id)

    edges = {e for e, ids in use.items() if len(ids) >= min_lines}
    adj: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    _prune(adj, grid.g)
    if not adj:
        net.skipped.update(dict.fromkeys(trace, "линии нигде не идут вместе"))
        return net
    _chains(net, adj, grid, root)
    _attach(net, trace, grid)
    return net


def _prune(adj: dict[tuple[int, int], set[tuple[int, int]]], g: float) -> None:
    """Убрать короткие отростки: ветвь лотка короче `MIN_CHAIN` не ставится."""
    changed = True
    while changed:
        changed = False
        for leaf in [c for c, n in adj.items() if len(n) == 1]:
            if leaf not in adj:
                continue
            walk = [leaf]
            cur, before = leaf, None
            while True:
                nxt = [c for c in adj[cur] if c != before]
                if len(nxt) != 1 or (cur != leaf and len(adj[cur]) != 2):
                    break
                before, cur = cur, nxt[0]
                walk.append(cur)
            if len(adj[walk[-1]]) > 2 and (len(walk) - 1) * g < MIN_CHAIN:
                for a, b in itertools.pairwise(walk):
                    adj[a].discard(b)
                    adj[b].discard(a)
                for c in walk[:-1]:
                    adj.pop(c, None)
                changed = True
    for c in [c for c, n in adj.items() if not n]:
        adj.pop(c)


def _chains(
    net: Net, adj: dict[tuple[int, int], set[tuple[int, int]]], grid: Grid, root: tuple[int, int]
) -> None:
    """Дерево -> ветви: самая длинная от корня - главная, остальные начинаются на ней."""
    left = {c: set(n) for c, n in adj.items()}
    owner: dict[tuple[int, int], int] = {}

    def farthest(start: tuple[int, int]) -> list[tuple[int, int]]:
        par: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        dist = {start: 0}
        st = [start]
        while st:
            c = st.pop()
            for n in left[c]:
                if n not in par:
                    par[n] = c
                    dist[n] = dist[c] + 1
                    st.append(n)
        end: tuple[int, int] | None = max(dist, key=lambda c: (dist[c], c))
        out = []
        while end is not None:
            out.append(end)
            end = par[end]
        return out[::-1]

    todo = sorted(left, key=lambda c: abs(c[0] - root[0]) + abs(c[1] - root[1]))
    for seed in todo:
        if seed in owner:
            continue
        # отдельный кусок: главная ветвь - между самыми дальними концами
        first = farthest(farthest(seed)[-1])
        if abs(first[-1][0] - root[0]) + abs(first[-1][1] - root[1]) < abs(
            first[0][0] - root[0]
        ) + abs(first[0][1] - root[1]):
            first.reverse()
        queue: list[tuple[list[tuple[int, int]], int]] = [(first, -1)]
        while queue:
            walk, parent = queue.pop(0)
            if len(walk) < 2:
                continue
            me = len(net.chains)
            net.chains.append(Chain(_corners(walk, grid), parent))
            for a, b in itertools.pairwise(walk):
                left[a].discard(b)
                left[b].discard(a)
            for c in walk:
                owner.setdefault(c, me)
            for c in walk:
                while left[c]:
                    branch = farthest(c)
                    if len(branch) < 2:
                        break
                    queue.append((branch, me))
                    for a, b in itertools.pairwise(branch):
                        left[a].discard(b)
                        left[b].discard(a)


def _attach(net: Net, trace: dict[str, list[tuple[int, int]]], grid: Grid) -> None:
    """Каждой линии - отводы и участки ветвей."""
    lines: list[list[Vec]] = [[(x, y, 0.0) for x, y in c.xy] for c in net.chains]

    def where(p: XY) -> dict[int, float]:
        out = {}
        for k, pts in enumerate(lines):
            s, r = nearest(pts, (p[0], p[1], 0.0))
            if r < grid.g * 0.6:
                out[k] = s
        return out

    for key, cells in trace.items():
        pts = [grid.xy(c) for c in cells]
        on = [where(p) for p in pts]
        idx = [k for k, w in enumerate(on) if w]
        if not idx:
            net.skipped[key] = "не доходит до лотка"
            continue
        i0, i1 = idx[0], idx[-1]
        legs: list[tuple[int, float, float]] = []
        k = i0
        while k < i1:
            best, far = -1, k
            for c in on[k]:
                n = k
                while n + 1 <= i1 and c in on[n + 1]:
                    n += 1
                if n > far:
                    best, far = c, n
            if best < 0:
                break
            legs.append((best, on[k][best], on[far][best]))
            k = far
        run = sum(abs(b - a) for _, a, b in legs)
        if k < i1 or run < MIN_RUN:
            net.skipped[key] = "в лотке меньше 1,2 м"
            continue
        net.routes[key] = Route(
            [(p[0], p[1]) for p in clean([(x, y, 0.0) for x, y in pts[: i0 + 1]])],
            legs,
            [(p[0], p[1]) for p in clean([(x, y, 0.0) for x, y in pts[i1:]])],
        )
        for c, a, b in legs:
            lo, hi = min(a, b), max(a, b)
            old = net.chains[c].lines.get(key)
            net.chains[c].lines[key] = (min(lo, old[0]), max(hi, old[1])) if old else (lo, hi)


def order(net: Net, chain: int) -> list[str]:
    """Порядок линий слева направо по ходу ветви, чтобы отводы не пересекали соседей.

    Уходит вправо раньше - правее. Приходит справа позже - правее: ранняя линия уже лежит левее.
    """
    pts: list[Vec] = [(x, y, 0.0) for x, y in net.chains[chain].xy]
    total = length(pts)
    key: dict[str, float] = {}
    for k in net.chains[chain].lines:
        r = net.routes[k]
        score = 0.0
        for branch, leg, s in (
            (r.head[::-1], r.legs[0], r.legs[0][1]),
            (r.tail, r.legs[-1], r.legs[-1][2]),
        ):
            if len(branch) < 2 or leg[0] != chain:
                continue
            here, i = _point(pts, s)
            a, b = pts[i], pts[i + 1]
            far = branch[min(len(branch) - 1, 1)]
            turn = (b[0] - a[0]) * (far[1] - here[1]) - (b[1] - a[1]) * (far[0] - here[0])
            n = math.hypot(b[0] - a[0], b[1] - a[1]) * math.hypot(
                far[0] - here[0], far[1] - here[1]
            )
            if n > 0 and abs(turn / n) > 0.3:
                lo, hi = net.chains[chain].lines[k]
                near = s if abs(s - lo) < abs(s - hi) else total - s
                score -= math.copysign(1.0 + near / max(total, 1.0), turn)
        key[k] = score
    return sorted(key, key=lambda k: (key[k], k))


def _point(pts: Sequence[Vec], s: float) -> tuple[Vec, int]:
    p, i = at(pts, s)
    return p, min(i, len(pts) - 2)


def spot(net: Net, p: XY, reach: float) -> tuple[int, float] | None:
    """Ближайшее место на лотке: (ветвь, длина от начала); дальше `reach` - нет."""
    best: tuple[float, int, float] | None = None
    for k, c in enumerate(net.chains):
        s, r = nearest([(x, y, 0.0) for x, y in c.xy], (p[0], p[1], 0.0))
        if r <= reach and (best is None or r < best[0]):
            best = (r, k, s)
    return None if best is None else (best[1], best[2])


def way(
    net: Net, a: tuple[int, float], b: tuple[int, float]
) -> list[tuple[int, float, float]] | None:
    """Участки ветвей от места `a` до места `b` по дереву лотка."""

    def climb(k: int, s: float) -> list[tuple[int, float, float]]:
        """Участки от места к началу дерева: (ветвь, откуда, куда)."""
        out = []
        while k >= 0:
            out.append((k, s, 0.0))
            par = net.chains[k].parent
            if par < 0:
                break
            x, y = net.chains[k].xy[0]
            s = nearest([(u, v, 0.0) for u, v in net.chains[par].xy], (x, y, 0.0))[0]
            k = par
        return out

    ua, ub = climb(*a), climb(*b)
    where = {k: n for n, (k, _, _) in enumerate(ub)}
    for n, (k, s, _) in enumerate(ua):
        if k in where:
            m = where[k]
            legs = [*ua[:n], (k, s, ub[m][1]), *[(c, t, f) for c, f, t in reversed(ub[:m])]]
            return [q for q in legs if abs(q[1] - q[2]) > 1.0]
    return None


def add_route(
    net: Net, key: str, head: list[XY], tail: list[XY], a: tuple[int, float], b: tuple[int, float]
) -> bool:
    """Добавить линию в готовый лоток (без изменения его трассы)."""
    legs = way(net, a, b)
    if not legs or sum(abs(q[2] - q[1]) for q in legs) < MIN_CHAIN:
        return False
    net.routes[key] = Route(head, legs, tail)
    for c, s0, s1 in legs:
        lo, hi = min(s0, s1), max(s0, s1)
        old = net.chains[c].lines.get(key)
        net.chains[c].lines[key] = (min(lo, old[0]), max(hi, old[1])) if old else (lo, hi)
    return True
