"""А4: мокрые помещения квартир и сантехнические приборы (по векторам АР, иначе по типу помещения).

Приборы ищутся по штрихам PDF внутри помещения (связные группы, габарит -> класс по параметрам);
там, где в мокром помещении не найден ни один прибор, ставится набор по типу помещения с замечанием.
Результат — список `Fixture` по квартирам: им пользуются aptwater (вода В1/Т3) и aptsewer (К1).
"""

from __future__ import annotations

import math
import re
import weakref
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from shapely import STRtree
from shapely.geometry import LineString, MultiPoint, Polygon

from cad_mep import pdfsrc
from cad_mep.frame import Frame
from cad_mep.raster import dist_to_background
from cad_mep.result import NodeMark, Pt, Pt3
from cad_mep.rooms import Apartment, Shaft

if TYPE_CHECKING:
    from cad_mep.systems import Planner

ROOM_TYPES = ("kitchen", "laundry", "mop", "bath")  # порядок проверки названия
VECTOR_CLASSES = ("bath", "shower_tray", "wc", "basin", "kitchen_sink", "washer")  # есть fix_dims_*
REGEX_KEY = {t: f"fix_re_{t}" for t in ROOM_TYPES}
SegArr = NDArray[np.float64]


@dataclass(frozen=True)
class StrokeSource:
    """Откуда читать векторы плана: PDF, страница, рамка плана на листе (пт) и привязка к DXF."""

    pdf: Path
    page_index: int
    zone: tuple[float, float, float, float]
    frame: Frame


@dataclass(frozen=True)
class Fixture:
    apt: int
    room: str  # название помещения из экспликации
    room_id: str
    cls: str  # wc | basin | bath | shower_tray | kitchen_sink | washer | mop_sink
    xy: Pt  # положение прибора, мм (локальные координаты)
    source: str  # vector | room_type
    comp: int
    node: int | None  # проходимый узел сетки в его помещении (None — подвести нельзя)


@dataclass
class _State:
    source: StrokeSource | None = None
    fixtures: dict[int, list[Fixture]] = field(default_factory=dict)


@dataclass(frozen=True)
class WetRoom:
    comp: int
    room_id: str
    name: str
    kind: str  # bath | kitchen | laundry | mop


_STATE: weakref.WeakKeyDictionary[Planner, _State] = weakref.WeakKeyDictionary()


def _state(pl: Planner) -> _State:
    st = _STATE.get(pl)
    if st is None:
        st = _STATE[pl] = _State()
    return st


def attach(pl: Planner, source: StrokeSource) -> None:
    """Подключить источник векторов плана; без него приборы ставятся только по типу помещения."""
    _state(pl).source = source


def of(pl: Planner, apt: int) -> list[Fixture]:
    return _state(pl).fixtures.get(apt, [])


def kv(entries: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Список «ключ=знач1,знач2» из параметров -> словарь."""
    out: dict[str, tuple[str, ...]] = {}
    for e in entries:
        key, _, vals = e.partition("=")
        out[key.strip()] = tuple(v.strip() for v in vals.split(",") if v.strip())
    return out


def wet_rooms(pl: Planner, ap: Apartment) -> list[WetRoom]:
    """Мокрые помещения квартиры по названию из экспликации: одна запись на (помещение, тип)."""
    rx = {t: re.compile(pl.p.text(REGEX_KEY[t]), re.IGNORECASE) for t in ROOM_TYPES}
    out: list[WetRoom] = []
    for cid in ap.comps:
        seen: set[str] = set()
        for rl in pl.m.comps[cid].room_labels:
            row = pl.expl.get(rl.room_id)
            if row is None:
                continue
            kind = next((t for t in ROOM_TYPES if rx[t].search(row.name)), None)
            if kind is not None and kind not in seen:
                seen.add(kind)
                out.append(WetRoom(cid, rl.room_id, row.name, kind))
    return out


def k1_shafts(pl: Planner, ap: Apartment) -> list[Shaft]:
    """Шахты ВК, смежные с квартирой (place = apartment) или лежащие внутри неё."""
    return [
        s
        for s in pl.m.shafts
        if "ВК" in s.systems
        and s.contour_status == "found"
        and ((s.place == "apartment" and s.apt == ap.idx) or s.comp in ap.comps)
    ]


# ---------- векторы плана
def _segments(pl: Planner, src: StrokeSource, comps: set[int]) -> tuple[SegArr, NDArray[np.int64]]:
    """Тёмные штрихи в локальных мм: только в нужных помещениях, без стен и дверей."""
    p, m = pl.p, pl.m
    st = pdfsrc.read_strokes(src.pdf, src.page_index, src.zone, p.num("fix_stroke_dark_max"))
    keep = st.dark
    raw = st.seg[keep]
    fr = src.frame
    seg = np.empty_like(raw)
    seg[:, 0] = (raw[:, 0] - fr.ox) * fr.scale - fr.x0
    seg[:, 2] = (raw[:, 2] - fr.ox) * fr.scale - fr.x0
    seg[:, 1] = (fr.oy - raw[:, 1]) * fr.scale - fr.y0
    seg[:, 3] = (fr.oy - raw[:, 3]) * fr.scale - fr.y0
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    ok = (length > 0) & (length <= p.num("fix_max_seg_mm"))
    gr = m.gr
    mid_iy = np.floor((seg[:, 1] + seg[:, 3]) / 2 / gr.step).astype(np.int64)
    mid_ix = np.floor((seg[:, 0] + seg[:, 2]) / 2 / gr.step).astype(np.int64)
    inside = (mid_iy >= 0) & (mid_iy < gr.ny) & (mid_ix >= 0) & (mid_ix < gr.nx)
    ok &= inside
    comp = np.zeros(len(seg), dtype=np.int64)
    idx = np.nonzero(ok)[0]
    comp[idx] = m.lab[mid_iy[idx], mid_ix[idx]]
    ok &= np.isin(comp, list(comps))
    seg, comp = seg[ok], comp[ok]
    # штрихи на стенах и у стен (оба конца ближе fix_wall_exclude_mm) — контур стены
    excl = p.num("fix_wall_exclude_mm")
    rmax = math.ceil(excl / gr.step) + 1
    dist = dist_to_background(~m.walls, rmax) * gr.step
    near = np.ones(len(seg), dtype=np.bool_)
    for ix_col, iy_col in ((0, 1), (2, 3)):
        iy = np.clip(np.floor(seg[:, iy_col] / gr.step).astype(np.int64), 0, gr.ny - 1)
        ix = np.clip(np.floor(seg[:, ix_col] / gr.step).astype(np.int64), 0, gr.nx - 1)
        near &= dist[iy, ix] < excl
    seg, comp = seg[~near], comp[~near]
    # дверь: штрих целиком в круге створки вокруг петли и с концом на дуге (дуга, полотно)
    tol = p.num("fix_door_tol_mm")
    bad = np.zeros(len(seg), dtype=np.bool_)
    for d in pl.doors:
        r1 = np.hypot(seg[:, 0] - d.a[0], seg[:, 1] - d.a[1])
        r2 = np.hypot(seg[:, 2] - d.a[0], seg[:, 3] - d.a[1])
        w = d.width
        bad |= (np.maximum(r1, r2) <= w + tol) & (np.maximum(r1, r2) >= w - tol)
    return seg[~bad], comp[~bad]


def _groups(seg: SegArr, gap: float) -> list[list[int]]:
    """Связные группы отрезков: расстояние между отрезками не больше gap."""
    geoms = np.array([LineString([(s[0], s[1]), (s[2], s[3])]) for s in seg], dtype=object)
    parent = list(range(len(seg)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree = STRtree(geoms)
    pairs = tree.query(geoms, predicate="dwithin", distance=gap)
    for i, j in zip(pairs[0].tolist(), pairs[1].tolist(), strict=True):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    out: dict[int, list[int]] = {}
    for i in range(len(seg)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def _classify(
    pl: Planner, long_mm: float, short_mm: float, allowed: list[str]
) -> tuple[str, float] | None:
    """Класс с наименьшим нормированным отклонением габарита от середины диапазона (<= 1)."""
    best: tuple[str, float] | None = None
    for cls in allowed:
        lo_l, hi_l, lo_s, hi_s = pl.p.nums(f"fix_dims_{cls}")
        if not (lo_l <= long_mm <= hi_l and lo_s <= short_mm <= hi_s):
            continue
        score = max(
            abs(long_mm - (lo_l + hi_l) / 2) / ((hi_l - lo_l) / 2 or 1.0),
            abs(short_mm - (lo_s + hi_s) / 2) / ((hi_s - lo_s) / 2 or 1.0),
        )
        if best is None or score < best[1]:
            best = (cls, score)
    return best


def _vector_fixtures(
    pl: Planner, seg: SegArr, comp: NDArray[np.int64], cid: int, wets: list[WetRoom]
) -> list[tuple[str, Pt, WetRoom]]:
    """Приборы одного помещения: группы штрихов -> класс; (класс, центр, помещение)."""
    p = pl.p
    rooms_of = kv(p.texts("fix_rooms"))
    kinds = {w.kind: w for w in wets}
    allowed = [
        c for c, ks in rooms_of.items() if c in VECTOR_CLASSES and any(k in kinds for k in ks)
    ]
    mine = seg[comp == cid]
    if len(mine) == 0 or not allowed:
        return []
    found: list[tuple[str, Pt, WetRoom]] = []
    for grp in _groups(mine, p.num("fix_cluster_gap_mm")):
        if len(grp) < p.count("fix_min_segments"):
            continue
        pts = [(float(mine[i][a]), float(mine[i][a + 1])) for i in grp for a in (0, 2)]
        rect = MultiPoint(pts).minimum_rotated_rectangle
        if not isinstance(rect, Polygon):
            continue
        xs = list(rect.exterior.coords)
        sides = sorted(
            (math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairwise(xs[:3])), reverse=True
        )
        hit = _classify(pl, sides[0], sides[1], allowed)
        if hit is None:
            continue
        room = next(kinds[k] for k in rooms_of[hit[0]] if k in kinds)
        found.append((hit[0], (float(rect.centroid.x), float(rect.centroid.y)), room))
    return found


def simplify_collinear(pts: list[Pt3]) -> list[Pt3]:
    """Убрать вершины, лежащие на одной прямой в 3D (постоянный уклон на прямом участке)."""
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[k], pts[k + 1]
        u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        v = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
        cross = (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )
        dot = sum(s * t for s, t in zip(u, v, strict=True))
        if (
            math.sqrt(sum(x * x for x in cross)) > 1e-6 * (math.hypot(*u) * math.hypot(*v) or 1.0)
            or dot <= 0
        ):
            out.append(b)
    out.append(pts[-1])
    return out


# ---------- набор по типу помещения
def _anchor(pl: Planner, ap: Apartment, cid: int) -> Pt:
    """Куда тянуть приборы: стояк К1 квартиры, иначе ближайшая шахта ВК, иначе центр помещения."""
    c = pl.m.comps[cid].centroid
    shafts = k1_shafts(pl, ap) or [
        s for s in pl.m.shafts if "ВК" in s.systems and s.contour_status == "found"
    ]
    if not shafts:
        return c
    sh = min(shafts, key=lambda s: math.hypot(s.centroid[0] - c[0], s.centroid[1] - c[1]))
    return sh.centroid


def _default_positions(pl: Planner, cid: int, anchor: Pt, count: int) -> list[Pt]:
    """Узлы сетки вдоль стены помещения, ближайшей к anchor, с шагом fix_default_spacing_mm."""
    nodes = np.nonzero(pl.node_comp == cid)[0]
    if len(nodes) == 0:
        return []
    band = pl.p.num("fix_default_band_mm")
    spacing = pl.p.num("fix_default_spacing_mm")
    d = pl.node_d[nodes]
    wall = nodes[d <= d.min() + band]
    xy = pl.rg.xy

    def dist(n: int, q: Pt) -> float:
        return float(math.hypot(xy[n][0] - q[0], xy[n][1] - q[1]))

    first = min((int(n) for n in wall), key=lambda n: (dist(n, anchor), n))
    placed = [first]
    for _ in range(count - 1):
        last = placed[-1]
        free = [int(n) for n in wall if all(dist(int(n), pl.node_xy(q)) >= spacing for q in placed)]
        if not free:
            free = [
                int(n) for n in nodes if all(dist(int(n), pl.node_xy(q)) >= spacing for q in placed)
            ]
        if not free:
            break
        placed.append(min(free, key=lambda n: (dist(n, pl.node_xy(last)), n)))
    return [pl.node_xy(n) for n in placed]


def _add(
    pl: Planner, out: list[Fixture], ap: Apartment, cls: str, xy: Pt, room: WetRoom, source: str
) -> None:
    node = pl.rg.node(xy[0], xy[1], r_mm=pl.p.num("fix_node_radius_mm"), comp=room.comp)
    out.append(Fixture(ap.idx, room.name, room.room_id, cls, xy, source, room.comp, node))


def place(pl: Planner) -> None:
    """Приборы всех квартир: по векторам, иначе набор по типу помещения; узлы и сводка."""
    st = _state(pl)
    p, m = pl.p, pl.m
    wet_of = {ap.idx: wet_rooms(pl, ap) for ap in m.apts.values()}
    comps = {w.comp for ws in wet_of.values() for w in ws}
    seg: SegArr = np.zeros((0, 4))
    comp: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
    if st.source is not None and comps:
        seg, comp = _segments(pl, st.source, comps)
    defaults = kv(p.texts("fix_default_set"))
    water = kv(p.texts("fix_water"))
    for ap in sorted(m.apts.values(), key=lambda a: a.idx):
        wets = wet_of[ap.idx]
        if not wets:
            continue
        out: list[Fixture] = []

        by_comp: dict[int, list[WetRoom]] = {}
        for w in wets:
            by_comp.setdefault(w.comp, []).append(w)
        for cid, ws in by_comp.items():
            for cls, xy, room in _vector_fixtures(pl, seg, comp, cid, ws):
                _add(pl, out, ap, cls, xy, room, "vector")
        anchor_of = {w.comp: _anchor(pl, ap, w.comp) for w in wets}
        for w in wets:
            if any(f.room_id == w.room_id and f.comp == w.comp for f in out):
                continue
            classes = defaults.get(w.kind, ())
            spots = _default_positions(pl, w.comp, anchor_of[w.comp], len(classes))
            if len(spots) < len(classes):
                pl.issue(
                    "fixtures_no_place",
                    f"{ap.number}: {w.name} — не нашлось места для приборов по типу помещения",
                    ap,
                )
            for cls, xy in zip(classes, spots, strict=False):
                _add(pl, out, ap, cls, xy, w, "room_type")
            if spots:
                pl.issue(
                    "fixtures_by_room_type",
                    f"справка: {ap.number}: приборы в {w.name} по типу помещения, не по УГО АР",
                    ap,
                )
        st.fixtures[ap.idx] = out
        pl.apt_info(ap)["fixtures"] = [
            {"cls": f.cls, "room": f.room, "source": f.source} for f in out
        ]
        for f in out:
            if water.get(f.cls):
                pl.res.nodes.append(
                    NodeMark("M-NODE", "fixture", f.xy, pl.zf, ap.idx, "water", f.room, f.cls)
                )
            pl.res.nodes.append(
                NodeMark("M-NODE", "fixture", f.xy, pl.zf, ap.idx, "sewer", f.room, f.cls)
            )
