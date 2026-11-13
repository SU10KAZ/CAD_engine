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
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cad_mep import fixvec
from cad_mep.fixvec import Group
from cad_mep.frame import Frame
from cad_mep.result import NodeMark, Pt, Pt3
from cad_mep.rooms import Apartment, Shaft

if TYPE_CHECKING:
    from cad_mep.systems import Planner

HOB = "hob"
ROOM_TYPES = ("kitchen", "laundry", "mop", "bath")  # порядок проверки названия
# классы с fix_dims_*; hob (варочная панель) — только узел, в воду и К1 не подключается
VECTOR_CLASSES = ("bath", "shower_tray", "wc", "basin", "kitchen_sink", "washer", "hob")
REGEX_KEY = {t: f"fix_re_{t}" for t in ROOM_TYPES}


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
    hobs: dict[int, list[Fixture]] = field(default_factory=dict)  # только узел
    unmatched: dict[int, list[Group]] = field(
        default_factory=dict
    )  # помещение -> группы без класса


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


def hobs_of(pl: Planner, apt: int) -> list[Fixture]:
    """Варочные панели квартиры, найденные по векторам плана (узла сетки у них нет)."""
    return _state(pl).hobs.get(apt, [])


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
        and s.has_contour
        and ((s.place == "apartment" and s.apt == ap.idx) or s.comp in ap.comps)
    ]


# ---------- векторы плана
def _find(
    pl: Planner, src: StrokeSource, wet_of: dict[int, list[WetRoom]]
) -> dict[int, list[Group]]:
    """Группы серых путей УГО оборудования по мокрым помещениям; класс — допустимый для типа."""
    m = pl.m
    rects = fixvec.read_gray_rects(src.pdf, src.page_index, src.zone, src.frame, pl.p)
    rooms_of = kv(pl.p.texts("fix_rooms"))
    kinds_of: dict[int, set[str]] = {}
    for ws in wet_of.values():
        for w in ws:
            kinds_of.setdefault(w.comp, set()).add(w.kind)
    allowed_of = {
        cid: [c for c, ks in rooms_of.items() if c in VECTOR_CLASSES and kinds.intersection(ks)]
        for cid, kinds in kinds_of.items()
    }
    gr = m.gr
    mid_iy = np.floor((rects[:, 1] + rects[:, 3]) / 2 / gr.step).astype(np.int64)
    mid_ix = np.floor((rects[:, 0] + rects[:, 2]) / 2 / gr.step).astype(np.int64)
    inside = (mid_iy >= 0) & (mid_iy < gr.ny) & (mid_ix >= 0) & (mid_ix < gr.nx)
    comp_of = np.zeros(len(rects), dtype=np.int64)
    comp_of[inside] = m.lab[mid_iy[inside], mid_ix[inside]]
    return fixvec.find_groups(pl.p, rects, comp_of, allowed_of)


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
    shafts = k1_shafts(pl, ap) or [s for s in pl.m.shafts if "ВК" in s.systems and s.has_contour]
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
    groups: dict[int, list[Group]] = {}
    if st.source is not None and any(wet_of.values()):
        groups = _find(pl, st.source, wet_of)
    st.unmatched = {c: [g for g in gs if g.cls is None] for c, gs in groups.items()}
    rooms_of = kv(p.texts("fix_rooms"))
    defaults = kv(p.texts("fix_default_set"))
    water = kv(p.texts("fix_water"))
    for ap in sorted(m.apts.values(), key=lambda a: a.idx):
        wets = wet_of[ap.idx]
        if not wets:
            continue
        out: list[Fixture] = []
        hobs: list[Fixture] = []
        by_comp: dict[int, list[WetRoom]] = {}
        for w in wets:
            by_comp.setdefault(w.comp, []).append(w)
        for cid, ws in by_comp.items():
            kinds = {w.kind: w for w in ws}
            for g in groups.get(cid, []):
                if g.cls is None:
                    continue
                room = next(kinds[k] for k in rooms_of[g.cls] if k in kinds)
                if g.cls == HOB:
                    hobs.append(
                        Fixture(
                            ap.idx,
                            room.name,
                            room.room_id,
                            g.cls,
                            (g.cx, g.cy),
                            "vector",
                            cid,
                            None,
                        )
                    )
                else:
                    _add(pl, out, ap, g.cls, (g.cx, g.cy), room, "vector")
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
        st.hobs[ap.idx] = hobs
        pl.apt_info(ap)["fixtures"] = [
            # xy — положение прибора (локальные мм): по нему рисуется значок на M-SAN-*
            {
                "cls": f.cls,
                "room": f.room,
                "source": f.source,
                "xy": [round(f.xy[0], 1), round(f.xy[1], 1)],
            }
            for f in out
        ]
        for f in out:
            # один узел прибора: в точке сходятся вода (если подводится) и канализация
            systems = ("water", "sewer") if water.get(f.cls) else ("sewer",)
            pl.res.nodes.append(
                NodeMark(
                    "M-NODE", "fixture", f.xy, pl.zf, ap.idx, systems[0], f.room, f.cls, systems
                )
            )
        for f in hobs:
            pl.res.nodes.append(
                NodeMark("M-NODE", "fixture", f.xy, pl.zf, ap.idx, None, f.room, f.cls)
            )
