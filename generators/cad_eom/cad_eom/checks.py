"""Проверки результата: обслужены ли квартиры, стены, чужие квартиры, деревья, пересечения с
трассами механики (routes3d.json cad_mep), правдоподобие удельных количеств."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import pairwise

import shapely
from shapely.geometry import LineString

from cad_eom import geo
from cad_eom.model import Poly, Pt, Pt3, Result
from cad_eom.params import EomParams
from cad_eom.site import Site
from cad_mep.params import Params
from cad_mep.raster import dilate, erode, raster_polys

JsonObj = dict[str, object]
Seg = tuple[Pt3, Pt3]


def served(s: Site, res: Result, n_feed: int) -> JsonObj:
    apts = s.m.apts
    shmk = sum(1 for e in res.elems if e.subtype == "panel_shell")
    with_ss = {e.apt for e in res.elems if e.subtype == "sleeve_32"}
    with_feed = {q.apt for q in res.polys if q.layer == "E-EO-FEED"}
    unserved = sorted(
        a.number for a in apts.values() if a.number not in with_feed or a.number not in with_ss
    )
    built = {(a.section, a.k) for a in apts.values()}
    named = {(r.section, r.apt_index) for r in s.lab.rooms if r.apt_index is not None and r.section}
    lost = sorted(f"{q[0]}-{q[1]}" for q in named - built)  # марки на плане есть, квартиры нет
    return {
        "passed": shmk == len(apts) and not unserved and n_feed == len(apts) and not lost,
        "lost": lost,
        "apartments": len(apts),
        "panels_shell": shmk,
        "feeders": n_feed,
        "ss_entries": len(with_ss),
        "unserved": unserved,
    }


def _horizontal(q: Poly) -> list[tuple[Pt, Pt]]:
    return [((a[0], a[1]), (b[0], b[1])) for a, b in pairwise(q.pts) if abs(a[2] - b[2]) < 1.0]


def wall_crossings(s: Site, res: Result, shift: Pt) -> JsonObj:
    """Горизонтальные участки трасс не заходят вглубь стен, кроме проёмов дверей и выходов шахт."""
    m, mp = s.m, s.mp
    gr = m.gr
    ok = raster_polys(gr, [d.barrier(0.0, mp.num("door_zone_half_t_mm")) for d in s.doors])
    ok = dilate(ok, mp.count("check_zone_dilate_cells"))
    exit_mm = mp.num("check_shaft_exit_mm")
    # полоса стояков в помещении МОП — не шахта: выхода сквозь стену у неё нет
    ok |= raster_polys(
        gr,
        [
            sh.contour.buffer(exit_mm)
            for sh in m.shafts
            if sh.contour is not None and sh.id not in s.riser_rooms
        ],
    )
    core = m.walls
    for _ in range(mp.count("check_wall_touch_cells")):
        core = erode(core)
    sample = mp.num("check_sample_mm")
    per: dict[str, JsonObj] = {}
    for q in res.polys:
        bad = 0
        first: list[int] | None = None
        for a, b in _horizontal(q):
            n = max(2, int(geo.dist(a, b) // sample))
            for k in range(n + 1):
                x, y = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
                iy, ix = gr.ij(x, y)
                if gr.inside(iy, ix) and core[iy, ix] and not ok[iy, ix]:
                    bad += 1
                    first = first or [round(x + shift[0]), round(y + shift[1])]
        d = per.setdefault(q.layer, {"polylines": 0, "bad_samples": 0, "first_dxf_mm": None})
        d["polylines"] = int(str(d["polylines"])) + 1
        d["bad_samples"] = int(str(d["bad_samples"])) + bad
        if first and d["first_dxf_mm"] is None:
            d["first_dxf_mm"] = first
    total = sum(int(str(v["bad_samples"])) for v in per.values())
    return {"passed": total == 0, "bad_samples": total, "per_layer": dict(sorted(per.items()))}


def feeders_own(s: Site, res: Result, shift: Pt) -> JsonObj:
    """Питающая линия идёт по МОП и своей квартире: точки в чужих квартирах — нарушение."""
    number = {a.idx: a.number for a in s.m.apts.values()}
    bad: list[JsonObj] = []
    for q in res.polys:
        if q.layer != "E-EO-FEED":
            continue
        for a, b in _horizontal(q):
            n = max(2, int(geo.dist(a, b) // 50))
            for k in range(n + 1):
                pt = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
                apt = s.apt_of_comp.get(geo.comp_at(s.m, pt))
                if apt is not None and number.get(apt) != q.apt:
                    bad.append(
                        {
                            "apt": q.apt,
                            "in": number.get(apt),
                            "dxf_mm": [round(pt[0] + shift[0]), round(pt[1] + shift[1])],
                        }
                    )
                    break
    return {"passed": not bad, "violations": bad[:20], "count": len(bad)}


def trees(res: Result, tol: float = 120.0) -> JsonObj:
    """Каждое дерево (временное освещение квартиры, освещение МОП, лоток): без петель, концы — у
    приборов, корня или гильз."""
    out: dict[str, JsonObj] = {}
    ok = True
    by_tree: dict[str, list[Poly]] = defaultdict(list)
    for q in res.polys:
        if q.tree:
            by_tree[q.tree].append(q)
    for name in sorted(res.trees):
        _layer, root, terminals = res.trees[name]
        edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for q in by_tree.get(name, []):
            for a, b in pairwise(q.pts):
                ka, kb = (round(a[0]), round(a[1])), (round(b[0]), round(b[1]))
                if ka != kb:
                    edges.add((min(ka, kb), max(ka, kb)))
        nodes = {v for e in edges for v in e}
        parent = {v: v for v in nodes}

        def find(
            v: tuple[int, int], parent: dict[tuple[int, int], tuple[int, int]] = parent
        ) -> tuple[int, int]:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        for a, b in edges:
            parent[find(a)] = find(b)
        comps = len({find(v) for v in nodes})
        loops = len(edges) - len(nodes) + comps
        deg: Counter[tuple[int, int]] = Counter()
        for a, b in edges:
            deg[a] += 1
            deg[b] += 1
        ends = [*terminals, root]
        dangling = [
            list(v) for v, k in deg.items() if k == 1 and min(geo.dist(v, t) for t in ends) > tol
        ]
        passed = loops == 0 and comps <= 1 and not dangling
        ok &= passed
        out[name] = {"passed": passed, "loops": loops, "parts": comps, "dangling": dangling[:5]}
    return {"passed": ok, "trees": out}


# ---------- пересечения 3D
def seg_dist(p1: Pt3, q1: Pt3, p2: Pt3, q2: Pt3) -> tuple[float, Pt3, Pt3]:
    """Расстояние между отрезками в 3D и ближайшие точки обоих (Ericson, «Real-Time Collision»)."""
    d1 = (q1[0] - p1[0], q1[1] - p1[1], q1[2] - p1[2])
    d2 = (q2[0] - p2[0], q2[1] - p2[1], q2[2] - p2[2])
    r = (p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2])
    a = sum(x * x for x in d1)
    e = sum(x * x for x in d2)
    f = sum(x * y for x, y in zip(d2, r, strict=True))
    eps = 1e-9
    if a <= eps and e <= eps:
        s = t = 0.0
    elif a <= eps:
        s, t = 0.0, min(max(f / e, 0.0), 1.0)
    else:
        c = sum(x * y for x, y in zip(d1, r, strict=True))
        if e <= eps:
            t, s = 0.0, min(max(-c / a, 0.0), 1.0)
        else:
            b = sum(x * y for x, y in zip(d1, d2, strict=True))
            den = a * e - b * b
            s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    c1 = (p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s)
    c2 = (p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t)
    return math.dist(c1, c2), c1, c2


def _half(q: Poly) -> tuple[float, float]:
    """Полугабариты сечения: по горизонтали и по вертикали (лоток — прямоугольник)."""
    if q.shape == "rect":
        return (q.w_mm or 0) / 2, (q.h_mm or 0) / 2
    r = (q.dn_mm or 50) / 2
    return r, r


# трасса для проверки пересечений: слой, точки (мм DXF, z от пола), полугабариты (гориз., верт.)
Tube = tuple[str, Sequence[Pt3], float, float]


def _seg_half(a: Pt3, b: Pt3, rh: float, rv: float) -> tuple[float, float]:
    """У вертикального участка сечение лежит в плане: полугабарит — больший из двух."""
    if abs(a[0] - b[0]) < 1 and abs(a[1] - b[1]) < 1:
        r = max(rh, rv)
        return r, r
    return rh, rv


def clashes(ours: Sequence[Tube], theirs: Sequence[Tube], limit: int) -> JsonObj:
    """Пары полилиний (наша, чужая), чьи сечения пересекаются: по ближайшим точкам отрезков зазор
    по вертикали меньше суммы вертикальных полугабаритов и в плане — суммы горизонтальных.
    Места — сетка 0,5 м."""
    segs: list[tuple[int, Seg, float, float]] = []
    geoms: list[LineString] = []
    for j, (_l, pts, rh, rv) in enumerate(theirs):
        for a, b in pairwise(pts):
            geoms.append(LineString([(a[0], a[1]), (b[0] + 0.01, b[1] + 0.01)]))
            segs.append((j, (a, b), *_seg_half(a, b, rh, rv)))
    empty: JsonObj = {
        "checked": True,
        "passed": True,
        "pairs": 0,
        "places": 0,
        "by_layers": {},
        "samples": [],
    }
    if not segs:
        return empty
    tree = shapely.STRtree(geoms)
    rmax = max(max(rh, rv) for _l, _p, rh, rv in theirs)
    pairs: dict[tuple[int, int], tuple[float, Pt3]] = {}
    for i, (_l, pts, rh0, rv0) in enumerate(ours):
        for a, b in pairwise(pts):
            h1, v1 = _seg_half(a, b, rh0, rv0)
            box = LineString([(a[0], a[1]), (b[0] + 0.01, b[1] + 0.01)]).buffer(h1 + rmax)
            for k in tree.query(box):
                j, (c, d), h2, v2 = segs[int(k)]
                dd, at, other = seg_dist(a, b, c, d)
                dz = abs(other[2] - at[2])
                dh = math.hypot(other[0] - at[0], other[1] - at[1])
                if dz < v1 + v2 and dh < h1 + h2:
                    over = min(v1 + v2 - dz, h1 + h2 - dh)
                    if (i, j) not in pairs or over > pairs[(i, j)][0]:
                        pairs[(i, j)] = (over, at)
    if not pairs:
        return empty
    by: Counter[str] = Counter()
    places: set[tuple[int, int, int]] = set()
    samples: list[JsonObj] = []
    for (i, j), (over, at) in sorted(pairs.items(), key=lambda kv: (-kv[1][0], kv[0])):
        by[f"{ours[i][0]} × {theirs[j][0]}"] += 1
        places.add((round(at[0] / 500), round(at[1] / 500), round(at[2] / 500)))
        if len(samples) < limit:
            samples.append(
                {
                    "ours": ours[i][0],
                    "mep": theirs[j][0],
                    "dxf_mm": [round(at[0]), round(at[1]), round(at[2])],
                    "overlap_mm": round(over),
                }
            )
    return {
        "checked": True,
        "passed": False,
        "pairs": len(pairs),
        "places": len(places),
        "by_layers": dict(sorted(by.items())),
        "samples": samples,
    }


def ours_dxf(res: Result, shift: Pt, layers: set[str] | None = None) -> list[Tube]:
    return [
        (q.layer, [(x + shift[0], y + shift[1], z) for x, y, z in q.pts], *_half(q))
        for q in res.polys
        if layers is None or q.layer in layers
    ]


def mep_polys(raw: object, mp: Params, p: EomParams) -> list[Tube]:
    if not isinstance(raw, dict):
        return []
    env = mp.num_map("layer_envelope_mm")
    vent = set(p.texts("mep_vent_layers"))
    duct = mp.num("vent_duct_h_mm")
    default = p.num("mep_default_envelope_mm")
    out: list[Tube] = []
    polys = raw.get("polylines")
    for row in polys if isinstance(polys, list) else []:
        if not isinstance(row, dict):
            continue
        layer, pts = str(row.get("layer")), row.get("pts")
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        size = env.get(layer, duct if layer in vent else default)
        out.append(
            (layer, [(float(a[0]), float(a[1]), float(a[2])) for a in pts], size / 2, size / 2)
        )
    return out


def plausibility(per: dict[str, dict[str, float]], p: EomParams) -> JsonObj:
    ref = p.num_map("reference_per_apt")
    lo, hi = p.nums("reference_ratio_band")
    n = len(per)
    rows: list[JsonObj] = []
    ok = True
    for key, rv in sorted(ref.items()):
        mean = sum(d.get(key, 0.0) for d in per.values()) / n if n else 0.0
        ratio = mean / rv if rv else 0.0
        passed = lo <= ratio <= hi
        ok &= passed
        rows.append(
            {
                "key": key,
                "per_apt": round(mean, 2),
                "reference": rv,
                "ratio": round(ratio, 2),
                "passed": passed,
            }
        )
    return {"passed": ok and n > 0, "apartments": n, "band": [lo, hi], "rows": rows}
