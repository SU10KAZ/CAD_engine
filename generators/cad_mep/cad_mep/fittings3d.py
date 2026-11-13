"""Фасонина по полилиниям routes3d.v2: отводы, тройники, крестовины, переходы и ревизии К1.

Чистые функции: вход — полилинии v2 (целые мм, Z от чистого пола), выход — элементы
`type = "fitting"`. Узлы ищутся внутри слоя (линии разных слоёв не соединяются) с допуском
TOL_MM в 3D. Узел — это точка, где сходятся концы и вершины полилиний, плюс конец полилинии,
лежащий на внутренней части другого отрезка слоя. Число лучей (направлений от узла, различающихся
более чем на ELBOW_MIN_DEG) определяет тип: 2 — отвод (поворот оси больше ELBOW_MIN_DEG) и/или
переход (разное сечение), 3 — тройник, 4 и больше — крестовина.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from cad_mep.routes3d_types import Element, IPt3, RoutePolyline

TOL_MM = 5  # допуск совпадения узлов и схлопывания дублей
ELBOW_MIN_DEG = 5.0  # поворот оси, с которого вершина — отвод
CLEANOUT_LAYER = "M-VK-K1"
_COS_SAME = math.cos(math.radians(ELBOW_MIN_DEG))  # лучи ближе этого угла — один луч
_SEG_CELL_MM = 500  # ячейка индекса отрезков в плане

Vec = tuple[float, float, float]


@dataclass
class _Cluster:
    pos: IPt3
    inc: list[tuple[int, int]]  # (полилиния, номер вершины)


def _sub(a: IPt3, b: IPt3) -> Vec:
    return (float(a[0] - b[0]), float(a[1] - b[1]), float(a[2] - b[2]))


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a: Vec) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a: Vec) -> Vec:
    n = _norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def _neg(a: Vec) -> Vec:
    return (-a[0], -a[1], -a[2])


def _axis(v: Vec) -> IPt3:
    """Единичный вектор ×1000, целые."""
    return (round(v[0] * 1000), round(v[1] * 1000), round(v[2] * 1000))


def _size_key(p: RoutePolyline) -> int:
    if p.shape == "rect":
        return (p.w_mm or 0) * (p.h_mm or 0)
    return p.dn_mm or 0


def _section(p: RoutePolyline) -> tuple[str, int, int] | None:
    """Сечение для сравнения; неизвестное (dn не задан) — None."""
    if p.shape == "rect":
        return ("rect", p.w_mm, p.h_mm) if p.w_mm is not None and p.h_mm is not None else None
    return ("round", p.dn_mm, 0) if p.dn_mm is not None else None


def _clusters(polys: list[RoutePolyline]) -> list[_Cluster]:
    """Вершины в пределах TOL_MM друг от друга — один узел."""
    cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    out: list[_Cluster] = []
    for k, p in enumerate(polys):
        for i, q in enumerate(p.pts):
            cx, cy, cz = q[0] // TOL_MM, q[1] // TOL_MM, q[2] // TOL_MM
            found: int | None = None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for cid in cells.get((cx + dx, cy + dy, cz + dz), ()):
                            if _norm(_sub(q, out[cid].pos)) <= TOL_MM:
                                found = cid
                                break
                        if found is not None:
                            break
                    if found is not None:
                        break
                if found is not None:
                    break
            if found is None:
                found = len(out)
                out.append(_Cluster(q, []))
                cells[(cx, cy, cz)].append(found)
            out[found].inc.append((k, i))
    return out


def _segment_index(polys: list[RoutePolyline]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Отрезки по ячейкам плана: (полилиния, номер начальной вершины)."""
    index: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for k, p in enumerate(polys):
        for i in range(len(p.pts) - 1):
            a, b = p.pts[i], p.pts[i + 1]
            lo_x, hi_x = min(a[0], b[0]) - TOL_MM, max(a[0], b[0]) + TOL_MM
            lo_y, hi_y = min(a[1], b[1]) - TOL_MM, max(a[1], b[1]) + TOL_MM
            x0, x1 = lo_x // _SEG_CELL_MM, hi_x // _SEG_CELL_MM
            y0, y1 = lo_y // _SEG_CELL_MM, hi_y // _SEG_CELL_MM
            for cx in range(x0, x1 + 1):
                for cy in range(y0, y1 + 1):
                    index[(cx, cy)].append((k, i))
    return index


def _through(
    pos: IPt3,
    polys: list[RoutePolyline],
    index: dict[tuple[int, int], list[tuple[int, int]]],
    skip: set[int],
) -> list[tuple[int, Vec]]:
    """Полилинии слоя, проходящие через pos внутри отрезка: (полилиния, вектор отрезка)."""
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, Vec]] = []
    for k, i in index.get((pos[0] // _SEG_CELL_MM, pos[1] // _SEG_CELL_MM), ()):
        if k in skip or (k, i) in seen:
            continue
        seen.add((k, i))
        a, b = polys[k].pts[i], polys[k].pts[i + 1]
        ab = _sub(b, a)
        length2 = _dot(ab, ab)
        if length2 <= 0:
            continue
        ap = _sub(pos, a)
        t = _dot(ap, ab) / length2
        if not 0.0 < t < 1.0:
            continue
        foot = (ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2])
        if _norm(foot) > TOL_MM or _norm(ap) <= TOL_MM or _norm(_sub(pos, b)) <= TOL_MM:
            continue
        out.append((k, _unit(ab)))
    return out


def _rays(
    c: _Cluster,
    polys: list[RoutePolyline],
    index: dict[tuple[int, int], list[tuple[int, int]]],
    through: bool,
) -> tuple[list[Vec], set[int]]:
    """Различные направления от узла и полилинии, участвующие в узле.

    through - искать полилинии слоя, проходящие через узел внутри отрезка (T-образное соединение
    с концом полилинии); для узла из одних внутренних вершин не нужно: это пересечение.
    """
    raw: list[Vec] = []
    members: set[int] = set()
    for k, i in c.inc:
        members.add(k)
        pts = polys[k].pts
        for j in (i - 1, i + 1):
            if 0 <= j < len(pts):
                d = _sub(pts[j], pts[i])
                if _norm(d) > TOL_MM:
                    raw.append(_unit(d))
    if through:
        for k, u in _through(c.pos, polys, index, set(members)):
            members.add(k)
            raw += [u, _neg(u)]
    rays: list[Vec] = []
    for u in raw:
        if all(_dot(u, r) < _COS_SAME for r in rays):
            rays.append(u)
    return rays, members


def _main_axis(rays: list[Vec]) -> Vec:
    """Ось магистрали узла: входящее направление пары самых «встречных» лучей."""
    best = (math.inf, 0)
    for i, a in enumerate(rays):
        for b in rays[i + 1 :]:
            d = _dot(a, b)
            if d < best[0]:
                best = (d, i)
    return _neg(rays[best[1]])


def _dims(polys: list[RoutePolyline]) -> tuple[int | None, int | None, int | None]:
    """dn_mm, w_mm, h_mm узла: больший размер среди участвующих полилиний (по формам)."""
    dns = [p.dn_mm for p in polys if p.shape == "round" and p.dn_mm is not None]
    rects = [p for p in polys if p.shape == "rect" and p.w_mm is not None and p.h_mm is not None]
    big = max(rects, key=_size_key) if rects else None
    return (
        max(dns) if dns else None,
        big.w_mm if big else None,
        big.h_mm if big else None,
    )


def _apt(polys: list[RoutePolyline]) -> str | None:
    apts = {p.apt for p in polys}
    return next(iter(apts)) if len(apts) == 1 else None


def _fitting(subtype: str, layer: str, pos: IPt3, axis: Vec, polys: list[RoutePolyline]) -> Element:
    dn, w, h = _dims(polys)
    return Element("fitting", subtype, layer, pos, _axis(axis), dn, w, h, apt=_apt(polys))


def _layer_fittings(layer: str, polys: list[RoutePolyline]) -> list[Element]:
    index = _segment_index(polys)
    out: list[Element] = []
    for c in _clusters(polys):
        ends = any(i in (0, len(polys[k].pts) - 1) for k, i in c.inc)
        rays, members = _rays(c, polys, index, ends)
        mp = [polys[k] for k in sorted(members)]
        n = len(rays)
        if n == 2:
            a, b = rays
            turn = 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, _dot(a, b)))))
            if turn > ELBOW_MIN_DEG:
                out.append(_fitting("elbow", layer, c.pos, _neg(a), mp))
            if len({s for p in mp if (s := _section(p)) is not None}) > 1:
                out.append(_fitting("reducer", layer, c.pos, _neg(a), mp))
        elif n == 3:
            out.append(_fitting("tee", layer, c.pos, _main_axis(rays), mp))
        elif n >= 4:
            out.append(_fitting("cross", layer, c.pos, _main_axis(rays), mp))
    return out


def _cleanouts(polys: list[RoutePolyline], z_mm: int) -> list[Element]:
    """Ревизия на стояке К1 на отметке z_mm от чистого пола (одна на стояк этажа)."""
    k1 = [p for p in polys if p.layer == CLEANOUT_LAYER]
    out: list[Element] = []
    for p in k1:
        if p.kind != "riser":
            continue
        zs = [q[2] for q in p.pts]
        if not min(zs) <= z_mm <= max(zs):
            continue
        x, y = p.pts[0][0], p.pts[0][1]
        dn = p.dn_mm
        if dn is None:  # Ø стояка не задан: наибольший Ø отвода, подключённого к стояку
            dns = [
                s.dn_mm
                for s in k1
                if s.kind != "riser"
                and s.dn_mm is not None
                and any(math.hypot(q[0] - x, q[1] - y) <= TOL_MM for q in (s.pts[0], s.pts[-1]))
            ]
            dn = max(dns) if dns else None
        out.append(Element("fitting", "cleanout", p.layer, (x, y, z_mm), (0, 0, 1000), dn))
    return out


def dedupe(items: list[Element]) -> list[Element]:
    """Схлопывает элементы одного типа и слоя ближе TOL_MM; остаётся первый по порядку."""
    kept: list[Element] = []
    cells: dict[tuple[str, str, int, int, int], list[Element]] = defaultdict(list)
    for e in sorted(items, key=lambda e: (e.layer, e.subtype, e.pos, e.axis)):
        cx, cy, cz = e.pos[0] // TOL_MM, e.pos[1] // TOL_MM, e.pos[2] // TOL_MM
        dup = any(
            _norm(_sub(e.pos, o.pos)) <= TOL_MM
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            for o in cells.get((e.layer, e.subtype, cx + dx, cy + dy, cz + dz), ())
        )
        if not dup:
            kept.append(e)
            cells[(e.layer, e.subtype, cx, cy, cz)].append(e)
    return kept


def build_fittings(polylines: list[RoutePolyline], cleanout_z_mm: int) -> list[Element]:
    """Фасонина по всем слоям: отводы, тройники, крестовины, переходы, ревизии К1."""
    by_layer: dict[str, list[RoutePolyline]] = defaultdict(list)
    for p in polylines:
        by_layer[p.layer].append(p)
    out: list[Element] = []
    for layer in sorted(by_layer):
        out += _layer_fittings(layer, by_layer[layer])
    out += _cleanouts(polylines, cleanout_z_mm)
    return dedupe(out)
