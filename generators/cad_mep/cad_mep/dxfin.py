"""DXF вида из движка: контуры стен (для привязки и подложки) и дверные блоки."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ezdxf.document import Drawing
from ezdxf.entities import Hatch, PolylinePath
from ezdxf.entities.dxfentity import DXFEntity
from ezdxf.entities.insert import Insert
from ezdxf.entities.line import Line
from ezdxf.entities.lwpolyline import LWPolyline
from ezdxf.filemanagement import readfile
from ezdxf.lldxf.const import DXFError
from ezdxf.math import Matrix44
from numpy.typing import NDArray
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from cad_mep.errors import MepError
from cad_mep.frame import MIN_TIE_POINTS
from cad_mep.params import Params

Arr2 = NDArray[np.float64]

SHAFT_APPID = "AR_PLAN_PASS"  # приложение XDATA контуров шахт движка
SHAFT_LABEL_PREFIX = "label="


@dataclass
class Door:
    """Дверь: отрезок проёма от петли (a) до кончика закрытого полотна (b)."""

    id: str
    a: tuple[float, float]
    b: tuple[float, float]
    note: str = ""

    @property
    def mid(self) -> tuple[float, float]:
        return ((self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2)

    @property
    def width(self) -> float:
        return float(np.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1]))

    def normal(self) -> tuple[float, float]:
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        n = float(np.hypot(dx, dy)) or 1.0
        return (-dy / n, dx / n)

    def barrier(self, pad: float = 0.0, half_t: float = 90.0) -> Polygon:
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        n = float(np.hypot(dx, dy)) or 1.0
        ux, uy = dx / n, dy / n
        a = (self.a[0] - ux * pad, self.a[1] - uy * pad)
        b = (self.b[0] + ux * pad, self.b[1] + uy * pad)
        poly = LineString([a, b]).buffer(half_t, cap_style="flat")
        if not isinstance(poly, Polygon):
            raise TypeError("барьер двери — не многоугольник")
        return poly


def read_dxf(path: Path) -> Drawing:
    try:
        return readfile(str(path))
    except (OSError, DXFError) as exc:
        raise MepError("dxf_unreadable", f"DXF вида не читается: {exc}") from exc


def wall_points(doc: Drawing, params: Params) -> tuple[Arr2, bool]:
    """Вершины полилиний DXF (мм) для привязки к векторам PDF: (точки, слои найдены по именам).

    Сначала — слои контуров стен из параметров (имена всех известных версий движка). Если таких
    слоёв в DXF нет (движок переименовал слои), берутся все полилинии модели: геометрия DXF вида
    получена из векторов того же PDF, а саму привязку find_frame проверяет по совпадению вершин.
    Слои dxf_tie_exclude_layers (контуры шахт) не участвуют ни в том, ни в другом режиме.
    """
    layers = set(params.texts("dxf_wall_layers"))
    skip = set(params.texts("dxf_tie_exclude_layers"))
    named: list[tuple[float, float]] = []
    other: list[tuple[float, float]] = []
    for e in doc.modelspace():
        if isinstance(e, LWPolyline) and e.dxf.layer not in skip:
            target = named if e.dxf.layer in layers else other
            target += [(float(p[0]), float(p[1])) for p in e.get_points()]
    by_name = len(named) >= MIN_TIE_POINTS
    pts = named if by_name else [*named, *other]
    return np.array(pts, dtype=np.float64).reshape(-1, 2), by_name


@dataclass(frozen=True)
class DxfShaft:
    """Контур шахты из слоя шахт DXF (локальные координаты) и слова метки службы («ОВ», «ВК»)."""

    poly: Polygon
    labels: tuple[str, ...]


def _shaft_xdata(e: LWPolyline) -> tuple[str, tuple[str, ...]]:
    """Роль контура и слова метки из XDATA AR_PLAN_PASS; без XDATA — внешний контур без меток."""
    if not e.has_xdata(SHAFT_APPID):
        return "shafts", ()
    role = "shafts"
    words: list[str] = []
    for k, tag in enumerate(e.get_xdata(SHAFT_APPID)):
        if tag.code != 1000 or not isinstance(tag.value, str):
            continue
        if tag.value.startswith(SHAFT_LABEL_PREFIX):
            word = tag.value[len(SHAFT_LABEL_PREFIX) :].strip()
            if word:
                words.append(word)
        elif k == 0:
            role = tag.value
    return role, tuple(words)


def _largest_polygon(geom: BaseGeometry) -> Polygon | None:
    """Многоугольник как есть; у составной геометрии — наибольшая часть; пустое — None."""
    if isinstance(geom, Polygon):
        return None if geom.is_empty else geom
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]
    return max(parts, key=lambda g: g.area) if parts else None


def _ring_polygon(e: LWPolyline, shift: tuple[float, float]) -> Polygon | None:
    ring = [(float(p[0]) - shift[0], float(p[1]) - shift[1]) for p in e.get_points()]
    if len(ring) < 3:
        return None
    poly = Polygon(ring)
    return _largest_polygon(poly if poly.is_valid else poly.buffer(0))


def shaft_polys(doc: Drawing, params: Params, shift: tuple[float, float]) -> list[DxfShaft]:
    """Контуры шахт слоя dxf_shaft_layer: внешние контуры с метками, отверстия вычтены.

    Роль и метки — из XDATA AR_PLAN_PASS (нет XDATA — внешний контур без меток). Отверстие
    вычитается из наименьшего внешнего контура, который его содержит. Координаты локальные.
    """
    layer = params.text("dxf_shaft_layer")
    shells: list[tuple[Polygon, tuple[str, ...]]] = []
    holes: list[Polygon] = []
    for e in doc.modelspace():
        if not isinstance(e, LWPolyline) or e.dxf.layer != layer:
            continue
        poly = _ring_polygon(e, shift)
        if poly is None:
            continue
        role, words = _shaft_xdata(e)
        if role == "hole":
            holes.append(poly)
        else:
            shells.append((poly, words))
    cut: list[list[Polygon]] = [[] for _ in shells]
    for hole in holes:
        pt = hole.representative_point()
        owners = [k for k, (sh, _w) in enumerate(shells) if sh.contains(pt)]
        if owners:
            cut[min(owners, key=lambda k: shells[k][0].area)].append(hole)
    out: list[DxfShaft] = []
    for (shell, words), hs in zip(shells, cut, strict=True):
        geom: BaseGeometry = shell
        for hole in hs:
            geom = geom.difference(hole)
        poly = _largest_polygon(geom)
        if poly is not None:
            out.append(DxfShaft(poly, words))
    return out


def hatch_polys(doc: Drawing, layers: set[str], shift: tuple[float, float]) -> list[Polygon]:
    """Штриховки слоёв (монолит, кладка, утеплитель) многоугольниками в локальных координатах."""
    out: list[Polygon] = []
    for e in doc.modelspace():
        if not isinstance(e, Hatch) or e.dxf.layer not in layers:
            continue
        for path in e.paths:
            if not isinstance(path, PolylinePath) or len(path.vertices) < 3:
                continue
            ring = [(float(v[0]) - shift[0], float(v[1]) - shift[1]) for v in path.vertices]
            poly = Polygon(ring)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                out.append(poly)
    return out


def fallback_wall_polys(
    doc: Drawing,
    params: Params,
    shift: tuple[float, float],
    bbox: tuple[float, float, float, float],
) -> list[Polygon]:
    """Резервный режим: стены из штриховок DXF по fallback_wall_layers внутри рамки плана.

    Дополняют заливки стен PDF: на листах без марок «1-1/1» перегородки в PDF не закрашены.
    """
    x0, y0, x1, y1 = bbox
    pad = params.num("plan_bbox_pad_mm")
    layers = set(params.texts("fallback_wall_layers"))
    return [
        p
        for p in hatch_polys(doc, layers, shift)
        if p.bounds[0] > x0 - pad
        and p.bounds[2] < x1 + pad
        and p.bounds[1] > y0 - pad
        and p.bounds[3] < y1 + pad
    ]


def _fit_circle(pts: Arr2) -> tuple[Arr2, float]:
    a = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts**2).sum(1)
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    c = sol[:2]
    return c, float(np.sqrt(sol[2] + c @ c))


def _line_chains(lines: list[Line], join_mm: float) -> list[tuple[list[int], list[Arr2]]]:
    """Цепочки отрезков, сшитых концами (допуск join_mm): (номера отрезков, вершины по порядку).

    Цепочка идёт через вершины, в которых сходятся ровно два отрезка, и обрывается в узлах другой
    степени: дуга, упирающаяся в прямоугольник полотна, не сливается с ним.
    """
    ends: list[tuple[Arr2, Arr2]] = [
        (
            np.array([x.dxf.start.x, x.dxf.start.y], dtype=np.float64),
            np.array([x.dxf.end.x, x.dxf.end.y], dtype=np.float64),
        )
        for x in lines
    ]
    # узлы: слияние концов в пределах допуска (жадно, по первому найденному)
    nodes: list[Arr2] = []

    def node_of(p: Arr2) -> int:
        for k, q in enumerate(nodes):
            if float(np.hypot(*(p - q))) <= join_mm:
                return k
        nodes.append(p)
        return len(nodes) - 1

    edges = [(node_of(a), node_of(b)) for a, b in ends]
    at: dict[int, list[int]] = {}
    for i, (a, b) in enumerate(edges):
        at.setdefault(a, []).append(i)
        at.setdefault(b, []).append(i)
    seen: set[int] = set()
    chains: list[tuple[list[int], list[Arr2]]] = []
    starts = [k for k, es in at.items() if len(es) != 2] + [
        k for k, es in at.items() if len(es) == 2
    ]
    for s in starts:
        for first in at[s]:
            if first in seen:
                continue
            used: list[int] = []
            path = [nodes[s]]
            cur, e = s, first
            while e not in seen:
                seen.add(e)
                used.append(e)
                a, b = edges[e]
                cur = b if a == cur else a
                path.append(nodes[cur])
                nxt = [x for x in at[cur] if x != e]
                if len(at[cur]) != 2 or not nxt:
                    break
                e = nxt[0]
            chains.append((used, path))
    return chains


def _split_by_turn(
    used: list[int], pts: list[Arr2], max_turn_deg: float
) -> list[tuple[list[int], list[Arr2]]]:
    """Режет цепочку там, где ломаная поворачивает резко или меняет сторону поворота.

    Хорды дуги поворачивают одинаково и на небольшой угол; стык дуги с полотном или соседней дугой
    (на общей петле) — резкий излом.
    """
    pieces: list[tuple[list[int], list[Arr2]]] = []
    start, prev = 0, 0
    for k in range(1, len(pts) - 1):
        v1, v2 = pts[k] - pts[k - 1], pts[k + 1] - pts[k]
        turn = float(np.degrees(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], float(v1 @ v2))))
        sign = 1 if turn > 0 else -1
        if abs(turn) > max_turn_deg or (prev and sign != prev and abs(turn) > 0.5):
            pieces.append((used[start:k], pts[start : k + 1]))
            start, prev = k, 0
        else:
            prev = sign
    pieces.append((used[start:], pts[start:]))
    return pieces


def _door_arcs(
    blk: Iterable[DXFEntity], min_pts: int, join_mm: float, fit_tol: float, max_turn_deg: float
) -> tuple[list[Arr2], list[Line]]:
    """Дуги створок блока и прочие отрезки (полотно, порог).

    Дуга — незамкнутая полилиния не короче min_pts точек либо цепочка отрезков LINE (движок в
    профиле dark-monolith-shaft754 рисует дугу хордами) не короче min_pts вершин, с поворотом
    хорд в одну сторону и лежащая на окружности (невязка не больше fit_tol радиуса).
    """
    ents = list(blk)
    arcs: list[Arr2] = [
        np.array([(p[0], p[1]) for p in x.get_points()], dtype=np.float64)
        for x in ents
        if isinstance(x, LWPolyline) and not x.closed and len(x) >= min_pts
    ]
    lines = [x for x in ents if isinstance(x, Line)]
    in_arc: set[int] = set()
    for chain_used, chain_pts in _line_chains(lines, join_mm):
        for used, path in _split_by_turn(chain_used, chain_pts, max_turn_deg):
            pts = np.array(path, dtype=np.float64)
            if len(pts) < min_pts or float(np.hypot(*(pts[0] - pts[-1]))) <= join_mm:
                continue
            c, r = _fit_circle(pts)
            if r <= 0 or float(np.abs(np.hypot(*(pts - c).T) - r).max()) > fit_tol * r:
                continue
            arcs.append(pts)
            in_arc.update(used)
    return arcs, [lines[i] for i in range(len(lines)) if i not in in_arc]


def load_doors(doc: Drawing, params: Params, shift: tuple[float, float]) -> list[Door]:
    """Двери из блоков: центр дуги — петля, конец дуги вдали от полотна — кончик закрытой двери.

    Координаты возвращаются в локальной системе (сдвиг shift вычитается).
    """
    near_mm = params.num("door_leaf_near_mm")
    min_arc_pts = params.count("door_arc_min_points")
    join_mm = params.num("door_arc_chain_join_mm")
    fit_tol = params.num("door_arc_chain_fit_tol")
    max_turn = params.num("door_arc_chain_max_turn_deg")
    doors: list[Door] = []
    for e in doc.modelspace():
        if not isinstance(e, Insert):
            continue
        blk = doc.blocks[e.dxf.name]
        m = e.matrix44()

        def to_local(x: float, y: float, _m: Matrix44 = m) -> tuple[float, float]:
            v = _m.transform((x, y, 0))
            return (float(v.x) - shift[0], float(v.y) - shift[1])

        arcs, leaf_lines = _door_arcs(blk, min_arc_pts, join_mm, fit_tol, max_turn)
        leaf_pts: list[tuple[float, float]] = []
        for x in leaf_lines:
            leaf_pts += [(x.dxf.start.x, x.dxf.start.y), (x.dxf.end.x, x.dxf.end.y)]
        leaf = np.array(leaf_pts, dtype=np.float64).reshape(-1, 2)
        # дуга створки — незамкнутая полилиния или цепочка отрезков LINE; у двустворчатой двери дуг
        # две (у малой створки точек меньше), замкнутые полилинии блока — прямоугольники полотна
        # и порога
        for k, pts in enumerate(arcs):
            c, _ = _fit_circle(pts)
            ends = [pts[0], pts[-1]]
            dist = [float(np.hypot(*(leaf - q).T).min()) if len(leaf) else 1e9 for q in ends]
            near = [d < near_mm for d in dist]
            if near[0] == near[1]:
                tip = ends[0] if dist[0] > dist[1] else ends[1]
                note = "ambiguous_leaf"
            else:
                tip = ends[1] if near[0] else ends[0]
                note = ""
            doors.append(
                Door(
                    f"{e.dxf.name}#{k}",
                    to_local(float(c[0]), float(c[1])),
                    to_local(float(tip[0]), float(tip[1])),
                    note,
                )
            )
    return doors
