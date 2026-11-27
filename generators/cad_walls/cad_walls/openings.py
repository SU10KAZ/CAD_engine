"""Проёмы: двери (блоки на слоях дверей) и безымянные разрывы между соосными участками.

Дверь стоит в разрыве стены: торцы участков по обе стороны разрыва лежат на одной оси.
Торец — конец оси, продлённый вдоль неё до выхода из полигона участка. Ширина проёма — расстояние
между торцами (`gap`). Торец, касающийся другой конструкции (Т-примыкание, угол), тоже сторона
разрыва двери. Нет пары торцов — ближайший свободный разрыв вдоль оси несущей стены; нет и его —
проём `no_data` без перемычки и полотна (перемычка на сплошной стене не ставится никогда).
Хозяин проёма — стена, соосная проёму (не перпендикулярный монолит при Т-примыкании). Одна дверь —
один проём: дубли INSERT сливаются, разрыв занимает одна дверь, две створки рядом — один проём.
У проёма с разрывом есть торцевые сечения стен (отрезки от грани до грани): по ним строятся
перемычка и полотно двери.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from cad_walls.constructions import Construction
from cad_walls.dxfin import Door, WindowBay
from cad_walls.errors import Issue
from cad_walls.params import Params
from cad_walls.slab import lintel_shell, lintel_strip

FloatArr = npt.NDArray[np.float64]
MIN_BACK_MM = 100.0
MIN_GAP_MM = 1.0
# Сечение торца: глубина пробной линии внутрь стены, длина линии, окно вокруг оси (доля толщины)
SECTION_DEPTHS_MM = (10.0, 40.0, 100.0, 250.0)
SECTION_REACH_MM = 3000.0
SECTION_WINDOW = 0.8
SECTION_MERGED_RATIO = 1.3
# Сечение не короче этой доли толщины торца — полное; короче — пробуется глубже (косой торец)
SECTION_FULL_RATIO = 0.9
# Сечение, середина которого совпадает с точкой торца, — обрезок перпендикулярной стены
SECTION_SYMMETRY_TOL_MM = 1.0
# Запас зазора между торцами при проверке «разрыв свободен»
CLEAR_SHRINK_MM = 2.0
# Прижатие контура проёма к конструкциям в последней попытке перед `door_without_gap` (v1.28), мм.
VOID_RELAXED_CONTACT_MM = 300.0
CLAIM_TOL_MM = 50.0
# Дубль INSERT двери: центр и размеры bbox совпадают в пределах допуска
DOOR_DUP_TOL_MM = 50.0
# Створки двустворчатой двери: зазор между bbox блоков не больше
DOOR_LEAF_TOUCH_MM = 50.0
# Точка проёма лежит в полосе стены: половина толщины плюс запас
AXIS_FIT_SLACK_MM = 5.0
# Заход перемычки на стену площадью меньше этого — касание граней, а не заход
LINTEL_OVERLAP_TOL_MM2 = 25.0
LINTEL_FIT_STEPS = 8
# Окно из слоя окон: разрыв стены, перекрывающий не меньше этой доли пролёта, — само окно
WINDOW_GAP_OVERLAP = 0.5
# Окно по пролёту, из которого вычтены двери: остаток короче этого — окна нет (одна дверь)
WINDOW_MIN_REST_MM = 300.0
# Контур проёма блока двери: торцевое ребро у конструкции, если к ней прижато не меньше стольких
# из VOID_EDGE_SAMPLES точек ребра
VOID_EDGE_SAMPLES = (0.1, 0.3, 0.5, 0.7, 0.9)
VOID_EDGE_HITS = 3
# Контур проёма мельче более тонкой из стен у торцов больше чем на столько — это коробка или
# полотно, а не стена (погрешность координат контура — доли мм)
VOID_DEPTH_TOL_MM = 2.0

Pt = tuple[float, float]
Seg = tuple[Pt, Pt]


@dataclass(frozen=True)
class End:
    """Свободный торец участка: точка на оси и единичное направление наружу."""

    owner: int
    point: FloatArr
    direction: FloatArr
    part: int = 0  # индекс линии оси в конструкции-владельце


@dataclass
class Opening:
    id: str
    kind: str  # door | gap | window
    status: str  # ok | estimate | no_data
    host_id: str | None
    adjacent_ids: list[str]
    width: float
    width_source: str  # gap | block_bbox | window_bay
    thickness: float | None
    block_name: str | None
    handle: str | None
    center: tuple[float, float]
    # единичный вектор вдоль оси стены; знак нормализован (dx > 0, при dx == 0 — dy > 0)
    direction: tuple[float, float] | None = None
    # точка на оси стены посреди проёма — центр перемычки (center двери — центр блока со створкой)
    axis_point: tuple[float, float] | None = None
    # торцевые сечения стен по обе стороны разрыва (грань-грань); None — разрыва нет
    sections: tuple[Seg, Seg] | None = None
    # отрезок разрыва между серединами торцов; нужен, чтобы другой проём не занял тот же разрыв
    span: Seg | None = None
    # перемычка в плане (4 точки против часовой, стороны параллельны проёму) и ось полотна двери
    lintel: list[Pt] | None = None
    leaf_axis: Seg | None = None
    # номер пролёта окна движка (GLAZING_BAY_NNN); только у kind == window
    bay_id: str | None = None
    # разрыв между двумя отдельно стоящими колоннами: шаг колонн, а не проём; остаётся только
    # если на нём стоит пролёт окна движка (`drop_column_gaps` после `apply_windows`)
    between_columns: bool = False


def _axis_point(con: Construction, center: tuple[float, float]) -> tuple[float, float] | None:
    """Ближайшая к точке точка оси конструкции."""
    lines = [LineString(line) for line in con.axis if len(line) >= 2]
    if not lines:
        return None
    pt = shapely.Point(center)
    best = min(lines, key=lambda ln: ln.distance(pt))
    near = best.interpolate(best.project(pt))
    return (round(near.x, 3), round(near.y, 3))


def unit_direction(dx: float, dy: float) -> tuple[float, float] | None:
    """Единичный вектор с детерминированным знаком; нулевой вектор — None."""
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return None
    ux, uy = round(dx / norm, 6) + 0.0, round(dy / norm, 6) + 0.0
    if ux < 0 or (ux == 0 and uy < 0):
        ux, uy = -ux + 0.0, -uy + 0.0
    return ux, uy


def _axis_direction(con: Construction, center: tuple[float, float]) -> tuple[float, float] | None:
    """Направление ближайшего к точке звена оси конструкции."""
    best: tuple[float, float, float] | None = None
    c = np.asarray(center, dtype=np.float64)
    for line in con.axis:
        arr = np.asarray(line, dtype=np.float64)
        for a, b in pairwise(arr):
            dist = _seg_dist(c, a, b)
            if best is None or dist < best[0]:
                best = (dist, float(b[0] - a[0]), float(b[1] - a[1]))
    return None if best is None else unit_direction(best[1], best[2])


def _end_of(
    line: FloatArr, at_start: bool, t: float, poly: shapely.Polygon
) -> tuple[FloatArr, FloatArr] | None:
    """Торец у одного конца ломаной оси: точка выхода оси из полигона и направление наружу."""
    pts = line[::-1] if at_start else line
    axis = LineString(pts)
    back = max(t, MIN_BACK_MM)
    if axis.length < back / 2:
        return None
    base = axis.interpolate(max(axis.length - back, 0.0))
    origin = np.array([base.x, base.y], dtype=np.float64)
    vec = pts[-1] - origin
    norm = float(np.hypot(*vec))
    if norm < 1e-6:
        return None
    d = vec / norm
    hit = poly.intersection(LineString([origin, origin + d * (back + 3 * t)]))
    parts = [g for g in shapely.get_parts(hit) if g.geom_type == "LineString" and not g.is_empty]
    if not parts:
        return None
    here = min(parts, key=lambda g: g.distance(Point(origin)))
    coords = np.asarray(here.coords, dtype=np.float64)
    return coords[int(np.argmax(coords @ d))], d


def free_ends(cons: list[Construction], p: Params, touching: bool = False) -> list[End]:
    """Торцы участков: свободные (не касаются другой конструкции или участка) или все (touching)."""
    tol = p.num("end_contact_tol_mm")
    tree = STRtree([c.polygon for c in cons])
    out: list[End] = []
    for i, c in enumerate(cons):
        # участки линий оси до склейки; нет их или не сходятся с осями — как у целой конструкции
        parts = c.axis_parts if len(c.axis_parts) == len(c.axis) else []
        for k, line in enumerate(c.axis):
            arr = np.asarray(line, dtype=np.float64)
            for at_start in (True, False):
                found = _end_of(arr, at_start, c.thickness, parts[k] if parts else c.polygon)
                if found is None:
                    continue
                point, d = found
                pt = Point(point)
                near = tree.query(pt.buffer(tol))
                if not touching:
                    if any(int(j) != i and cons[int(j)].polygon.distance(pt) < tol for j in near):
                        continue
                    if any(k2 != k and part.distance(pt) < tol for k2, part in enumerate(parts)):
                        continue
                out.append(End(i, point, d, k))
    return out


def _seg_dist(p: FloatArr, a: FloatArr, b: FloatArr) -> float:
    ab = b - a
    denom = float(ab @ ab)
    f = 0.0 if denom == 0 else min(max(float((p - a) @ ab) / denom, 0.0), 1.0)
    return float(np.hypot(*(p - (a + ab * f))))


def _coaxial(a: End, b: End, cons: list[Construction], cos_split: float) -> float | None:
    """Ширина разрыва между двумя торцами, если они смотрят друг на друга по одной оси."""
    if float(a.direction @ b.direction) > -cos_split:
        return None
    v = b.point - a.point
    gap = float(np.hypot(*v))
    if gap < MIN_GAP_MM or float(v @ a.direction) <= 0 or float(v @ b.direction) >= 0:
        return None
    half = max(cons[a.owner].thickness, cons[b.owner].thickness) / 2
    off_a = abs(float(v[0] * a.direction[1] - v[1] * a.direction[0]))
    off_b = abs(float(v[0] * b.direction[1] - v[1] * b.direction[0]))
    if off_a > half or off_b > half:
        return None
    if a.owner == b.owner:
        # одна конструкция: торцы разных участков, между которыми есть зазор (кольцо с разрывом)
        parts = cons[a.owner].axis_parts
        if a.part == b.part or len(parts) != len(cons[a.owner].axis):
            return None
        if parts[a.part].distance(parts[b.part]) < MIN_GAP_MM:
            return None
    elif cons[a.owner].polygon.distance(cons[b.owner].polygon) < MIN_GAP_MM:
        return None
    return gap


def _host(
    cons: list[Construction],
    idx: list[int],
    direction: tuple[float, float] | None = None,
    refs: tuple[FloatArr, ...] = (),
    center: tuple[float, float] | None = None,
    cos_split: float = 0.0,
) -> Construction:
    """Несущая стена проёма: соосная проёму, среди соосных — ближайшая к центру, затем толстая.

    Соосная — ось параллельна проёму в пределах угла склейки и торец проёма лежит в полосе стены
    (`_axis_fit`). Несоосные (перпендикулярный монолит при Т-примыкании) берутся, только когда
    соосных нет: более толстая, при равенстве — первая по id. Без направления — более толстая.
    """
    if direction is None or center is None or not refs:
        return min((cons[i] for i in idx), key=lambda c: (-c.thickness, c.id))
    mid = Point(center)

    def key(i: int) -> tuple[int, int, float, str]:
        c = cons[i]
        fit = any(_axis_fit(c, ref, direction, cos_split) is not None for ref in refs)
        near = round(c.polygon.distance(mid) / CLAIM_TOL_MM) if fit else 0
        return (0 if fit else 1, near, -c.thickness, c.id)

    return cons[min(idx, key=key)]


def _opening_id(kind: str, key: str, center: tuple[float, float]) -> str:
    raw = f"{kind}|{key}|{round(center[0])}|{round(center[1])}"
    return hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def _unique(openings: list[Opening]) -> list[Opening]:
    used: dict[str, int] = {}
    for o in openings:
        n = used.get(o.id, 0)
        used[o.id] = n + 1
        if n:
            o.id = f"{o.id}-{n + 1}"
    return openings


def _round_pt(pt: FloatArr) -> Pt:
    return (round(float(pt[0]), 3), round(float(pt[1]), 3))


def _section(
    poly: shapely.Polygon, q: FloatArr, inward: FloatArr, d: FloatArr, t_end: float
) -> Seg | None:
    """Сечение стены у торца: отрезок поперёк d от грани до грани на линии торца (через точку q).

    Пробная линия идёт чуть внутри стены от торца; берётся кусок, ближайший к оси. Окно вокруг
    оси — 0,8 толщины стены торца; кусок длиннее 1,3 толщины (в полигон склеена перпендикулярная
    стена) сжимается до самой толщины. Кусок короче 0,9 толщины (косой торец) — линия уходит
    глубже, берётся самый длинный из найденных.
    """
    n = np.array([-d[1], d[0]], dtype=np.float64)
    best: tuple[float, float] | None = None
    for depth in SECTION_DEPTHS_MM:
        c = q + inward * depth
        line = LineString([c - n * SECTION_REACH_MM, c + n * SECTION_REACH_MM])
        pieces: list[tuple[float, float]] = []
        for g in shapely.get_parts(poly.intersection(line)):
            if g.geom_type != "LineString" or g.length < MIN_GAP_MM:
                continue
            us = sorted(float((np.asarray(xy, dtype=np.float64) - q) @ n) for xy in g.coords)
            pieces.append((us[0], us[-1]))
        if not pieces:
            continue
        lo0, hi0 = min(
            pieces, key=lambda r: 0.0 if r[0] <= 0 <= r[1] else min(abs(r[0]), abs(r[1]))
        )
        half = SECTION_WINDOW * t_end
        if hi0 - lo0 > SECTION_MERGED_RATIO * t_end:
            half = min(half, t_end / 2)
        lo, hi = max(lo0, -half), min(hi0, half)
        if hi - lo < MIN_GAP_MM:
            continue
        if best is None or hi - lo > best[1] - best[0]:
            best = (lo, hi)
        # Косой торец: у самого торца кусок неполный, глубже — во всю толщину
        if hi - lo >= SECTION_FULL_RATIO * t_end:
            break
    return None if best is None else (_round_pt(q + n * best[0]), _round_pt(q + n * best[1]))


def _sections(cons: list[Construction], a: End, b: End) -> tuple[Seg, Seg] | None:
    sa = _section(
        cons[a.owner].polygon, a.point, -a.direction, a.direction, cons[a.owner].thickness
    )
    sb = _section(
        cons[b.owner].polygon, b.point, -b.direction, a.direction, cons[b.owner].thickness
    )
    return None if sa is None or sb is None else (sa, sb)


def _axis_fit(
    con: Construction, pt: FloatArr, d: tuple[float, float], cos_split: float
) -> float | None:
    """Смещение точки поперёк ближайшей оси конструкции, параллельной проёму; нет такой — None.

    Подходит звено оси, параллельное `d` в пределах угла склейки, в полосе стены (половина толщины
    плюс запас) и не дальше толщины от конца звена (торец проёма лежит за концом оси).
    Перпендикулярные звенья той же конструкции (угол, Т-образный пилон) в расчёт не входят.
    """
    best: float | None = None
    for line in con.axis:
        arr = np.asarray(line, dtype=np.float64)
        for a, b in pairwise(arr):
            ab = b - a
            norm = float(np.hypot(*ab))
            if norm < 1e-6:
                continue
            u = ab / norm
            if abs(float(u[0] * d[0] + u[1] * d[1])) < cos_split:
                continue
            rel = pt - a
            lateral = abs(float(rel[0] * -u[1] + rel[1] * u[0]))
            along = float(rel @ u)
            beyond = max(-along, along - norm, 0.0)
            if lateral > con.thickness / 2 + AXIS_FIT_SLACK_MM or beyond > con.thickness:
                continue
            if best is None or lateral < best:
                best = lateral
    return best


def _is_coaxial(con: Construction, pt: FloatArr, d: tuple[float, float], cos_split: float) -> bool:
    """Ось стены у торца параллельна проёму (в пределах угла склейки) и проходит через торец."""
    return _axis_fit(con, pt, d, cos_split) is not None


def _wall_like(
    sec: Seg, direction: tuple[float, float], origin: Pt, thickness: float, point: FloatArr
) -> bool:
    """Сечение торца — стена толщины хозяина: не шире 1,3 толщины, смещение не больше половины.

    Берёт грани торца, когда ось стены у торца не нашлась (Г-образный монолит без звена оси на
    вылете). Сечение, симметричное относительно точки торца, — обрезок перпендикулярной стены
    (`_section` сжимает длинный кусок до толщины вокруг точки): грани оно не даёт.
    """
    nx, ny = -direction[1], direction[0]
    us = [(pt[0] - origin[0]) * nx + (pt[1] - origin[1]) * ny for pt in sec]
    lo, hi = min(us), max(us)
    u_point = float((point[0] - origin[0]) * nx + (point[1] - origin[1]) * ny)
    if abs((lo + hi) / 2 - u_point) < SECTION_SYMMETRY_TOL_MM:
        return False
    return hi - lo <= SECTION_MERGED_RATIO * thickness and abs((lo + hi) / 2) <= thickness / 2


def _frame(
    cons: list[Construction],
    owners: tuple[int, int],
    points: tuple[FloatArr, FloatArr],
    sections: tuple[Seg, Seg] | None,
    direction: tuple[float, float] | None,
    origin: Pt,
    host: Construction,
    cos_split: float,
    p: Params,
) -> tuple[list[Pt] | None, Seg | None]:
    """Перемычка и ось полотна: ширина по сторонам с соосной стеной, иначе по оси хоста."""
    if sections is None or direction is None:
        return None, None
    flags = (
        _is_coaxial(cons[owners[0]], points[0], direction, cos_split)
        or _wall_like(sections[0], direction, origin, host.thickness, points[0]),
        _is_coaxial(cons[owners[1]], points[1], direction, cos_split)
        or _wall_like(sections[1], direction, origin, host.thickness, points[1]),
    )
    found = lintel_strip(sections, direction, origin, flags, host.thickness)
    if found is None:
        return None, None
    return _fit_lintel(found, direction, cons, p) or found


def _pick_cut(
    options: list[tuple[float, str, float]],
    u_span: tuple[float, float],
    depth_init: float,
    min_ratio: float,
    rect_hit: bool,
) -> tuple[float, str, float]:
    """Какой край срезать: перемычка обязана перекрывать проём по оси, поэтому режется толщина.

    Срез поперёк оси (`u0`, `u1`) предпочтительнее среза по оси (`s0`, `s1`), пока после него
    остаётся не меньше `min_ratio` исходной толщины; иначе — край с наименьшей потерей площади
    (прежнее поведение), а недокрытие потом отмечает `lintel_issues`. Только для прямоугольного
    захода (перегородка, ступень смещённых стен): косой торец даёт клин, его по-прежнему срезает
    край по оси.
    """
    if not rect_hit:
        return min(options)
    u0, u1 = u_span
    across = [
        o
        for o in options
        if o[1] in ("u0", "u1")
        and (u1 - o[2] if o[1] == "u0" else o[2] - u0) >= min_ratio * depth_init
    ]
    return min(across) if across else min(options)


def _fit_lintel(
    found: tuple[list[Pt], Seg],
    direction: tuple[float, float],
    cons: list[Construction],
    p: Params,
) -> tuple[list[Pt], Seg] | None:
    """Срезает заход перемычки на стены: прямоугольник остаётся в осях проёма, но не лезет в стену.

    Заход — пересечение перемычки с полигоном конструкции больше `LINTEL_OVERLAP_TOL_MM2` (косой
    торец, перпендикулярная стена в окне сечения). Срезается край по `_pick_cut`: сначала поперёк
    оси (толщина), по оси — только если толщина упала бы ниже допустимой доли. Ничего не задето
    или прямоугольник вырождается — None.
    """
    ring = found[0]
    dx, dy = direction
    nx, ny = -dy, dx
    ox, oy = ring[0]

    def local(x: float, y: float) -> tuple[float, float]:
        return (x - ox) * dx + (y - oy) * dy, (x - ox) * nx + (y - oy) * ny

    s0, u0 = 0.0, 0.0
    s1, _ = local(*ring[1])
    _, u1 = local(*ring[3])
    if s1 - s0 < 1.0 or u1 - u0 < 1.0:
        return None
    u0_init, u1_init = u0, u1
    min_depth_ratio = p.num("lintel_min_depth_ratio")
    rect_fill = p.num("lintel_rect_hit_fill")
    changed = False
    for _ in range(LINTEL_FIT_STEPS):
        rect = Polygon(
            [
                (ox + dx * a + nx * b, oy + dy * a + ny * b)
                for a, b in ((s0, u0), (s1, u0), (s1, u1), (s0, u1))
            ]
        )
        worst: tuple[float, float, float, float, float] | None = None
        for con in cons:
            if not rect.intersects(con.polygon):
                continue
            hit = rect.intersection(con.polygon)
            if hit.area <= LINTEL_OVERLAP_TOL_MM2:
                continue
            pts = [local(float(x), float(y)) for x, y in shapely.get_coordinates(hit)]
            gs = [pt[0] for pt in pts]
            gu = [pt[1] for pt in pts]
            if worst is None or hit.area > worst[0]:
                worst = (hit.area, min(gs), max(gs), min(gu), max(gu))
        if worst is None:
            break
        hit_area, gs0, gs1, gu0, gu1 = worst
        box_area = (gs1 - gs0) * (gu1 - gu0)
        rect_hit = box_area > 0 and hit_area >= rect_fill * box_area
        eps = 1.0
        options: list[tuple[float, str, float]] = []
        if gs0 <= s0 + eps and gs1 < s1 - eps:
            options.append(((gs1 - s0) * (u1 - u0), "s0", gs1))
        if gs1 >= s1 - eps and gs0 > s0 + eps:
            options.append(((s1 - gs0) * (u1 - u0), "s1", gs0))
        if gu0 <= u0 + eps and gu1 < u1 - eps:
            options.append(((gu1 - u0) * (s1 - s0), "u0", gu1))
        if gu1 >= u1 - eps and gu0 > u0 + eps:
            options.append(((u1 - gu0) * (s1 - s0), "u1", gu0))
        if not options:
            break
        _, side, value = _pick_cut(options, (u0, u1), u1_init - u0_init, min_depth_ratio, rect_hit)
        if side == "s0":
            s0 = value
        elif side == "s1":
            s1 = value
        elif side == "u0":
            u0 = value
        else:
            u1 = value
        changed = True
        if s1 - s0 < 1.0 or u1 - u0 < 1.0:
            return None

    if not changed:
        return None

    def world(a: float, b: float) -> Pt:
        return (round(ox + dx * a + nx * b, 3), round(oy + dy * a + ny * b, 3))

    mid = (u0 + u1) / 2
    return [world(s0, u0), world(s1, u0), world(s1, u1), world(s0, u1)], (
        world(s0, mid),
        world(s1, mid),
    )


def _clear(a: End, b: End, tree: STRtree) -> bool:
    """Отрезок между торцами не пересекает ни одну конструкцию (края отступом не считаются)."""
    v = b.point - a.point
    norm = float(np.hypot(*v))
    if norm <= 2 * CLEAR_SHRINK_MM:
        return True
    u = v / norm
    seg = LineString([a.point + u * CLEAR_SHRINK_MM, b.point - u * CLEAR_SHRINK_MM])
    return len(tree.query(seg, predicate="intersects")) == 0


def _pair_opening(
    door: Door, a: End, b: End, gap: float, cons: list[Construction], cos_split: float, p: Params
) -> Opening:
    owners = sorted({a.owner, b.owner}, key=lambda i: cons[i].id)
    sections = _sections(cons, a, b)
    direction = unit_direction(float(a.direction[0]), float(a.direction[1]))
    axis_point = (
        round(float(a.point[0] + b.point[0]) / 2, 3),
        round(float(a.point[1] + b.point[1]) / 2, 3),
    )
    host = _host(cons, owners, direction, (a.point, b.point), axis_point, cos_split)
    lintel, leaf_axis = _frame(
        cons,
        (a.owner, b.owner),
        (a.point, b.point),
        sections,
        direction,
        axis_point,
        host,
        cos_split,
        p,
    )
    return Opening(
        id=_opening_id("door", door.handle, door.center),
        kind="door",
        status="ok",
        host_id=host.id,
        adjacent_ids=[cons[i].id for i in owners],
        width=gap,
        width_source="gap",
        thickness=host.thickness,
        block_name=door.block_name,
        handle=door.handle,
        center=door.center,
        direction=direction,
        axis_point=axis_point,
        sections=sections,
        span=(_round_pt(a.point), _round_pt(b.point)),
        lintel=lintel,
        leaf_axis=leaf_axis,
    )


def _taken(a: FloatArr, b: FloatArr, claimed: list[Seg]) -> bool:
    """Разрыв a-b уже занят: середина одного отрезка лежит на другом (в пределах допуска)."""
    mid = (a + b) / 2
    for c0, c1 in claimed:
        p0, p1 = np.asarray(c0, dtype=np.float64), np.asarray(c1, dtype=np.float64)
        if _seg_dist(mid, p0, p1) <= CLAIM_TOL_MM or _seg_dist((p0 + p1) / 2, a, b) <= CLAIM_TOL_MM:
            return True
    return False


def _span_near_door(door: Door, a: FloatArr, b: FloatArr, tol: float) -> bool:
    """Оба конца разрыва лежат на bbox блока двери или не дальше `tol` от него."""
    hw, hh = door.width / 2, door.height / 2
    for pt in (a, b):
        ex = max(abs(float(pt[0]) - door.center[0]) - hw, 0.0)
        ey = max(abs(float(pt[1]) - door.center[1]) - hh, 0.0)
        if math.hypot(ex, ey) > tol:
            return False
    return True


def _door_by_ends(
    door: Door,
    ends: list[End],
    cons: list[Construction],
    p: Params,
    tree: STRtree | None,
    claimed: list[Seg] | None = None,
) -> Opening | None:
    """Дверь в разрыве между двумя торцами; `tree` — проверка, что разрыв между ними свободен.

    Разрыв, уже занятый другой дверью (`claimed`), пропускается.
    """
    reach = door.max_side + p.num("door_gap_tol_mm")
    cos_split = math.cos(math.radians(p.num("split_angle_deg")))
    center = np.asarray(door.center, dtype=np.float64)
    near = [e for e in ends if float(np.hypot(*(e.point - center))) <= reach]
    best: tuple[float, End, End, float] | None = None
    min_gap = p.num("min_gap_mm")
    for i, a in enumerate(near):
        for b in near[i + 1 :]:
            gap = _coaxial(a, b, cons, cos_split)
            # разрыв короче min_gap_mm — щель в узле стен, а не проём двери
            if gap is None or gap > reach or gap < min_gap:
                continue
            if not _span_near_door(door, a.point, b.point, p.num("door_gap_tol_mm")):
                continue
            dist = _seg_dist(center, a.point, b.point)
            if dist > door.max_side / 2 + p.num("door_gap_tol_mm"):
                continue
            if tree is not None and not _clear(a, b, tree):
                continue
            if claimed and _taken(a.point, b.point, claimed):
                continue
            score = gap + 2 * dist
            if best is None or score < best[0]:
                best = (score, a, b, gap)
    if best is None:
        return None
    _, a, b, gap = best
    return _pair_opening(door, a, b, gap, cons, cos_split, p)


def _axis_lines(
    con: Construction, center: FloatArr, reach: float
) -> list[tuple[tuple[float, float], Pt]]:
    """Звенья осей конструкции не дальше `reach` от точки: направление и ближайшая точка звена."""
    out: list[tuple[tuple[float, float], Pt]] = []
    for line in con.axis:
        arr = np.asarray(line, dtype=np.float64)
        for a, b in pairwise(arr):
            ab = b - a
            denom = float(ab @ ab)
            unit = unit_direction(float(ab[0]), float(ab[1]))
            if denom <= 0 or unit is None or _seg_dist(center, a, b) > reach:
                continue
            f = min(max(float((center - a) @ ab) / denom, 0.0), 1.0)
            out.append((unit, _round_pt(a + ab * f)))
    return out


def _on_jamb(door: Door, a: FloatArr, b: FloatArr) -> bool:
    """Край разрыва a-b лежит на грани откоса из блока двери (в пределах `CLAIM_TOL_MM`)."""
    for j0, j1 in door.jambs:
        q0, q1 = np.asarray(j0, dtype=np.float64), np.asarray(j1, dtype=np.float64)
        if _seg_dist(a, q0, q1) <= CLAIM_TOL_MM or _seg_dist(b, q0, q1) <= CLAIM_TOL_MM:
            return True
    return False


def _void_end_lines(door: Door, reach: float) -> tuple[Seg, Seg] | None:
    """Торцы контура проёма из блока двери, продолженные поперёк стены на `reach` в обе стороны.

    Контур проёма движок строит по коробке двери; в утеплённой стене коробка стоит у грани
    утеплителя, а разрыв кладки — дальше, за утеплителем (АР1.1 стр. 141 ЖК Знаки: 317 мм от
    контура). Нет контура или он вырожден — None.
    """
    if door.void is None:
        return None
    rect = door.void.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return None
    c = np.asarray(rect.exterior.coords, dtype=np.float64)[:4]
    if float(np.hypot(*(c[1] - c[0]))) < float(np.hypot(*(c[2] - c[1]))):
        c = np.roll(c, -1, axis=0)
    long_side = c[1] - c[0]
    length = float(np.hypot(*long_side))
    if length <= 0:
        return None
    u = long_side / length
    n = np.array([-u[1], u[0]], dtype=np.float64) * reach
    mid_a, mid_b = (c[3] + c[0]) / 2, (c[1] + c[2]) / 2
    return (
        (_round_pt(mid_a - n), _round_pt(mid_a + n)),
        (_round_pt(mid_b - n), _round_pt(mid_b + n)),
    )


def _on_void_ends(ends: tuple[Seg, Seg] | None, a: FloatArr, b: FloatArr, cos_split: float) -> bool:
    """Края разрыва a-b лежат каждый на своём продолжении торца контура проёма (`CLAIM_TOL_MM`)."""
    if ends is None:
        return False
    (e0, e1), (f0, f1) = ends
    end_a = (np.asarray(e0, dtype=np.float64), np.asarray(e1, dtype=np.float64))
    end_b = (np.asarray(f0, dtype=np.float64), np.asarray(f1, dtype=np.float64))
    v = b - a
    norm = float(np.hypot(*v))
    along = end_b[0] + end_b[1] - end_a[0] - end_a[1]
    span = float(np.hypot(*along))
    if norm <= 0 or span <= 0 or abs(float(v @ along)) / (norm * span) < cos_split:
        return False

    def on(pt: FloatArr, seg: tuple[FloatArr, FloatArr]) -> bool:
        return _seg_dist(pt, seg[0], seg[1]) <= CLAIM_TOL_MM

    return (on(a, end_a) and on(b, end_b)) or (on(a, end_b) and on(b, end_a))


@dataclass(frozen=True)
class VoidSpan:
    """Проём по контуру проёма из блока двери: оба торца у конструкций, между ними пусто."""

    a: FloatArr  # середины торцевых рёбер контура
    b: FloatArr
    unit: FloatArr  # единичный вектор от a к b
    length: float
    depth: float
    owners: tuple[int, int]
    sections: tuple[Seg, Seg]

    @property
    def seg(self) -> Seg:
        return (_round_pt(self.a), _round_pt(self.b))


def _edge_owner(
    e0: FloatArr, e1: FloatArr, cons: list[Construction], tree: STRtree, tol: float
) -> int | None:
    """Конструкция, к которой прижато торцевое ребро контура проёма; нет такой — None."""
    points = [Point(e0 + (e1 - e0) * f) for f in VOID_EDGE_SAMPLES]
    best: tuple[int, str, int] | None = None
    for j in tree.query(LineString([e0, e1]).buffer(tol)):
        poly = cons[int(j)].polygon
        hits = sum(1 for pt in points if poly.distance(pt) <= tol)
        key = (-hits, cons[int(j)].id, int(j))
        if hits >= VOID_EDGE_HITS and (best is None or key < best):
            best = key
    return None if best is None else best[2]


def void_span(
    door: Door, cons: list[Construction], tree: STRtree, p: Params, tol: float | None = None
) -> VoidSpan | None:
    """Проём двери по контуру проёма из её блока (движок: прямоугольник между откосами).

    Годится, когда контур свободен от конструкций, а оба торцевых ребра одного направления
    прижаты к конструкциям (зазор не больше `door_void_contact_tol_mm`, при `tol` — не больше него):
    так находятся двери в
    углу поперёк осей соседних стен и двери между зубцами перпендикулярных стен, у которых нет
    пары соосных торцов. Подходят оба направления — берётся длинное.
    """
    if door.void is None:
        return None
    rect = door.void.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return None
    inner = door.void.buffer(-CLEAR_SHRINK_MM)
    if not inner.is_empty and any(
        cons[int(j)].polygon.intersection(inner).area > LINTEL_OVERLAP_TOL_MM2
        for j in tree.query(inner, predicate="intersects")
    ):
        return None
    c = np.asarray(rect.exterior.coords, dtype=np.float64)[:4]
    tol = p.num("door_void_contact_tol_mm") if tol is None else tol
    best: VoidSpan | None = None
    for k in (0, 1):
        p0, p1, p2, p3 = (c[(k + i) % 4] for i in range(4))
        length = float(np.hypot(*(p1 - p0)))
        depth = float(np.hypot(*(p2 - p1)))
        if length < p.num("min_gap_mm") or depth < MIN_GAP_MM:
            continue
        first = _edge_owner(p3, p0, cons, tree, tol)
        second = _edge_owner(p1, p2, cons, tree, tol)
        if first is None or second is None:
            continue
        if best is None or length > best.length:
            best = VoidSpan(
                a=(p3 + p0) / 2,
                b=(p1 + p2) / 2,
                unit=(p1 - p0) / length,
                length=length,
                depth=depth,
                owners=(first, second),
                sections=((_round_pt(p3), _round_pt(p0)), (_round_pt(p1), _round_pt(p2))),
            )
    return best


def _agrees(op: Opening, span: VoidSpan, cos_split: float) -> bool:
    """Найденный разрыв — тот же проём, что контур блока двери: параллелен и лежит на нём."""
    if op.span is None:
        return False
    a, b = np.asarray(op.span[0], dtype=np.float64), np.asarray(op.span[1], dtype=np.float64)
    v = b - a
    norm = float(np.hypot(*v))
    if norm < MIN_GAP_MM or abs(float(v @ span.unit)) / norm < cos_split:
        return False
    return _taken(a, b, [span.seg])


def _onto_axis(
    con: Construction, pt: Pt, direction: tuple[float, float] | None, reach: float
) -> Pt:
    """Точка, сдвинутая поперёк `direction` на ось конструкции; вдоль — на месте.

    Сдвиг больше `reach` (ближайшая точка оси — на чужом звене, например на перпендикулярной
    стене той же конструкции) не делается: точка остаётся прежней. Нужна перемычке окна без
    разрыва, урезанной по толщине хозяина.
    """
    near = _axis_point(con, pt)
    if near is None or direction is None:
        return pt
    nx, ny = -direction[1], direction[0]
    off = (near[0] - pt[0]) * nx + (near[1] - pt[1]) * ny
    if abs(off) > reach:
        return pt
    return (round(pt[0] + nx * off, 3), round(pt[1] + ny * off, 3))


def _void_opening(
    door: Door, span: VoidSpan, cons: list[Construction], cos_split: float
) -> Opening:
    """Проём двери по контуру блока: ширина и положение — по контуру, полотно — по его оси.

    Глубина контура бывает глубиной коробки или полотна, а не стены (контур 830 x 40 в стене 80).
    Контур не мельче более тонкой из стен у торцов — перемычка по контуру. Мельче — перемычка по
    общей полосе сечений стен у торцов проёма (`_section`), не глубже `SECTION_MERGED_RATIO` толщин
    более тонкой стены; сечения не нашлись — на её толщину вокруг середины контура.
    """
    direction = unit_direction(float(span.unit[0]), float(span.unit[1]))
    mid = _round_pt((span.a + span.b) / 2)
    owners = sorted(set(span.owners), key=lambda i: cons[i].id)
    host = _host(cons, owners, direction, (span.a, span.b), mid, cos_split)
    first, second = cons[span.owners[0]], cons[span.owners[1]]
    sa = _section(first.polygon, span.a, -span.unit, span.unit, first.thickness)
    sb = _section(second.polygon, span.b, span.unit, span.unit, second.thickness)
    sections = span.sections if sa is None or sb is None else (sa, sb)
    thin = min(first.thickness, second.thickness)
    depth = span.depth
    if span.depth < thin - VOID_DEPTH_TOL_MM:
        depth = thin
    if depth > span.depth and sa is not None and sb is not None:
        # контур мельче стены (коробка, полотно): перемычка — общая полоса сечений стен у торцов
        n = np.array([-span.unit[1], span.unit[0]], dtype=np.float64)
        base = np.asarray(mid, dtype=np.float64)
        ranges = [
            sorted(float((np.asarray(q, dtype=np.float64) - base) @ n) for q in seg)
            for seg in (sa, sb)
        ]
        lo, hi = max(r[0] for r in ranges), min(r[-1] for r in ranges)
        if hi - lo >= span.depth:
            mid = _round_pt(base + n * (lo + hi) / 2)
            depth = max(span.depth, min(hi - lo, SECTION_MERGED_RATIO * thin))
    shell = lintel_shell(mid, direction, span.length, depth)
    return Opening(
        id=_opening_id("door", door.handle, door.center),
        kind="door",
        status="ok",
        host_id=host.id,
        adjacent_ids=[cons[i].id for i in owners],
        width=span.length,
        width_source="gap",
        thickness=host.thickness,
        block_name=door.block_name,
        handle=door.handle,
        center=door.center,
        direction=direction,
        axis_point=mid,
        sections=sections,
        span=span.seg,
        lintel=None if shell is None else [(round(x, 3), round(y, 3)) for x, y in shell],
        leaf_axis=span.seg,
    )


def _solid_runs(
    origin: FloatArr, d: FloatArr, lo: float, hi: float, cons: list[Construction], tree: STRtree
) -> list[tuple[float, float, int, int]]:
    """Занятые конструкциями отрезки линии: (начало, конец, владелец начала, владелец конца)."""
    line = LineString([origin + d * lo, origin + d * hi])
    raw: list[tuple[float, float, int]] = []
    for j in tree.query(line, predicate="intersects"):
        for g in shapely.get_parts(cons[int(j)].polygon.intersection(line)):
            # Схлопнутый многоугольник (нулевая площадь) даёт пустой отрезок: точек нет.
            if g.geom_type != "LineString" or g.is_empty:
                continue
            ss = sorted(float((np.asarray(xy, dtype=np.float64) - origin) @ d) for xy in g.coords)
            raw.append((ss[0], ss[-1], int(j)))
    raw.sort()
    runs: list[tuple[float, float, int, int]] = []
    for start, end, j in raw:
        if runs and start <= runs[-1][1] + MIN_GAP_MM:
            s0, e0, o0, oe = runs[-1]
            runs[-1] = (s0, max(e0, end), o0, j if end > e0 else oe)
        else:
            runs.append((start, end, j, j))
    return runs


def _search_gap(
    door: Door,
    cons: list[Construction],
    tree: STRtree,
    p: Params,
    claimed: list[Seg],
) -> Opening | None:
    """Ближайший свободный разрыв вдоль оси несущей стены рядом с блоком двери.

    Разрыв, край которого лежит на грани откоса из блока двери (`door.jambs`) и в который попадает
    центр блока, подтверждён движком: он может быть шире блока (полуторная дверь, в блоке одно
    полотно) — до `door_jamb_gap_ratio` больших сторон блока, и дальний край не обязан быть у
    блока. Так же подтверждён разрыв, оба края которого лежат на продолжениях торцов контура
    проёма поперёк стены (`_on_void_ends`): коробка у грани утеплителя, кладка — дальше.
    """
    reach = door.max_side + p.num("door_gap_tol_mm")
    jamb_reach = max(reach, p.num("door_jamb_gap_ratio") * door.max_side)
    min_gap = p.num("min_gap_mm")
    pt = Point(door.center)
    near = sorted(
        (cons[int(j)].polygon.distance(pt), cons[int(j)].id, int(j))
        for j in tree.query(pt.buffer(reach))
    )
    center = np.asarray(door.center, dtype=np.float64)
    cos_split = math.cos(math.radians(p.num("split_angle_deg")))
    void_ends = _void_end_lines(door, p.num("door_void_reach_mm"))
    tried: list[tuple[FloatArr, FloatArr]] = []
    best: tuple[tuple[float, float], FloatArr, FloatArr, float, float, int, int] | None = None
    # линии поиска: ось ближайшего звена каждой стены рядом; у двери с гранью откоса — ещё и
    # остальные звенья в пределах досягаемости (стена-хозяин склеена с соседними в одну
    # конструкцию, ближайшее звено — перпендикулярная стена), но только для разрыва на откосе
    lines: list[tuple[tuple[float, float], Pt, bool]] = []
    for dist0, _, j in near:
        if dist0 > reach:
            continue
        unit = _axis_direction(cons[j], door.center)
        origin_pt = _axis_point(cons[j], door.center)
        if unit is not None and origin_pt is not None:
            lines.append((unit, origin_pt, True))
        if door.jambs or void_ends:
            lines += [(u, o, False) for u, o in _axis_lines(cons[j], center, reach)]
    lines.sort(key=lambda item: not item[2])
    for unit, origin_pt, primary in lines:
        d = np.asarray(unit, dtype=np.float64)
        origin = np.asarray(origin_pt, dtype=np.float64)
        nrm = np.array([-d[1], d[0]])
        if any(
            abs(float(d @ td)) > 0.996 and abs(float((origin - to) @ nrm)) < CLAIM_TOL_MM
            for td, to in tried
        ):
            continue
        tried.append((d, origin))
        s_c = float((center - origin) @ d)
        runs = _solid_runs(origin, d, s_c - 2 * reach, s_c + 2 * reach, cons, tree)
        for left, right in pairwise(runs):
            lo, hi = left[1], right[0]
            width = hi - lo
            q_a, q_b = origin + d * lo, origin + d * hi
            jamb = lo <= s_c <= hi and (
                _on_jamb(door, q_a, q_b) or _on_void_ends(void_ends, q_a, q_b, cos_split)
            )
            if not primary and not jamb:
                continue
            if width < min_gap or width > (jamb_reach if jamb else reach):
                continue
            dist = 0.0 if lo <= s_c <= hi else min(abs(s_c - lo), abs(s_c - hi))
            if dist > reach:
                continue
            if not jamb and not _span_near_door(
                door, origin + d * lo, origin + d * hi, p.num("door_gap_tol_mm")
            ):
                continue
            mid = origin + d * (lo + hi) / 2
            if any(
                _seg_dist(mid, np.asarray(a), np.asarray(b)) <= CLAIM_TOL_MM for a, b in claimed
            ):
                continue
            if best is None or (dist, width) < best[0]:
                best = ((dist, width), origin, d, lo, hi, left[3], right[2])
    if best is None:
        return None
    _, origin, d, lo, hi, left_owner, right_owner = best
    owners = sorted({left_owner, right_owner}, key=lambda i: cons[i].id)
    q_lo, q_hi = origin + d * lo, origin + d * hi
    sa = _section(cons[left_owner].polygon, q_lo, -d, d, cons[left_owner].thickness)
    sb = _section(cons[right_owner].polygon, q_hi, d, d, cons[right_owner].thickness)
    mid = origin + d * (lo + hi) / 2
    sections = None if sa is None or sb is None else (sa, sb)
    direction = unit_direction(float(d[0]), float(d[1]))
    host = _host(cons, owners, direction, (q_lo, q_hi), _round_pt(mid), cos_split)
    lintel, leaf_axis = _frame(
        cons,
        (left_owner, right_owner),
        (q_lo, q_hi),
        sections,
        direction,
        _round_pt(mid),
        host,
        cos_split,
        p,
    )
    return Opening(
        id=_opening_id("door", door.handle, door.center),
        kind="door",
        status="ok",
        host_id=host.id,
        adjacent_ids=[cons[i].id for i in owners],
        width=hi - lo,
        width_source="gap",
        thickness=host.thickness,
        block_name=door.block_name,
        handle=door.handle,
        center=door.center,
        direction=direction,
        axis_point=_round_pt(mid),
        sections=sections,
        span=(_round_pt(q_lo), _round_pt(q_hi)),
        lintel=lintel,
        leaf_axis=leaf_axis,
    )


def _door_without_gap(door: Door, cons: list[Construction], tree: STRtree, p: Params) -> Opening:
    """Разрыва рядом нет: проём без данных — ни перемычки, ни полотна."""
    reach = door.max_side + p.num("door_gap_tol_mm")
    pt = Point(door.center)
    near = sorted(
        (cons[int(j)].polygon.distance(pt), cons[int(j)].id, int(j))
        for j in tree.query(pt.buffer(reach))
    )
    host = cons[near[0][2]] if near and near[0][0] <= reach else None
    return Opening(
        id=_opening_id("door", door.handle, door.center),
        kind="door",
        status="no_data",
        host_id=host.id if host else None,
        adjacent_ids=[host.id] if host else [],
        width=door.max_side,
        width_source="block_bbox",
        thickness=host.thickness if host else None,
        block_name=door.block_name,
        handle=door.handle,
        center=door.center,
        direction=_axis_direction(host, door.center) if host else None,
    )


def _jamb_face_width(con: Construction, end: End) -> float | None:
    """Ширина грани торца у самого торца: цельный кусок полигона поперёк оси, ближайший к оси."""
    n = np.array([-end.direction[1], end.direction[0]], dtype=np.float64)
    c = end.point - end.direction * SECTION_DEPTHS_MM[0]
    line = LineString([c - n * SECTION_REACH_MM, c + n * SECTION_REACH_MM])
    pieces: list[tuple[float, float]] = []
    for g in shapely.get_parts(con.polygon.intersection(line)):
        if g.geom_type != "LineString" or g.length < MIN_GAP_MM:
            continue
        us = sorted(float((np.asarray(xy, dtype=np.float64) - end.point) @ n) for xy in g.coords)
        pieces.append((us[0], us[-1]))
    if not pieces:
        return None
    lo, hi = min(pieces, key=lambda r: 0.0 if r[0] <= 0 <= r[1] else min(abs(r[0]), abs(r[1])))
    return hi - lo


def _is_jamb_pair(cons: list[Construction], a: End, b: End) -> bool:
    """Торцы разрыва без двери — откосы стены, а не углы монолитной обстройки соседних шахт.

    Монолитный торец с гранью шире `SECTION_MERGED_RATIO` толщин — угол Г-образной обстройки шахты
    (стена поворачивает), и разрыв между двумя такими углами — коридор или ниша, а не проём в
    стене: перемычки в нём нет. Кладка не проверяется: перегородка с проёмом-порталом тоже
    упирается в угол соседней стены. Грань не нашлась — торец принимается.
    """
    for end in (a, b):
        con = cons[end.owner]
        if con.family != "monolith":
            continue
        width = _jamb_face_width(con, end)
        if width is not None and width > SECTION_MERGED_RATIO * con.thickness:
            return False
    return True


def _gap_openings(
    ends: list[End],
    cons: list[Construction],
    doors: list[Door],
    p: Params,
    claimed: list[Seg],
    tree: STRtree | None = None,
) -> list[Opening]:
    """Соосные разрывы одного номинала без двери: вероятно окно или портал.

    Разрыв, в котором между торцами лежит другая конструкция (`tree`), проёмом не считается.
    """
    cos_split = math.cos(math.radians(p.num("split_angle_deg")))
    max_gap = p.num("max_gap_mm")
    min_gap = p.num("min_gap_mm")
    best: dict[int, tuple[float, int]] = {}
    for i, a in enumerate(ends):
        nominal = cons[a.owner].thickness_nominal
        if nominal is None:
            continue
        for j, b in enumerate(ends):
            if i == j or cons[b.owner].thickness_nominal != nominal:
                continue
            gap = _coaxial(a, b, cons, cos_split)
            if gap is None or gap > max_gap or gap < min_gap:
                continue
            if i not in best or (gap, j) < best[i]:
                best[i] = (gap, j)
    out: list[Opening] = []
    for i, (gap, j) in sorted(best.items()):
        if i > j or best.get(j, (0.0, -1))[1] != i:
            continue
        a, b = ends[i], ends[j]
        if tree is not None and not (_clear(a, b, tree) and _strip_clear(a, b, cons, tree, p)):
            continue
        if not _is_jamb_pair(cons, a, b):
            continue
        mid = (a.point + b.point) / 2
        center = (float(mid[0]), float(mid[1]))
        covered = any(
            _seg_dist(np.asarray(d.center, dtype=np.float64), a.point, b.point)
            <= d.max_side / 2 + p.num("door_gap_tol_mm")
            for d in doors
        )
        if covered or any(
            _seg_dist(mid, np.asarray(c0), np.asarray(c1)) <= CLAIM_TOL_MM for c0, c1 in claimed
        ):
            continue
        owners = sorted({a.owner, b.owner}, key=lambda k: cons[k].id)
        sections = _sections(cons, a, b)
        direction = unit_direction(float(a.direction[0]), float(a.direction[1]))
        host = _host(cons, owners, direction, (a.point, b.point), center, cos_split)
        lintel, _ = _frame(
            cons,
            (a.owner, b.owner),
            (a.point, b.point),
            sections,
            direction,
            _round_pt(mid),
            host,
            cos_split,
            p,
        )
        out.append(
            Opening(
                id=_opening_id("gap", "", center),
                kind="gap",
                status="no_data",
                host_id=host.id,
                adjacent_ids=[cons[k].id for k in owners],
                width=gap,
                width_source="gap",
                thickness=host.thickness,
                block_name=None,
                handle=None,
                center=center,
                direction=direction,
                sections=sections,
                lintel=lintel,
                between_columns=tree is not None
                and _free_column(a.owner, cons, tree, p)
                and _free_column(b.owner, cons, tree, p),
            )
        )
    return out


def _strip_clear(a: End, b: End, cons: list[Construction], tree: STRtree, p: Params) -> bool:
    """Полоса между торцами на толщину стены свободна: стена по грани проёма — не проём.

    `_clear` смотрит только осевой отрезок; перегородка вдоль грани двух пилонов оси не задевает.
    Полоса — на меньшую из толщин владельцев торцов; сами владельцы не считаются.
    """
    v = b.point - a.point
    norm = float(np.hypot(*v))
    half = min(cons[a.owner].thickness, cons[b.owner].thickness) / 2 - CLEAR_SHRINK_MM
    if norm <= 2 * CLEAR_SHRINK_MM or half <= 0:
        return True
    u = v / norm
    n = np.array([-u[1], u[0]], dtype=np.float64) * half
    p0, p1 = a.point + u * CLEAR_SHRINK_MM, b.point - u * CLEAR_SHRINK_MM
    strip = Polygon([p0 - n, p1 - n, p1 + n, p0 + n])
    blocked = sum(
        float(cons[int(j)].polygon.intersection(strip).area)
        for j in tree.query(strip, predicate="intersects")
        if int(j) not in (a.owner, b.owner)
    )
    return blocked <= p.num("gap_strip_block_share") * float(strip.area)


def _free_column(i: int, cons: list[Construction], tree: STRtree, p: Params) -> bool:
    """Отдельно стоящая колонна: монолитная колонна, к которой не примыкает другой монолит.

    Примыкающая перегородка колонну стеной не делает (фасадная колонна с перегородкой между
    квартирами); простенок монолитной стены у проёма примыкает к монолиту и колонной не считается.
    """
    con = cons[i]
    if con.kind != "monolith_column":
        return False
    tol = p.num("end_contact_tol_mm")
    return all(
        int(j) == i
        or cons[int(j)].family != "monolith"
        or cons[int(j)].polygon.distance(con.polygon) > tol
        for j in tree.query(con.polygon.buffer(tol), predicate="intersects")
    )


def drop_column_gaps(openings: list[Opening]) -> list[Opening]:
    """Убирает разрывы между отдельно стоящими колоннами, не ставшие окнами по пролёту движка."""
    return [o for o in openings if not (o.kind == "gap" and o.between_columns)]


def _same_door(a: Door, b: Door) -> bool:
    """Два INSERT одной двери: центр и размеры bbox совпадают в пределах допуска."""
    return (
        math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) <= DOOR_DUP_TOL_MM
        and abs(a.width - b.width) <= DOOR_DUP_TOL_MM
        and abs(a.height - b.height) <= DOOR_DUP_TOL_MM
    )


def _dedupe_doors(doors: list[Door]) -> list[Door]:
    """Дубли INSERT (двери на двух слоях, повторная вставка) — одна дверь, первая по порядку."""
    kept: list[Door] = []
    for door in doors:
        if not any(_same_door(door, k) for k in kept):
            kept.append(door)
    return kept


def _bbox_gap(a: Door, b: Door) -> float | None:
    """Зазор между bbox двух блоков; блоки, вдавленные друг в друга по обеим осям, — None.

    Створки двустворчатой двери стоят вплотную: по одной оси смыкаются, по другой лежат рядом.
    Блоки с заметным перекрытием по обеим осям — разные двери в перпендикулярных стенах.
    """
    gx = abs(a.center[0] - b.center[0]) - (a.width + b.width) / 2
    gy = abs(a.center[1] - b.center[1]) - (a.height + b.height) / 2
    if gx < -DOOR_LEAF_TOUCH_MM and gy < -DOOR_LEAF_TOUCH_MM:
        return None
    return math.hypot(max(gx, 0.0), max(gy, 0.0))


def _merged_leaves(a: Door, b: Door) -> Door:
    """Две створки как одна дверь: bbox объединения, метка первой."""
    x0 = min(a.center[0] - a.width / 2, b.center[0] - b.width / 2)
    x1 = max(a.center[0] + a.width / 2, b.center[0] + b.width / 2)
    y0 = min(a.center[1] - a.height / 2, b.center[1] - b.height / 2)
    y1 = max(a.center[1] + a.height / 2, b.center[1] + b.height / 2)
    return Door(
        a.block_name,
        a.handle,
        ((x0 + x1) / 2, (y0 + y1) / 2),
        x1 - x0,
        y1 - y0,
        jambs=(*a.jambs, *b.jambs),
    )


def _leaf_pairs(doors: list[Door], pending: list[int]) -> list[tuple[int, int]]:
    """Пары соседних створок среди дверей без разрыва: блоки смыкаются, дверь входит в пару одна."""
    cands: list[tuple[float, int, int]] = []
    for n, i in enumerate(pending):
        for j in pending[n + 1 :]:
            gap = _bbox_gap(doors[i], doors[j])
            if gap is not None and gap <= DOOR_LEAF_TOUCH_MM:
                cands.append((gap, i, j))
    cands.sort()
    used: set[int] = set()
    out: list[tuple[int, int]] = []
    for _, i, j in cands:
        if i not in used and j not in used:
            used.update((i, j))
            out.append((i, j))
    return out


def build_openings(cons: list[Construction], doors: list[Door], p: Params) -> list[Opening]:
    """Проёмы дверей и разрывы без двери.

    Контур проёма из блока двери (`void_span`) — опорное свидетельство: разрыв, найденный по
    торцам или вдоль оси, принимается у такой двери, только если лежит на её контуре, иначе проём
    строится по самому контуру; чужой контур другая дверь занять не может.
    """
    doors = _dedupe_doors(doors)
    free = free_ends(cons, p)
    tree = STRtree([c.polygon for c in cons])
    every = free_ends(cons, p, touching=True)
    cos_split = math.cos(math.radians(p.num("split_angle_deg")))
    spans = [void_span(door, cons, tree, p) if cons else None for door in doors]
    found: list[Opening | None] = []
    claimed: list[Seg] = []

    def taken(k: int) -> list[Seg]:
        """Занятые разрывы для двери k: уже найденные и контуры проёмов других дверей."""
        return [*claimed, *(s.seg for j, s in enumerate(spans) if s is not None and j != k)]

    def confirmed(k: int, op: Opening | None) -> Opening | None:
        """Разрыв двери с контуром проёма принимается, только если лежит на этом контуре."""
        span = spans[k]
        if op is not None and span is not None and not _agrees(op, span, cos_split):
            return None
        return op

    for k, door in enumerate(doors):
        op = confirmed(k, _door_by_ends(door, free, cons, p, None, taken(k))) or confirmed(
            k, _door_by_ends(door, every, cons, p, tree, taken(k))
        )
        if op is not None and op.span is not None:
            claimed.append(op.span)
        found.append(op)
    ready: dict[int, Opening] = {}
    pending: list[int] = []
    for k, (door, op) in enumerate(zip(doors, found, strict=True)):
        if op is None:
            op = confirmed(k, _search_gap(door, cons, tree, p, taken(k)))
            span = spans[k]
            if op is None and span is not None and not _taken(span.a, span.b, claimed):
                op = _void_opening(door, span, cons, cos_split)
            if op is None:
                pending.append(k)
                continue
            if op.span is not None:
                claimed.append(op.span)
        ready[k] = op
    # двустворчатая дверь из двух INSERT: ни одна створка в одиночку разрыва не нашла
    for i, j in _leaf_pairs(doors, pending):
        both = _merged_leaves(doors[i], doors[j])
        op = (
            _door_by_ends(both, free, cons, p, None, claimed)
            or _door_by_ends(both, every, cons, p, tree, claimed)
            or _search_gap(both, cons, tree, p, claimed)
        )
        if op is not None and op.span is not None:
            claimed.append(op.span)
            ready[i] = op
            pending.remove(i)
            pending.remove(j)
    for k in pending:
        # последняя попытка перед отказом: контур проёма с широким прижатием
        # (простенок у косяка не обведён, торец стены дальше обычного допуска)
        relaxed = void_span(doors[k], cons, tree, p, VOID_RELAXED_CONTACT_MM)
        if relaxed is not None and not _taken(relaxed.a, relaxed.b, claimed):
            ready[k] = _void_opening(doors[k], relaxed, cons, cos_split)
            claimed.append(relaxed.seg)
            continue
        ready[k] = _door_without_gap(doors[k], cons, tree, p)
    openings = [ready[k] for k in sorted(ready)]
    openings += _gap_openings(free, cons, doors, p, claimed, tree)
    openings.sort(key=lambda o: (o.kind, o.center[1], o.center[0], o.id))
    return _unique(openings)


def _window_frame(bay: WindowBay) -> tuple[Pt, tuple[float, float], float, float] | None:
    """Прямоугольник пролёта: центр, направление вдоль стены, длина вдоль и толщина поперёк.

    Вдоль стены — сторона, длина которой ближе к length_mm из XDATA; без length_mm — длинная.
    """
    rect = bay.rect.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return None
    pts = list(rect.exterior.coords)[:4]
    sides = [
        (math.hypot(b[0] - a[0], b[1] - a[1]), (b[0] - a[0], b[1] - a[1]))
        for a, b in zip(pts, pts[1:] + pts[:1], strict=True)
    ]
    first, second = sides[0], sides[1]
    if bay.length_mm is None:
        along, across = (first, second) if first[0] >= second[0] else (second, first)
    else:
        target = bay.length_mm
        along, across = (
            (first, second)
            if abs(first[0] - target) <= abs(second[0] - target)
            else (second, first)
        )
    direction = unit_direction(along[1][0], along[1][1])
    if direction is None:
        return None
    c = rect.centroid
    return (float(c.x), float(c.y)), direction, along[0], across[0]


def _bay_ring(center: Pt, direction: tuple[float, float], length: float, depth: float) -> list[Pt]:
    """Прямоугольник пролёта (4 точки против часовой, стороны параллельны проёму), как перемычка."""
    ring = lintel_shell(center, direction, length, depth)
    return [] if ring is None else [(round(x, 3), round(y, 3)) for x, y in ring]


def _window_host(
    rect: Polygon,
    direction: tuple[float, float],
    cons: list[Construction],
    tree: STRtree,
    cos_split: float,
) -> Construction | None:
    """Хозяин окна без разрыва: конструкция, в которую попадает прямоугольник пролёта.

    Касание торцами опор считается попаданием (допуск `CLAIM_TOL_MM`); соосная стена важнее
    перпендикулярной, среди равных — с большей площадью захода, затем первая по id.
    """
    zone = rect.buffer(CLAIM_TOL_MM)
    centre = (float(rect.centroid.x), float(rect.centroid.y))
    best: tuple[int, float, str] | None = None
    found: Construction | None = None
    for j in tree.query(zone):
        con = cons[int(j)]
        area = float(con.polygon.intersection(zone).area)
        if area <= LINTEL_OVERLAP_TOL_MM2:
            continue
        axis = _axis_direction(con, centre)
        coaxial = (
            axis is not None and abs(axis[0] * direction[0] + axis[1] * direction[1]) >= cos_split
        )
        key = (0 if coaxial else 1, -area, con.id)
        if best is None or key < best:
            best, found = key, con
    return found


def _gap_overlap(
    gap: Opening,
    center: Pt,
    direction: tuple[float, float],
    length: float,
    depth: float,
    cos_split: float,
) -> float:
    """Доля пролёта, перекрытая разрывом вдоль оси стены; разрыв не вдоль пролёта — 0."""
    if gap.direction is None or length <= 0:
        return 0.0
    if abs(gap.direction[0] * direction[0] + gap.direction[1] * direction[1]) < cos_split:
        return 0.0
    dx, dy = gap.center[0] - center[0], gap.center[1] - center[1]
    s = dx * direction[0] + dy * direction[1]
    u = abs(-dx * direction[1] + dy * direction[0])
    if u > (depth + (gap.thickness or depth)) / 2:
        return 0.0
    half = gap.width / 2
    return max(0.0, min(s + half, length / 2) - max(s - half, -length / 2)) / length


def _door_interval(
    door: Opening,
    center: Pt,
    direction: tuple[float, float],
    depth: float,
    cos_split: float,
) -> tuple[float, float] | None:
    """Участок пролёта вдоль его оси, занятый дверью, в координатах от центра пролёта.

    Дверь стоит в пролёте, если она соосна ему (направление и поперечное смещение не больше
    полутолщины, как у разрыва) и перекрывает пролёт вдоль оси не меньше чем на половину своей
    ширины. Дверь без направления или без ширины в пролёте не стоит.
    """
    if door.direction is None or door.width <= 0:
        return None
    if abs(door.direction[0] * direction[0] + door.direction[1] * direction[1]) < cos_split:
        return None
    point = door.axis_point or door.center
    dx, dy = point[0] - center[0], point[1] - center[1]
    s = dx * direction[0] + dy * direction[1]
    u = abs(-dx * direction[1] + dy * direction[0])
    if u > (depth + (door.thickness or depth)) / 2:
        return None
    return s - door.width / 2, s + door.width / 2


def _bay_rest(length: float, doors: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Остатки пролёта [-length/2, length/2] после вычитания участков дверей, слева направо."""
    rest: list[tuple[float, float]] = []
    cursor = -length / 2
    for lo, hi in sorted(doors):
        if lo > cursor:
            rest.append((cursor, min(lo, length / 2)))
        cursor = max(cursor, hi)
    if cursor < length / 2:
        rest.append((cursor, length / 2))
    return [(a, b) for a, b in rest if b - a > 0]


def apply_windows(
    cons: list[Construction], openings: list[Opening], windows: list[WindowBay], p: Params
) -> tuple[list[Opening], list[Issue]]:
    """Окна из слоя окон: разрыв, перекрывающий пролёт не меньше чем наполовину, становится окном.

    Пролёт без такого разрыва — окно `no_data`: ширина — длина пролёта, перемычка — прямоугольник
    пролёта, хозяин — конструкция под ним; хозяина нет — пролёт пропущен с предупреждением.
    Дверь, стоящая в таком пролёте (`_door_interval`), вычитается из него: окно строится по
    наибольшему остатку не короче `WINDOW_MIN_REST_MM`, иначе окна нет; в обоих случаях —
    предупреждение `window_bay_door_overlap`. Двери и другие разрывы не меняются.
    """
    if not windows:
        return openings, []
    cos_split = math.cos(math.radians(p.num("split_angle_deg")))
    tree = STRtree([c.polygon for c in cons])
    taken: set[int] = set()
    issues: list[Issue] = []
    added: list[Opening] = []
    for bay in windows:
        frame = _window_frame(bay)
        if frame is None:
            issues.append(
                Issue("window_bay_invalid", f"пролёт окна {bay.bay_id}: прямоугольник вырожден")
            )
            continue
        center, direction, length, depth = frame
        if length > p.num("window_max_length_mm") or depth > p.num("window_max_depth_mm"):
            # «окно» во весь проезд (9,6 x 16 м) или на глубину лестничного узла (2,4 x 7,6 м) —
            # сбой пролёта движка: перемычка по нему вышла бы в десятки м², а настоящий разрыв
            # стены рядом стал бы «окном»; пролёт не участвует, разрыв остаётся разрывом
            issues.append(
                Issue(
                    "window_bay_oversize",
                    f"пролёт окна {bay.bay_id}: длина {length:.0f} мм, глубина {depth:.0f} мм — "
                    f"больше предела ({p.num('window_max_length_mm'):.0f} x "
                    f"{p.num('window_max_depth_mm'):.0f} мм), окно пропущено",
                )
            )
            continue
        best: tuple[float, int] | None = None
        for k, op in enumerate(openings):
            if op.kind != "gap" or k in taken:
                continue
            share = _gap_overlap(op, center, direction, length, depth, cos_split)
            if share >= WINDOW_GAP_OVERLAP and (best is None or share > best[0]):
                best = (share, k)
        wid = _opening_id("window", bay.bay_id, center)
        if best is not None:
            taken.add(best[1])
            op = openings[best[1]]
            op.id, op.kind, op.status, op.handle, op.bay_id = (
                wid,
                "window",
                "ok",
                bay.handle,
                bay.bay_id,
            )
            continue
        width, wcenter, wrect = length, center, bay.rect
        covered = [
            (op.id, span)
            for op in openings
            if op.kind == "door"
            and (span := _door_interval(op, center, direction, depth, cos_split)) is not None
            and min(span[1], length / 2) - max(span[0], -length / 2) >= op.width / 2
        ]
        if covered:
            rest = _bay_rest(length, [span for _, span in covered])
            lo, hi = max(rest, key=lambda r: r[1] - r[0], default=(0.0, 0.0))
            left = hi - lo
            ids = ", ".join(sorted(door_id for door_id, _ in covered))
            issues.append(
                Issue(
                    "window_bay_door_overlap",
                    f"пролёт окна {bay.bay_id}: в пролёте дверь {ids}, длина пролёта "
                    f"{length:.0f} мм, остаток для окна {left:.0f} мм"
                    + ("" if left >= WINDOW_MIN_REST_MM else ", окно не построено"),
                )
            )
            if left < WINDOW_MIN_REST_MM:
                continue
            mid = (lo + hi) / 2
            width = left
            wcenter = (center[0] + direction[0] * mid, center[1] + direction[1] * mid)
            ring = _bay_ring(wcenter, direction, width, depth)
            if ring:
                wrect = Polygon(ring)
        host = _window_host(wrect, direction, cons, tree, cos_split)
        if host is None:
            issues.append(
                Issue(
                    "window_bay_without_host",
                    f"пролёт окна {bay.bay_id}: конструкция-хозяин не найдена, окно пропущено",
                )
            )
            continue
        if (
            depth > p.num("window_deep_bay_mm")
            and host.polygon.intersection(wrect).area <= LINTEL_OVERLAP_TOL_MM2
        ):
            # глубокий пролёт (опоры 1–2 м) без разрыва лишь касается стены: перемычка легла бы на
            # сплошную стену рядом — обрыв плана у рамки вида (стр. 56 АР1.1, 9400 x 1178) или
            # лоджия, окно которой разрывом не подтверждено; окно не строится
            issues.append(
                Issue(
                    "window_bay_without_host",
                    f"пролёт окна {bay.bay_id}: глубина {depth:.0f} мм, разрыва нет, стена рядом "
                    "пролёт не пересекает — окно не построено",
                )
            )
            continue
        lintel_center = wcenter
        if depth > SECTION_MERGED_RATIO * host.thickness:
            # перемычка не глубже стены-хозяина и лежит на ней: центр — на оси хозяина в пределах
            # пролёта (пролёт 1500 x 700 над стеной 200 — по стене, а не в середине пролёта)
            lintel_center = _onto_axis(host, wcenter, direction, depth / 2)
            depth = host.thickness
        added.append(
            Opening(
                id=wid,
                kind="window",
                status="no_data",
                host_id=host.id,
                adjacent_ids=[host.id],
                width=width,
                width_source="window_bay",
                thickness=host.thickness,
                block_name=None,
                handle=bay.handle,
                center=_round_pt(np.asarray(wcenter, dtype=np.float64)),
                direction=direction,
                axis_point=_round_pt(np.asarray(lintel_center, dtype=np.float64)),
                lintel=_bay_ring(lintel_center, direction, width, depth),
                bay_id=bay.bay_id,
            )
        )
    result = [*openings, *added]
    result.sort(key=lambda o: (o.kind, o.center[1], o.center[0], o.id))
    return _unique(result), issues


def lintel_issues(openings: list[Opening], p: Params) -> list[Issue]:
    """Предупреждение `lintel_short`: перемычка двери или разрыва короче проёма по оси.

    Допуск — `lintel_short_tol_mm`. Перемычка укорачивается, когда подрезка по толщине невозможна
    (`lintel_min_depth_ratio`) и соседняя конструкция заходит на перемычку по оси.
    """
    tol = p.num("lintel_short_tol_mm")
    out: list[Issue] = []
    for o in openings:
        if o.kind not in ("door", "gap") or o.lintel is None or o.direction is None:
            continue
        dx, dy = o.direction
        along = [x * dx + y * dy for x, y in o.lintel]
        short = o.width - (max(along) - min(along))
        if short > tol:
            out.append(
                Issue(
                    "lintel_short",
                    f"проём {o.id}: перемычка короче проёма на {short:.0f} мм "
                    f"(ширина проёма {o.width:.0f} мм): соседняя конструкция заходит на перемычку",
                )
            )
    return out


def lintel_material(adjacent_ids: list[str], kinds: dict[str, str]) -> str | None:
    """Материал перемычки: все соседние стены монолитные — monolith, иначе вид первой немонолитной.

    Вокруг монолита перемычка монолитная; у перегородки — из того же материала (masonry,
    frame_partition). Нет соседей — None.
    """
    first_other: str | None = None
    for cid in adjacent_ids:
        kind = kinds.get(cid)
        if kind is None:
            continue
        if not kind.startswith("monolith") and first_other is None:
            first_other = kind
    if first_other is not None:
        return first_other
    return "monolith" if any(cid in kinds for cid in adjacent_ids) else None
