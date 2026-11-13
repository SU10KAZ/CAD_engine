"""Фасад: простенки и участки остекления вдоль контура здания, приборы отопления под окнами.

Контур здания разворачивается в одну ось s (мм вдоль контура). На каждом шаге по внутренней
нормали меряется глубина сплошного материала в полосе фасада: заливки стен PDF и штриховки
монолита, кладки и утеплителя DXF вида. Глубже порога — простенок, иначе — остекление.

Приборы (v16, правила тендера 342 «ЖК Знаки», навык raschet-otopleniya, ar_hatch.md):
прибор — отрезок вдоль окна на линии приборов (контур, сдвинутый внутрь на полосу фасада и
отступ прибора), по центру окна; длина = проём − heat_device_margin_mm, вниз до шага
heat_device_step_mm (прибор на 50–150 мм короче проёма), от heat_device_min_mm до
heat_device_max_mm (длиннее — несколько с зазором heat_device_gap_mm). Окна одной стены
через импост или простенок до heat_merge_pier_max_mm (оба куска не короче heat_merge_piece_min_mm)
— один прибор (СП 60.13330.2020 п. 6.4.6). Окно короче glazing_min_mm получает прибор, только
если в помещении нет окна длиннее: под самым большим окном, не короче heat_device_min_mm.
Сплошное остекление без простенков — одно окно на всю стену. Остекления нет вовсе — прибор по
самой длинной наружной стене на её длину по тому же правилу (допущение, замечание).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import LineString, Polygon
from shapely.ops import substring

from cad_mep.glazing import GlassArc, fit_circle, turn_deg
from cad_mep.params import Params
from cad_mep.raster import BoolArr, label
from cad_mep.rooms import Model

IdxArr = NDArray[np.int64]
Pt = tuple[float, float]


@dataclass(frozen=True)
class Profile:
    ds: float  # длина шага вдоль контура, мм
    solid: BoolArr  # шаг контура занят простенком
    # точки линии приборов по шагам контура (контур, сдвинутый внутрь на полосу фасада и отступ
    # прибора), мм; пусто — линия не строилась
    line: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2)))
    # между шагом i и i+1 линия приборов поворачивает круче heat_corner_split_deg: угол здания,
    # прибор через него не идёт (на плавном скруглении поворот по шагам мал)
    corner: BoolArr = field(default_factory=lambda: np.zeros(0, dtype=np.bool_))
    # дуги остекления по векторам PDF (glazing.read_arcs): радиусный прибор концентричен окну
    arcs: tuple[GlassArc, ...] = ()


@dataclass(frozen=True)
class Run:
    """Участок наружной стены помещения: связная полоса клеток на линии приборов."""

    ys: IdxArr
    xs: IdxArr
    rel: IdxArr  # шаг контура каждой клетки, считая от начала участка
    start: int  # шаг контура, с которого участок начинается
    count: int  # длина участка в шагах контура
    solid: BoolArr  # простенки на шагах участка

    def length(self, ds: float) -> float:
        return self.count * ds


@dataclass(frozen=True)
class Spot:
    """Прибор: ось на линии приборов, длина и окно, под которым он стоит."""

    xy: Pt  # узел подключения: клетка линии приборов у середины прибора (как в v15)
    span_mm: float  # длина окна (или стены), приходящаяся на прибор
    assumed: bool  # окна не найдены: прибор по стене, длина по нагрузке
    axis: tuple[Pt, ...] = ()  # ось прибора (ломаная по линии приборов: на скруглении — дуга)
    length_mm: float = 0.0  # длина прибора по оси


def _true_runs(flags: BoolArr) -> list[tuple[int, int]]:
    """Отрезки подряд идущих True: (начало, длина)."""
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _drop_narrow(solid: BoolArr, min_bins: int) -> BoolArr:
    """Сплошные участки уже min_bins — импосты, а не простенки (контур замкнут)."""
    if not solid.any() or solid.all():
        return solid
    shift = int(np.argmin(solid))  # начинаем с остекления: ни один участок не разорван краем
    rolled = np.roll(solid, -shift)
    for a, ln in _true_runs(rolled):
        if ln < min_bins:
            rolled[a : a + ln] = False
    out: BoolArr = np.roll(rolled, shift)
    return out


def build_profile(m: Model, solid: BoolArr, params: Params) -> Profile:
    """Простенки вдоль контура здания: глубина сплошного материала в полосе фасада."""
    ext = m.hull.exterior
    step = m.gr.step
    n = max(int(ext.length // step), 1)
    ds = ext.length / n
    s = (np.arange(n) + 0.5) * ds
    here = shapely.get_coordinates(shapely.line_interpolate_point(ext, s))
    ahead = shapely.get_coordinates(shapely.line_interpolate_point(ext, (s + 1.0) % ext.length))
    tangent = ahead - here
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-9)[:, None]
    sign = 1.0 if ext.is_ccw else -1.0  # внутренняя нормаль — слева при обходе против часовой
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) * sign
    band = params.num("facade_band_mm") + params.num("device_offset_mm")
    depth = np.zeros(n)
    for d in np.arange(step / 2, band, step):
        q = here + normal * d
        ix = np.clip((q[:, 0] // step).astype(np.int64), 0, m.gr.nx - 1)
        iy = np.clip((q[:, 1] // step).astype(np.int64), 0, m.gr.ny - 1)
        depth += solid[iy, ix] * step
    piers = depth >= params.num("pier_min_depth_mm")
    line, corner = _device_line(m, here + normal * band, band, params)
    return Profile(
        ds, _drop_narrow(piers, math.ceil(params.num("pier_min_width_mm") / ds)), line, corner
    )


def _device_line(
    m: Model, raw: NDArray[np.float64], band: float, params: Params
) -> tuple[NDArray[np.float64], BoolArr]:
    """Линия приборов: точки шагов, спроецированные на внутренний отступ контура, и углы.

    Сдвиг каждой точки контура по своей нормали на вершинах контура даёт зубцы; проекция на
    контур, отступленный внутрь на ту же величину, — гладкая линия. Угол — поворот направления
    отступа между соседними шагами круче heat_corner_split_deg.
    """
    n = len(raw)
    no_corner: BoolArr = np.zeros(n, dtype=np.bool_)
    inner = m.hull.buffer(-band, join_style="mitre")
    if not isinstance(inner, Polygon) or inner.is_empty:
        return raw, no_corner
    ring = inner.exterior
    at = np.asarray(shapely.line_locate_point(ring, shapely.points(raw)), dtype=np.float64)
    pts = shapely.get_coordinates(shapely.line_interpolate_point(ring, at))
    ahead = shapely.get_coordinates(shapely.line_interpolate_point(ring, (at + 1.0) % ring.length))
    tang = ahead - pts
    ang = np.arctan2(tang[:, 1], tang[:, 0])
    turn = np.abs((np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi)
    corner: BoolArr = turn > math.radians(params.num("heat_corner_split_deg"))
    line: NDArray[np.float64] = pts
    return line, corner


def comp_runs(m: Model, prof: Profile, cid: int, params: Params) -> list[Run]:
    """Участки наружной стены помещения — связные полосы клеток на линии приборов."""
    comp = m.comps[cid]
    step = m.gr.step
    band0 = params.num("facade_band_mm") + params.num("device_offset_mm")
    x0, y0 = int(comp.bbox[0] // step), int(comp.bbox[1] // step)
    x1, y1 = int(comp.bbox[2] // step) + 1, int(comp.bbox[3] // step) + 1
    ring = (m.lab[y0:y1, x0:x1] == cid) & (np.abs(m.edist[y0:y1, x0:x1] - band0) <= step)
    parts, count = label(ring, diagonal=True)
    n = len(prof.solid)
    min_cells = params.count("device_ring_min_cells")
    runs: list[Run] = []
    for k in range(1, count + 1):
        ys, xs = np.nonzero(parts == k)
        if len(ys) < min_cells:
            continue
        ys, xs = ys + y0, xs + x0
        pts = shapely.points(np.c_[(xs + 0.5) * step, (ys + 0.5) * step])
        along = np.asarray(shapely.line_locate_point(m.hull.exterior, pts), dtype=np.float64)
        bins: IdxArr = (along // prof.ds).astype(np.int64) % n
        used = np.unique(bins)
        # участок не замыкает контур: начинается сразу за самым длинным пустым промежутком
        gaps = np.diff(np.concatenate((used, [used[0] + n])))
        start = int(used[(int(np.argmax(gaps)) + 1) % len(used)])
        rel: IdxArr = (bins - start) % n
        # на остром углу здания полоса огибает угол, а шаги контура пропускаются: это две стены,
        # граница между ними — середина пропуска (угловой простенок достаётся обеим)
        steps = np.unique(rel)
        cuts = [
            (int(steps[c]) + int(steps[c + 1])) // 2
            for c in np.flatnonzero(np.diff(steps) * prof.ds > band0)
        ]
        lows = [0, *(c + 1 for c in cuts)]
        highs = [*cuts, int(steps[-1])]
        for lo, hi in zip(lows, highs, strict=True):
            part = (rel >= lo) & (rel <= hi)
            if int(part.sum()) < min_cells:
                continue
            solid = prof.solid[(start + lo + np.arange(hi - lo + 1)) % n]
            runs.append(
                Run(ys[part], xs[part], rel[part] - lo, (start + lo) % n, hi - lo + 1, solid)
            )
    runs.sort(key=lambda r: r.start)
    return runs


def _spot(m: Model, run: Run, at: float, band0: float) -> Pt:
    """Клетка участка, ближайшая к шагу at (вдоль контура), затем — к линии приборов."""
    along = np.abs(run.rel + 0.5 - at)
    off = np.abs(m.edist[run.ys, run.xs] - band0)
    k = int(np.lexsort((run.xs, run.ys, off, along))[0])
    return m.gr.xy(int(run.ys[k]), int(run.xs[k]))


@dataclass(frozen=True)
class _Window:
    run: Run
    a: int  # первый шаг окна на участке
    ln: int  # длина окна в шагах


def windows(run: Run, prof: Profile, params: Params) -> list[tuple[int, int]]:
    """Окна участка (начало, длина в шагах): остекление между простенками, слитое через узкие.

    Соседние куски остекления сливаются, если простенок между ними не длиннее
    heat_merge_pier_max_mm и оба куска не короче heat_merge_piece_min_mm. Простенков на участке
    нет — весь участок одно окно (сплошное остекление). Окно, огибающее угол здания, режется на
    углу: у каждой стены свой прибор.
    """
    return [w for a, ln in _merged(run, prof.ds, params) for w in _split_corners(run, prof, a, ln)]


def _split_corners(run: Run, prof: Profile, a: int, ln: int) -> list[tuple[int, int]]:
    n = len(prof.corner)
    if n != len(prof.solid):
        return [(a, ln)]
    out: list[tuple[int, int]] = []
    lo = a
    for k in range(a, a + ln - 1):
        if prof.corner[(run.start + k) % n]:
            out.append((lo, k + 1 - lo))
            lo = k + 1
    out.append((lo, a + ln - lo))
    return [(x, w) for x, w in out if w > 0]


def _merged(run: Run, ds: float, params: Params) -> list[tuple[int, int]]:
    if not run.solid.any():
        return [(0, run.count)]
    gap_max = params.num("heat_merge_pier_max_mm")
    piece_min = params.num("heat_merge_piece_min_mm")
    out: list[tuple[int, int]] = []
    last_piece = 0
    for a, ln in _true_runs(~run.solid):
        if out:
            pa, pln = out[-1]
            gap = (a - pa - pln) * ds
            if gap <= gap_max and last_piece * ds >= piece_min and ln * ds >= piece_min:
                out[-1] = (pa, a + ln - pa)
                last_piece = ln
                continue
        out.append((a, ln))
        last_piece = ln
    return out


def device_lengths(opening_mm: float, params: Params) -> list[float]:
    """Длины приборов под проёмом: проём − запас вниз до шага, в пределах [мин, макс]."""
    margin = params.num("heat_device_margin_mm")
    step = params.num("heat_device_step_mm")
    lmin = params.num("heat_device_min_mm")
    lmax = params.num("heat_device_max_mm")
    gap = params.num("heat_device_gap_mm")
    total = max(math.floor((opening_mm - margin) / step) * step, lmin)
    n = max(1, math.ceil((total + gap) / (lmax + gap)))
    each = max(math.floor((total - (n - 1) * gap) / n / step) * step, lmin)
    return [float(each)] * n


def _run_line(prof: Profile, run: Run) -> tuple[LineString | None, NDArray[np.float64]]:
    """Линия приборов вдоль участка и накопленная длина по шагам (начало каждого шага), мм."""
    n = len(prof.solid)
    if len(prof.line) != n or run.count < 2:
        return None, np.zeros(0)
    pts = prof.line[(run.start + np.arange(run.count)) % n]
    seg = np.hypot(*(np.diff(pts, axis=0).T))
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    return LineString(pts), cum


def _axes(
    line: LineString,
    cum: NDArray[np.float64],
    a: int,
    ln: int,
    lengths: list[float],
    gap: float,
    arc_turn_deg: float = 1e9,
    arcs: tuple[GlassArc, ...] = (),
    from_glass: float = 0.0,
    match_mm: float = 0.0,
) -> list[tuple[tuple[Pt, ...], float]]:
    """Оси приборов по центру окна [a, a+ln) на линии участка: (ломаная, длина)."""
    last = len(cum) - 1
    t0 = float(cum[min(a, last)])
    t1 = float(cum[min(a + ln - 1, last)])
    total = sum(lengths) + gap * (len(lengths) - 1)
    lo = max((t0 + t1) / 2 - total / 2, 0.0)
    hi = min(lo + total, float(line.length))
    lo = max(hi - total, 0.0)
    out: list[tuple[tuple[Pt, ...], float]] = []
    t = lo
    for length in lengths:
        part = substring(line, t, min(t + length, hi))
        t += length + gap
        if not isinstance(part, LineString) or part.length <= 0:
            continue
        arc = _arc(part, arc_turn_deg, arcs, from_glass, match_mm)
        if arc is not None:
            out.append(arc)
            continue
        simple = part.simplify(5.0)
        geom = simple if isinstance(simple, LineString) else part
        out.append((tuple((float(x), float(y)) for x, y in geom.coords), length))
    return out


def _window_arc(
    pts: NDArray[np.float64], arcs: tuple[GlassArc, ...], match_mm: float
) -> GlassArc | None:
    """Дуга окна для прибора: окружность снаружи его оси (зазор 0…match_mm, почти постоянный)
    и перекрывающая его по углу; из нескольких (стекло, рама, край плиты) — ближайшая к прибору."""
    best: tuple[float, GlassArc] | None = None
    for a in arcs:
        d = np.hypot(pts[:, 0] - a.cx, pts[:, 1] - a.cy)
        gap = a.r - float(np.median(d))
        if not 0.0 < gap <= match_mm or float(d.max() - d.min()) > 100.0:
            continue
        ang = np.arctan2(pts[:, 1] - a.cy, pts[:, 0] - a.cx)
        if not all(
            a.covers(float(t), math.radians(10)) for t in (ang[0], ang[len(ang) // 2], ang[-1])
        ):
            continue
        if best is None or gap < best[0]:
            best = (gap, a)
    return best[1] if best is not None else None


def _arc(
    part: LineString,
    min_turn_deg: float,
    arcs: tuple[GlassArc, ...] = (),
    from_glass: float = 0.0,
    match_mm: float = 0.0,
) -> tuple[tuple[Pt, ...], float] | None:
    """Радиусный прибор: ось — дуга, концентричная окну.

    Если ось на линии приборов поворачивает суммарно больше min_turn_deg (скругление фасада),
    ищется дуга остекления окна (glazing): тот же центр, радиус окна минус from_glass, угловой
    охват — от проекции начала оси до проекции конца. Дуги окна нет — окружность подгоняется по
    самой линии приборов (она идёт по хордам контура, радиус приближённый).
    """
    if part.length < 1.0:
        return None
    k = max(int(part.length // 50), 4)
    pts = np.array(
        [(q.x, q.y) for q in (part.interpolate(i / k, normalized=True) for i in range(k + 1))]
    )
    if turn_deg(pts) < min_turn_deg:
        return None
    window = _window_arc(pts, arcs, match_mm)
    if window is not None:
        cx, cy, r = window.cx, window.cy, window.r - from_glass
    else:
        cx, cy, r, _ = fit_circle(pts)
    if not 500.0 <= r <= 50000.0:
        return None
    x, y = pts[:, 0], pts[:, 1]
    t0 = math.atan2(y[0] - cy, x[0] - cx)
    t1 = math.atan2(y[-1] - cy, x[-1] - cx)
    mid = math.atan2(y[k // 2] - cy, x[k // 2] - cx)
    sweep = (t1 - t0 + math.pi) % (2 * math.pi) - math.pi
    if abs((mid - t0 + math.pi) % (2 * math.pi) - math.pi) > abs(sweep):
        sweep = sweep - math.copysign(2 * math.pi, sweep)
    n = max(int(abs(sweep) * r // 100), 2)
    axis = tuple(
        (cx + r * math.cos(t0 + sweep * i / n), cy + r * math.sin(t0 + sweep * i / n))
        for i in range(n + 1)
    )
    return axis, abs(sweep) * r


def place(m: Model, prof: Profile, runs: list[Run], params: Params) -> list[Spot]:
    """Приборы помещения под окнами (правила — в шапке модуля)."""
    ds = prof.ds
    glaz_min = params.num("glazing_min_mm")
    small_min = params.num("heat_small_window_min_mm")
    gap = params.num("heat_device_gap_mm")
    band0 = params.num("facade_band_mm") + params.num("device_offset_mm")
    found: list[_Window] = [_Window(r, a, ln) for r in runs for a, ln in windows(r, prof, params)]
    arc_args = (
        params.num("heat_arc_min_turn_deg"),
        prof.arcs,
        params.num("heat_arc_axis_from_glass_mm"),
        params.num("glass_arc_match_mm"),
    )
    big = [w for w in found if w.ln * ds >= glaz_min]
    picked: list[tuple[_Window, list[float]]] = [
        (w, device_lengths(w.ln * ds, params)) for w in big
    ]
    if not picked:
        small = [w for w in found if w.ln * ds >= small_min and w.run.solid.any()]
        if small:  # единственное узкое окно: прибор не короче минимального под самым большим
            w = max(small, key=lambda w: (w.ln, -w.run.start, -w.a))
            picked = [(w, [params.num("heat_device_min_mm")])]
    spots: list[Spot] = []
    for w, lengths in picked:
        line, cum = _run_line(prof, w.run)
        if line is None:
            spots.append(Spot(_spot(m, w.run, w.a + w.ln / 2, band0), w.ln * ds, False))
            continue
        n = len(lengths)
        axes = _axes(line, cum, w.a, w.ln, lengths, gap, *arc_args)
        for k, (axis, length) in enumerate(axes):
            xy = _spot(m, w.run, w.a + w.ln * (k + 0.5) / n, band0)
            spots.append(Spot(xy, w.ln * ds / n, False, axis, length))
    if not spots and runs:
        longest = max(runs, key=lambda r: (r.count, -r.start))
        if longest.length(ds) >= glaz_min:
            sizes = device_lengths(longest.length(ds), params)  # прибор по всей стене
            line, cum = _run_line(prof, longest)
            if line is None:
                xy = _spot(m, longest, longest.count / 2, band0)
                spots = [Spot(xy, longest.length(ds), True)]
            else:
                n = len(sizes)
                axes = _axes(line, cum, 0, longest.count, sizes, gap, *arc_args)
                for k, (axis, ln_mm) in enumerate(axes):
                    xy = _spot(m, longest, longest.count * (k + 0.5) / n, band0)
                    spots.append(Spot(xy, longest.length(ds), True, axis, ln_mm))
    return spots


def facade_length(prof: Profile, runs: list[Run]) -> float:
    return float(sum(r.length(prof.ds) for r in runs))
