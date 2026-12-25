"""Капители плиты: рамка из тонких штрихов вокруг подписи «h=NNNмм».

Рамка читается из родного растра тайлов (или из векторных штрихов), подпись и размеры —
из текста и вектора PDF. Капитель принимается, когда рамка замкнута вокруг подписи или конца
её выноски и обе стороны сошлись с размерными цепочками; иначе запись остаётся спорной с
причиной. h — полная толщина, добавка объёма считается только при прочитанной толщине плиты.
Плиту, проёмы и вертикали модуль не меняет.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import pymupdf
from shapely.errors import ShapelyError
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.plan_evidence import THICKNESS

# Штрихи рамки, pt бумаги: обычно 5,7 через 2,9 (замер пяти листов, растр и вектор), на листе
# 1:200 встретилась и линия 14,2 через 1,4. Крайние штрихи у углов Revit растягивает или
# укорачивает, наложение двух линий удлиняет штрих в середине. Устойчива только пауза,
# поэтому линия — ряд тонких отрезков с одинаковой паузой.
_RUN_MAX_PT = 16.5
_GAP_PT = (.9, 4.2)
# Паузы одной линии равны с точностью растра.
_GAP_TOL_PT = .6
# Штрих длиннее паузы во столько раз: иначе это штриховка или пунктир из точек.
_DASH_TO_GAP = 1.5
# Линия рамки тоньше этого; контуры колонн и стен толще.
_THIN_PT = .75
# Толще этого — уже не линия пера, а залитая полоса.
_PEN_MAX_PT = 1.5
# Стена поверх рамки прячет штрихи на свою толщину, мм.
_WALL_MAX_MM = 600.
# Сплошная линия (шов, грань стены) может заменить сторону рамки, если она не короче.
_SOLID_PT = 17.
# Яркость темнее этой — линия; заливка плиты и штриховка светлее.
_DARK = 200
# Штрихи стороны могут не дойти до угла на паузу.
_CORNER_PT = 3.4
# Кружок выноски и край подписи стоят на линии рамки или вплотную к ней.
_ANCHOR_PT = 3.
# Сторона рамки и засечка размера, pt. Замер 7 листов: из 833 пар 822 не дальше 0,4,
# шесть — 0,5–0,7, остальные от 1,0. У стороны по оси шва или грани стены остатки те же.
_TICK_PT = .5
# Размерная линия дальше этого от рамки к ней не относится.
_DIM_REACH_PT = 85.
# Число размера и длина пролёта по масштабу вида, мм: у 2984 верных пар не больше 8,
# у чужих чисел — от 26.
_DIM_ABS_MM = 12.
# Стороны капители, мм.
_MIN_SIDE_MM, _MAX_SIDE_MM = 500., 8000.
# Вторая рамка вдоль стороны ближе этого — приямок или ступень фундамента, не капитель.
# Подобрано по одному листу фундаментной плиты (откосы 350 и 850 мм).
_DOUBLE_MM = 1000.
# Доля рамки внутри контура плиты.
_SLAB_SHARE = .98
_MAX_LABELS = 512
_MAX_SIDE_OPTIONS = 8

_HEIGHT = re.compile(r"h=(\d{2,4})(мм|mm)?", re.I)

Rect = tuple[float, float, float, float]
Raster = Callable[[], tuple[np.ndarray, float, float, float]]


@dataclass(frozen=True)
class Track:
    """Линия вдоль оси: cross — координата поперёк, start/end — вдоль. Всё в pt страницы."""

    cross: float
    start: float
    end: float
    solid: bool = False


@dataclass(frozen=True)
class Label:
    mm: int
    units: bool
    bounds: Rect


@dataclass(frozen=True)
class Span:
    """Пролёт размерной цепочки между соседними засечками с прочитанным числом."""

    vertical: bool
    track: float
    start: float
    end: float
    value: int


@dataclass(frozen=True)
class Frame:
    bounds: Rect
    # Стороны, замкнутые сплошной линией шва или стены: left, top, right, bottom.
    cut: tuple[str, ...]


@dataclass(frozen=True)
class Capital:
    """Капитель или спорный кандидат. reasons пуст — принята."""

    shape: Polygon
    h_mm: int
    label_pt: Rect
    reasons: tuple[str, ...]
    framed: bool
    cut: tuple[str, ...] = ()
    # Стороны вдоль x и y страницы по масштабу вида и подтвердившие их размеры.
    sides_mm: tuple[float, float] | None = None
    dims_mm: tuple[int | None, int | None] = (None, None)
    area_m2: float | None = None
    vertical_m2: float | None = None
    slab_mm: int | None = None
    extra_m3: float | None = None
    # Капитель по марке: сечение взято из ведомости элементов на этой странице тома.
    mark: str | None = None
    schedule_page: int | None = None

    @property
    def accepted(self) -> bool:
        return not self.reasons

    def out(self) -> dict[str, object]:
        """Запись для JSON: неопределённое остаётся null, а не нулём."""
        return {
            "status": "accepted" if self.accepted else "review",
            "reasons": list(self.reasons),
            "h_mm": self.h_mm,
            "framed": self.framed,
            "cut": list(self.cut),
            "label_pt": [round(v, 2) for v in self.label_pt],
            "bounds_pt": [round(v, 2) for v in self.shape.bounds],
            "sides_mm": None if self.sides_mm is None else [round(v) for v in self.sides_mm],
            "dims_mm": list(self.dims_mm),
            "area_m2": None if self.area_m2 is None else round(self.area_m2, 4),
            "vertical_m2": None if self.vertical_m2 is None else round(self.vertical_m2, 4),
            "slab_mm": self.slab_mm,
            "extra_m3": None if self.extra_m3 is None else round(self.extra_m3, 4),
            **({} if self.mark is None else {"mark": self.mark,
                                             "schedule_page": self.schedule_page}),
        }


def heights(words: Iterable[page_cache.Word]) -> list[Label]:
    """Подписи «h=450мм», «h=450mm», «h = 450 мм»: вся строка текста, как в local_heights.

    Строка с другими словами («балка h=400мм») — не подпись капители. Без единиц подпись
    читается, но units=False оставляет её спорной.
    """
    lines: dict[tuple[int, int], list[page_cache.Word]] = defaultdict(list)
    for word in words:
        lines[word[5], word[6]].append(word)
    result: list[Label] = []
    for line in lines.values():
        match = _HEIGHT.fullmatch("".join(w[4] for w in line))
        if match and int(match[1]) > 0:
            result.append(Label(
                int(match[1]), match[2] is not None,
                (min(w[0] for w in line), min(w[1] for w in line),
                 max(w[2] for w in line), max(w[3] for w in line)),
            ))
    return result


def _line_tracks(
    starts: np.ndarray, ends: np.ndarray, usable: np.ndarray, unit: float,
) -> list[tuple[float, float]]:
    """Отрезки одной прямой → штриховые линии. unit — единиц координат в одном pt бумаги."""
    count = len(starts)
    gap_lo, gap_hi = _GAP_PT[0] * unit, _GAP_PT[1] * unit
    result: list[tuple[float, float]] = []
    i = 0
    while i < count - 1:
        if not usable[i]:
            i += 1
            continue
        j, gap, longest = i, 0., float(ends[i] - starts[i])
        while j + 1 < count and usable[j + 1]:
            step = float(starts[j + 1] - ends[j])
            if not gap_lo <= step <= gap_hi or (gap and abs(step - gap) > _GAP_TOL_PT * unit):
                break
            # Отрезок между двумя паузами — полный штрих: он длиннее паузы.
            if j > i and ends[j] - starts[j] < _DASH_TO_GAP * step:
                break
            gap = gap or step
            j += 1
            longest = max(longest, float(ends[j] - starts[j]))
        # Хотя бы один штрих длиннее паузы: два обрывка линией не считаются.
        if j > i and longest >= _DASH_TO_GAP * gap:
            result.append((float(starts[i]), float(ends[j])))
        i = j + 1
    return result


def _merge(tracks: list[Track], tolerance: float) -> list[Track]:
    """Штриховая линия в две строки растра — одна линия. Сплошные не сливаются."""
    result: list[Track] = []
    for track in sorted(tracks, key=lambda t: (t.solid, t.cross, t.start)):
        merged = track.solid
        for i in range(len(result) - 1, -1, -1):
            other = result[i]
            if other.solid != track.solid or track.cross - other.cross > tolerance:
                break
            overlap = min(other.end, track.end) - max(other.start, track.start)
            if overlap >= .5 * min(other.end - other.start, track.end - track.start):
                result[i] = Track(
                    (other.cross + track.cross) / 2, min(other.start, track.start),
                    max(other.end, track.end), track.solid,
                )
                merged = True
                break
        if not merged or track.solid:
            result.append(track)
    return result


def _scan(dark: np.ndarray, rate: float, cross0: float, along0: float) -> list[Track]:
    """Штриховые и сплошные линии вдоль строк. Столбцы — тем же кодом по транспонированной."""
    run_max, thin_px = _RUN_MAX_PT * rate, max(2, round(_THIN_PT * rate))
    solid_px = _SOLID_PT * rate
    height = dark.shape[0]
    result: list[Track] = []
    # Сплошная линия толщиной в несколько строк: [первая строка, последняя, начало, конец].
    solid: list[list[float]] = []
    active: list[list[float]] = []
    for row in range(height):
        values = dark[row]
        if not values.any():
            active = []
            continue
        edges = np.flatnonzero(np.diff(values, prepend=False, append=False))
        starts, ends = edges[::2], edges[1::2]
        length = ends - starts
        current: list[list[float]] = []
        for i in np.flatnonzero(length >= solid_px):
            a, b = float(starts[i]), float(ends[i])
            for run in active:
                if min(run[3], b) - max(run[2], a) >= .5 * min(run[3] - run[2], b - a):
                    run[1], run[2], run[3] = row, min(run[2], a), max(run[3], b)
                    break
            else:
                run = [row, row, a, b]
                solid.append(run)
            current.append(run)
        active = current
        if len(starts) < 2:
            continue
        # Тонкая линия: над и под отрезком в основном светло.
        thin = np.zeros(len(starts), dtype=bool)
        if thin_px <= row < height - thin_px:
            above = np.concatenate(([0], np.cumsum(dark[row - thin_px])))
            below = np.concatenate(([0], np.cumsum(dark[row + thin_px])))
            limit = .5 * length
            thin = (length <= run_max) & (above[ends] - above[starts] < limit) & (
                below[ends] - below[starts] < limit)
        for a, b in _line_tracks(starts, ends, thin, rate):
            result.append(Track(cross0 + (row + .5) / rate, along0 + a / rate, along0 + b / rate))
    for first, last, a, b in solid:
        # Линия пера — её ось (грань стены, шов); залитая полоса — обе кромки.
        sides = (first, last + 1) if last + 1 - first > _PEN_MAX_PT * rate else (
            (first + last + 1) / 2,)
        for line in sides:
            result.append(Track(cross0 + line / rate, along0 + a / rate, along0 + b / rate, True))
    return result


def raster_tracks(
    dark: np.ndarray, rate: float, left: float, top: float,
) -> tuple[list[Track], list[Track]]:
    """Горизонтальные и вертикальные линии родного растра: dark — булева маска тёмных точек."""
    if dark.ndim != 2 or dark.dtype != np.bool_ or not (0 < dark.size <= 100_000_000):
        raise ValueError("invalid_raster")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid_rate")
    tolerance = 1.6 / rate
    horizontal = _merge(_scan(dark, rate, top, left), tolerance)
    vertical = _merge(_scan(np.ascontiguousarray(dark.T), rate, left, top), tolerance)
    return horizontal, vertical


def vector_tracks(
    segments: Iterable[tuple[float, float, float, float, float]],
) -> tuple[list[Track], list[Track]]:
    """То же по отрезкам PDF (x0, y0, x1, y1, толщина пера): штрихи — тонкие и короткие."""
    lines: dict[tuple[bool, float], list[tuple[float, float]]] = defaultdict(list)
    solid: tuple[list[Track], list[Track]] = ([], [])
    for x0, y0, x1, y1, width in segments:
        vertical = abs(x1 - x0) < .05
        if not vertical and abs(y1 - y0) >= .05:
            continue
        a, b = sorted((y0, y1) if vertical else (x0, x1))
        cross = (x0 + x1) / 2 if vertical else (y0 + y1) / 2
        if b - a >= _SOLID_PT and width > .4:
            # Тонкие длинные линии — оси и размеры: стороной рамки они не бывают.
            solid[vertical].append(Track(cross, a, b, True))
        elif width <= .4 and 0 < b - a <= _RUN_MAX_PT:
            lines[vertical, round(cross, 2)].append((a, b))
    result: tuple[list[Track], list[Track]] = ([], [])
    for (vertical, cross), parts in lines.items():
        parts.sort()
        starts = np.array([a for a, _ in parts])
        ends = np.array([b for _, b in parts])
        for a, b in _line_tracks(starts, ends, np.ones(len(parts), dtype=bool), 1.):
            result[vertical].append(Track(cross, a, b))
    return (_merge(result[0] + solid[0], .15), _merge(result[1] + solid[1], .15))


def bridge(tracks: Sequence[Track], crossing: Sequence[Track], k: float) -> list[Track]:
    """Штрихи одной прямой по обе стороны стены — одна линия.

    Разрыв принимается, только если он не шире стены и в нём идут обе её грани: сплошные
    линии поперёк (crossing). Пустой разрыв рамку не замыкает.
    """
    faces = sorted((t for t in crossing if t.solid), key=lambda t: t.cross)
    limit = _WALL_MAX_MM / k
    result: list[Track] = [t for t in tracks if t.solid]
    dashed = sorted((t for t in tracks if not t.solid), key=lambda t: (round(t.cross, 1), t.start))
    current: Track | None = None
    for track in dashed:
        if (current is not None and abs(track.cross - current.cross) <= .4
                and 0 < track.start - current.end <= limit):
            lo, hi = current.end - 1., track.start + 1.
            inside = sum(
                1 for f in faces
                if lo <= f.cross <= hi and f.start <= current.cross <= f.end
            )
            if inside >= 2:
                current = Track((current.cross + track.cross) / 2, current.start, track.end)
                continue
        if current is not None:
            result.append(current)
        current = track
    if current is not None:
        result.append(current)
    return result


def _options(tracks: Sequence[Track], pos: float, along: float, sign: int, reach: float,
             ) -> list[Track]:
    """Ближайшие линии по одну сторону от точки, проходящие над ней."""
    found = [
        t for t in tracks
        if 0 < sign * (t.cross - pos) <= reach
        and t.start - _CORNER_PT <= along <= t.end + _CORNER_PT
    ]
    found.sort(key=lambda t: sign * (t.cross - pos))
    return found[:_MAX_SIDE_OPTIONS]


def _covers(track: Track, lo: float, hi: float) -> bool:
    return track.start <= lo + _CORNER_PT and track.end >= hi - _CORNER_PT


def frame_around(
    horizontal: Sequence[Track], vertical: Sequence[Track], x: float, y: float, k: float,
) -> Frame | None:
    """Наименьшая замкнутая рамка вокруг точки. Сплошные — не больше двух смежных сторон."""
    if not math.isfinite(k) or k <= 0:
        raise ValueError("invalid_scale")
    reach, low = _MAX_SIDE_MM / k, _MIN_SIDE_MM / k
    tops, bottoms = _options(horizontal, y, x, -1, reach), _options(horizontal, y, x, 1, reach)
    lefts, rights = _options(vertical, x, y, -1, reach), _options(vertical, x, y, 1, reach)
    best: tuple[float, int, Frame] | None = None
    for top in tops:
        for bottom in bottoms:
            height = bottom.cross - top.cross
            if not low <= height <= reach:
                continue
            for left in lefts:
                if not _covers(left, top.cross, bottom.cross):
                    continue
                for right in rights:
                    width = right.cross - left.cross
                    if not low <= width <= reach or not _covers(right, top.cross, bottom.cross):
                        continue
                    if not (_covers(top, left.cross, right.cross)
                            and _covers(bottom, left.cross, right.cross)):
                        continue
                    sides = (("left", left), ("top", top), ("right", right), ("bottom", bottom))
                    cut = tuple(name for name, side in sides if side.solid)
                    # Две сплошные стороны — только угол стен; напротив друг друга это коридор.
                    if len(cut) > 2 or set(cut) in ({"left", "right"}, {"top", "bottom"}):
                        continue
                    rank = (width * height, len(cut))
                    if best is None or rank < best[:2]:
                        best = (*rank, Frame((left.cross, top.cross, right.cross, bottom.cross),
                                             cut))
    return None if best is None else best[2]


def double_frame(
    frame: Frame, horizontal: Sequence[Track], vertical: Sequence[Track], k: float,
) -> bool:
    """Вторая штриховая рамка вдоль трёх и более сторон: откос приямка, не капитель."""
    left, top, right, bottom = frame.bounds
    band = _DOUBLE_MM / k
    sides = 0
    for tracks, cross, lo, hi in (
        (horizontal, top, left, right), (horizontal, bottom, left, right),
        (vertical, left, top, bottom), (vertical, right, top, bottom),
    ):
        for t in tracks:
            if t.solid or not .6 < abs(t.cross - cross) <= band:
                continue
            if min(t.end, hi) - max(t.start, lo) >= .7 * (hi - lo):
                sides += 1
                break
    return sides >= 3


def leader_points(
    labels: Sequence[Label], circles: Sequence[tuple[float, float]],
    segments: Sequence[tuple[float, float, float, float]],
) -> dict[int, list[tuple[float, float]]]:
    """Концы выносок: отрезок от рамки подписи к центру кружка. Ключ — номер подписи."""
    result: dict[int, list[tuple[float, float]]] = defaultdict(list)
    cells: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for center in circles:
        cells[math.floor(center[0]), math.floor(center[1])].append(center)
    for x0, y0, x1, y1 in segments:
        for (ax, ay), (bx, by) in (((x0, y0), (x1, y1)), ((x1, y1), (x0, y0))):
            cx, cy = math.floor(ax), math.floor(ay)
            hit = next((
                c for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                for c in cells.get((cx + dx, cy + dy), ()) if math.dist(c, (ax, ay)) <= .45
            ), None)
            if hit is None or math.dist((ax, ay), (bx, by)) < 4:
                continue
            for i, label in enumerate(labels):
                left, top, right, bottom = label.bounds
                if (left - 1.2 <= bx <= right + 1.2 and top - 1.2 <= by <= bottom + 1.2
                        and hit not in result[i]):
                    result[i].append(hit)
    return {i: points for i, points in result.items() if points}


def dimension_spans(
    ticks: Iterable[tuple[float, float]],
    runs: Iterable[tuple[bool, float, float, float]],
    numbers: Iterable[tuple[float, float, float, float, int]], k: float,
) -> list[Span]:
    """Пролёты между соседними засечками одной размерной линии с числом, равным длине.

    ticks — точки засечек; runs — размерные линии (вертикальная, координата, начало, конец);
    numbers — рамка числа и значение в мм. Число стоит у своей линии; у короткого пролёта оно
    бывает сдвинуто вбок, поэтому принимается ближайшее число, равное длине по масштабу.
    """
    by_line: dict[tuple[bool, float], set[float]] = defaultdict(set)
    for x, y in ticks:
        by_line[True, round(x, 2)].add(y)
        by_line[False, round(y, 2)].add(x)
    lines: dict[tuple[bool, float], list[tuple[float, float]]] = defaultdict(list)
    for vertical, cross, a, b in runs:
        lines[vertical, round(cross, 2)].append((a, b))
    result: list[Span] = []
    for (vertical, cross), positions in by_line.items():
        drawn = lines.get((vertical, cross))
        if not drawn or len(positions) < 2:
            continue
        for a, b in pairwise(sorted(positions)):
            if b - a < .5 or not any(lo <= a + .15 and hi >= b - .15 for lo, hi in drawn):
                continue
            length = (b - a) * k
            options: list[tuple[float, int]] = []
            for x0, y0, x1, y1, value in numbers:
                if (y1 - y0 > x1 - x0) != vertical:
                    continue
                if abs(value - length) > _DIM_ABS_MM:
                    continue
                size = min(x1 - x0, y1 - y0)
                mid, across = ((y0 + y1) / 2, (x0 + x1) / 2) if vertical else (
                    (x0 + x1) / 2, (y0 + y1) / 2)
                if abs(across - cross) > 1.5 * size:
                    continue
                shift = abs(mid - (a + b) / 2)
                if shift <= (b - a) / 2 + 4 * size:
                    options.append((shift, value))
            if options and len({value for _, value in options}) == 1:
                result.append(Span(vertical, cross, a, b, options[0][1]))
    return result


def confirm_side(
    spans: Sequence[Span], vertical: bool, lo: float, hi: float, near: tuple[float, float],
) -> int | bool | None:
    """Размер стороны: цепочка пролётов одной линии с засечками на обоих краях.

    Возвращает сумму чисел цепочки; False — засечка стоит только на одном крае (размер есть,
    но не этой стороны); None — размеров у стороны нет. near — края рамки поперёк стороны.
    """
    chains: dict[float, list[Span]] = defaultdict(list)
    for span in spans:
        if span.vertical == vertical and near[0] - _DIM_REACH_PT <= span.track <= (
                near[1] + _DIM_REACH_PT):
            chains[span.track].append(span)
    touched = False
    for chain in chains.values():
        chain.sort(key=lambda s: s.start)
        touched = touched or any(abs(s.end - hi) <= _TICK_PT for s in chain)
        for i, first in enumerate(chain):
            if abs(first.start - lo) > _TICK_PT:
                continue
            touched = True
            total, end = 0, first.start
            for span in chain[i:]:
                if abs(span.start - end) > .15:
                    break
                total, end = total + span.value, span.end
                if abs(end - hi) <= _TICK_PT:
                    return total
                if end > hi:
                    break
    return False if touched else None


def extra_volume_m3(
    h_mm: int, slab_mm: int | None, area_m2: float, vertical_m2: float | None,
) -> float | None:
    """Добавка капители: (h − толщина плиты) × (площадь − вертикаль). Неизвестное — None."""
    if slab_mm is None or vertical_m2 is None or h_mm <= slab_mm:
        return None
    return (h_mm - slab_mm) / 1000 * max(0., area_m2 - vertical_m2)


def slab_thickness(lines: Iterable[str]) -> int | None:
    """Единственная толщина плиты вида по подписям «тщ. плиты 300 мм»; несколько — None."""
    found = {int(m[1]) for text in lines if (m := THICKNESS.fullmatch(text.strip()))}
    found.discard(0)
    return next(iter(found)) if len(found) == 1 else None


def _probe(
    points: Iterable[tuple[float, float]], horizontal: Sequence[Track],
    vertical: Sequence[Track], k: float,
) -> Frame | None:
    """Единственная рамка, найденная из набора точек; разные рамки — отказ."""
    found: dict[tuple[float, ...], Frame] = {}
    for x, y in points:
        frame = frame_around(horizontal, vertical, x, y, k)
        if frame is not None:
            found[tuple(round(v, 1) for v in frame.bounds)] = frame
    return next(iter(found.values())) if len(found) == 1 else None


def _near(x: float, y: float) -> list[tuple[float, float]]:
    """Кружок выноски стоит на самой линии рамки: пробуем точки рядом."""
    return [(x + dx, y + dy) for dx, dy in (
        (_ANCHOR_PT, 0), (-_ANCHOR_PT, 0), (0, _ANCHOR_PT), (0, -_ANCHOR_PT))]


def _around(bounds: Rect) -> list[tuple[float, float]]:
    """Подпись без выноски лежит на стороне рамки или вплотную к ней."""
    left, top, right, bottom = bounds
    x, y = (left + right) / 2, (top + bottom) / 2
    return [
        (left, y), (right, y), (x, top), (x, bottom),
        (left - _ANCHOR_PT, y), (right + _ANCHOR_PT, y),
        (x, top - _ANCHOR_PT), (x, bottom + _ANCHOR_PT),
    ]


def assemble(
    labels: Sequence[Label], anchors: dict[int, list[tuple[float, float]]],
    horizontal: Sequence[Track], vertical: Sequence[Track], spans: Sequence[Span],
    k: float, slab: BaseGeometry, uprights: BaseGeometry | None, slab_mm: int | None,
    allowed: BaseGeometry | None = None, notes: list[str] | None = None,
) -> list[Capital]:
    """Подписи, линии и размеры → капители. Чистая функция: без PDF и растра.

    anchors — концы выносок подписи; без выноски якорь — центр подписи. uprights — вертикали
    вида или None, когда на этом листе их не выделяют (тогда объём не определён).
    Ошибка геометрии одной капители оставляет на проверке её подпись и строку в notes.
    """
    def to_m2(area: float) -> float:
        return area * k * k / 1e6

    horizontal, vertical = bridge(horizontal, vertical, k), bridge(vertical, horizontal, k)
    # Сторона по оси линии стены заходит за кромку заливки плиты на полтолщины линии.
    covered = slab.buffer(_TICK_PT)
    # Сначала рамки, в которых якорь лежит сам; соседние точки пробуем только для остальных,
    # и уже занятую рамку они получить не могут.
    targets: list[tuple[Label, Frame | None, tuple[tuple[float, float], ...] | None]] = []
    for i, label in enumerate(labels):
        left, top, right, bottom = label.bounds
        center = ((left + right) / 2, (top + bottom) / 2)
        if allowed is not None and not allowed.covers(Point(center)):
            continue
        ends = anchors.get(i)
        if ends:
            for point in ends:
                frame = frame_around(horizontal, vertical, *point, k)
                targets.append((label, frame, None if frame else tuple(_near(*point))))
        else:
            frame = frame_around(horizontal, vertical, *center, k)
            targets.append((label, frame, None if frame else tuple(_around(label.bounds))))
    direct = {
        tuple(round(v, 1) for v in frame.bounds) for _, frame, _ in targets if frame is not None
    }
    result: list[Capital] = []
    taken: dict[tuple[float, ...], int] = {}

    def read(
        label: Label, direct_frame: Frame | None, points: tuple[tuple[float, float], ...] | None,
    ) -> None:
        frame = direct_frame
        if frame is None and points is not None:
            frame = _probe(points, horizontal, vertical, k)
            if frame is not None and tuple(round(v, 1) for v in frame.bounds) in direct | (
                    taken.keys()):
                frame = None
        if frame is None:
            result.append(Capital(box(*label.bounds), label.mm, label.bounds,
                                  ("frame_not_found",), False))
            return
        key = tuple(round(v, 1) for v in frame.bounds)
        if key in taken:
            # Две подписи одной рамки: одинаковые — одна запись, разные — спор.
            first = result[taken[key]]
            if first.h_mm != label.mm and "label_conflict" not in first.reasons:
                result[taken[key]] = replace(
                    first, reasons=(*first.reasons, "label_conflict"), extra_m3=None)
            return
        x0, y0, x1, y1 = frame.bounds
        shape = box(x0, y0, x1, y1)
        if not shape.is_valid or shape.area <= 0:
            raise ValueError("invalid_frame")
        reasons: list[str] = []
        if not label.units:
            reasons.append("no_units")
        if double_frame(frame, horizontal, vertical, k):
            reasons.append("double_frame")
        if shape.intersection(covered).area < _SLAB_SHARE * shape.area:
            reasons.append("outside_slab")
        dims: list[int | None] = []
        for is_vertical, lo, hi, near in (
            (False, x0, x1, (y0, y1)), (True, y0, y1, (x0, x1)),
        ):
            value = confirm_side(spans, is_vertical, lo, hi, near)
            if value is None or value is False:
                reasons.append("dimension_mismatch" if value is False else "no_dimension")
                dims.append(None)
            else:
                dims.append(value)
        area = to_m2(shape.area)
        occupied = None
        if uprights is not None:
            # Вертикали может не быть: капитель верхней плиты стоит на колонне нижнего этажа.
            occupied = to_m2(shape.intersection(uprights).area)
        if slab_mm is None:
            # Обычная подпись «h=…» внутри рамки от капители без толщины плиты не отличается.
            reasons.append("slab_thickness_unknown")
        elif label.mm <= slab_mm:
            reasons.append("not_thicker")
        reasons = list(dict.fromkeys(reasons))
        taken[key] = len(result)
        result.append(Capital(
            shape, label.mm, label.bounds, tuple(reasons), True, frame.cut,
            ((x1 - x0) * k, (y1 - y0) * k), (dims[0], dims[1]), area, occupied, slab_mm,
            None if reasons else extra_volume_m3(label.mm, slab_mm, area, occupied),
        ))

    for target in targets:
        try:
            read(*target)
        except (ArithmeticError, ValueError, ShapelyError):
            # Одна негодная рамка не отменяет остальные капители и маски вида.
            label = target[0]
            if notes is not None:
                notes.append(f"h={label.mm}")
            spot = box(*label.bounds)
            if spot.is_valid and spot.area > 0:
                result.append(Capital(spot, label.mm, label.bounds, ("geometry_error",), False))
    # Рамка внутри другой рамки или внахлёст: площадь посчиталась бы дважды. Обе — в спорные.
    framed = [i for i, item in enumerate(result) if item.framed]
    clash = {
        i for i in framed for j in framed
        if i != j and result[i].shape.intersection(result[j].shape).area > _TICK_PT**2
    }
    for i in clash:
        result[i] = replace(
            result[i], reasons=(*result[i].reasons, "frame_overlap"), extra_m3=None)
    return result


def _page_vector(
    page: pymupdf.Page, clip: pymupdf.Rect,
) -> tuple[
    list[tuple[float, float, float, float, float]], list[tuple[float, float]],
    list[tuple[float, float]], list[tuple[bool, float, float, float]],
]:
    """Отрезки, кружки выносок, засечки и размерные линии окна."""
    segments: list[tuple[float, float, float, float, float]] = []
    circles: list[tuple[float, float]] = []
    halves: dict[tuple[float, float], set[tuple[bool, bool]]] = defaultdict(set)
    runs: list[tuple[bool, float, float, float]] = []
    for path in page_cache.drawings(page, clip=clip):
        if path["type"] != "s":
            continue
        items, width = path["items"], float(path["width"] or 0)
        bounds = path["rect"]
        if (4 <= len(items) <= 5 and all(item[0] == "c" for item in items)
                and 0 < bounds.width <= 6 and abs(bounds.width - bounds.height) < .3):
            circles.append(((bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2))
            continue
        for item in items:
            if item[0] != "l":
                continue
            a, b = item[1], item[2]
            if a not in clip or b not in clip:
                continue
            segments.append((a.x, a.y, b.x, b.y, width))
            if width > .6:
                continue
            dx, dy = b.x - a.x, b.y - a.y
            # Засечка — две встречные половины под 45°, как в dimension_ticks.
            if 1.5 <= abs(dx) <= 3 and abs(abs(dx) - abs(dy)) <= .15:
                halves[a.x, a.y].add((dx > 0, dy > 0))
                halves[b.x, b.y].add((dx < 0, dy < 0))
            elif dx == 0 or dy == 0:
                vertical = dx == 0
                u, v = (a.y, b.y) if vertical else (a.x, b.x)
                runs.append((vertical, a.x if vertical else a.y, min(u, v), max(u, v)))
    ticks = [
        point for point, signs in halves.items()
        if any((not sx, not sy) in signs for sx, sy in signs)
    ]
    return segments, circles, ticks, runs


def find(
    page: pymupdf.Page, win: Window, allowed: BaseGeometry, k: float,
    slab: Sequence[Polygon], uprights: Sequence[Polygon] | None, raster: Raster | None,
    notes: list[str] | None = None,
) -> list[Capital]:
    """Капители одного вида плиты. raster — сборка родных тайлов окна, None на векторном листе."""
    clip = pymupdf.Rect(win)
    words = page_cache.words(page, clip=clip)
    labels = heights(words)
    if not labels or not slab:
        return []
    if len(labels) > _MAX_LABELS:
        raise ValueError("capital_label_budget")
    segments, circles, ticks, runs = _page_vector(page, clip)
    horizontal, vertical = vector_tracks(segments)
    if raster is not None:
        pixels, left, top, rate = raster()
        dark = pixels.sum(axis=2, dtype=np.uint16) < 3 * _DARK if pixels.ndim == 3 else (
            pixels < _DARK)
        del pixels
        tiled = raster_tracks(dark, rate, left, top)
        del dark
        horizontal, vertical = horizontal + tiled[0], vertical + tiled[1]
    numbers = [
        (w[0], w[1], w[2], w[3], int(w[4])) for w in words
        if 2 <= len(w[4]) <= 5 and w[4].isascii() and w[4].isdigit() and int(w[4]) >= 10
    ]
    spans = dimension_spans(ticks, runs, numbers, k)
    anchors = leader_points(labels, circles, [s[:4] for s in segments])
    # Строки собираем из уже прочитанных слов: лишнего чтения текста страницы нет.
    lines: dict[tuple[int, int], list[page_cache.Word]] = defaultdict(list)
    for item in words:
        lines[item[5], item[6]].append(item)
    texts = [
        " ".join(w[4] for w in line) for line in lines.values()
        if allowed.covers(box(min(w[0] for w in line), min(w[1] for w in line),
                              max(w[2] for w in line), max(w[3] for w in line)))
    ]
    return assemble(
        labels, anchors, horizontal, vertical, spans, k, unary_union(list(slab)),
        None if uprights is None else unary_union(list(uprights)), slab_thickness(texts),
        allowed, notes,
    )
