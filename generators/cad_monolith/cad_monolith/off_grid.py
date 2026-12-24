"""Вертикаль за рамками осей: оформление как у принятых и подтверждение, что это часть плана.

Размер с принятыми не сравнивается: за рамками бывают свои сечения. Совпадения оформления и
размера мало — нужно место: прочерченная ось, ячейка между осями или ряд. Принятые здесь другие
спорные не подтверждают, цепочек нет. Расстояния считаются в долях шага ближайшей сетки вида.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pymupdf
import shapely
from shapely import intersects_xy
from shapely.geometry import Polygon

from cad_monolith import page_cache

type AxisLines = Sequence[tuple[Sequence[float], Sequence[float]]]
type Raster = Callable[[], tuple[np.ndarray, float, float, float]]
# Толщина и цвет линии.
type _Pen = tuple[float, tuple[float, ...]]
# Отрезок прямой оси: перо, концы вдоль неё и штрихи после раскрытия dashes.
type _Stroke = tuple[_Pen, float, float, list[tuple[float, float]]]

# Шум обводки по растру: пиксель тайла и упрощение контура разводят одинаковые сечения до 0,6 pt.
_SIZE_TOL_PT = .7
# Рендер векторного листа: штриховка с шагом в несколько пунктов различима.
_VECTOR_RATE = 4.0
# Толстый контур не должен попадать в доли заливки и штриха.
_INSET_PT = 1.0
# Темнее этого — перо контура, а не заливка и не сглаживание.
_PEN_GRAY = 160
# Полоса контура: половина толстого пера наружу и толстое перо внутрь.
_BAND_OUT_PT, _BAND_IN_PT = .75, 1.25
_FILL_TOL = .15
_OUTLINE_TOL = .25
# Штрих и перо близнецов по оформлению различаются не более чем вдвое.
_DARK_RATIO = .5
_PEN_RATIO = .5
# Два одинаковых контура — это узел и легенда; ряд начинается с трёх.
_SERIES = 3
# Колонны стоят не реже чем через половину шага осей; образцы легенды — вплотную.
_STEP_SHARE = .5
# Линия оси должна быть прочерчена у контура, а не только продолжаться в уме:
# штрихпунктир закрывает участок в шаг сетки заметно гуще этой доли.
_AXIS_COVER = .3
_AXIS_TOL_PT = 1.5
# Ось — штрихпунктир: точки между штрихами с разрывами. Линейка таблицы, рамка и кромка
# контура сплошные. Точка не длиннее этой доли соседних штрихов, разрыв не длиннее штриха.
_DOT_RATIO = .25
_DOTS = 2
# Куски ближе этого — одна сплошная линия.
_JOIN_PT = .05
# От сетки до контура ось идёт без разрывов длиннее этой доли шага: чужая ось отдельного
# узла на той же координате с планом не соединена.
_AXIS_BREAK = .25
# Крупный контур меряется полосами по стольку строк пикселей: память не растёт с площадью.
_STRIP_ROWS = 256
# Соседи в ряду не дальше полутора шагов осей: через больший разрыв ряд не продолжается.
_GAP_STEPS = 1.5
# Две принятые на одной прямой — ряд конструкций; одна совпадает случайно.
_ACCEPTED_ROW = 2
# Столько членов ряда должны лежать на прямых плана поперёк него.
_CROSS = 2


@dataclass(frozen=True)
class _Grid:
    """Оси одной сетки вида: 0 — линии с постоянным x, 1 — с постоянным y."""

    lines: tuple[tuple[float, ...], tuple[float, ...]]
    step: float

    def distance(self, x: float, y: float) -> float:
        return math.hypot(*(
            max(line[0] - at, 0., at - line[-1]) if line else 0.
            for line, at in zip(self.lines, (x, y), strict=True)
        ))


@dataclass(frozen=True)
class _Patch:
    """Фрагмент листа вокруг контура: пиксели и переход между ними и пунктами листа."""

    pixels: np.ndarray
    rate: float
    # Столбцы и строки пикселей -> координаты их центров на листе, и обратно для точки.
    coords: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    index: Callable[[float, float], tuple[int, int]]

    def window(
        self, rows: slice, cols: slice,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gray = self.pixels[rows, cols].mean(axis=2, dtype=np.float32)
        col, row = np.meshgrid(
            np.arange(cols.start, cols.start + gray.shape[1]),
            np.arange(rows.start, rows.start + gray.shape[0]),
        )
        return gray, *self.coords(col, row)


def _grid_of(xs: Sequence[float], ys: Sequence[float]) -> _Grid | None:
    lines = (tuple(sorted(map(float, xs))), tuple(sorted(map(float, ys))))
    steps = [b - a for positions in lines for a, b in pairwise(positions) if b - a >= 1]
    return _Grid(lines, statistics.median(steps)) if steps else None


def _dash_pieces(
    low: float, high: float, start: float, dashes: str,
) -> list[tuple[float, float]]:
    """Штрихи отрезка с PDF-паттерном; сплошной отрезок — один кусок.

    start — конец отрезка, от которого отсчитывается паттерн.
    """
    match = re.match(r"\s*\[([^\]]*)\]\s*([-\d.]*)", dashes or "")
    pattern = [float(v) for v in match.group(1).split()] if match else []
    if len(pattern) % 2:
        pattern *= 2
    period = sum(pattern)
    if period <= _JOIN_PT:
        return [(low, high)]
    length, sign = high - low, 1 if start == low else -1
    at = -(float(match.group(2) or 0) % period) if match else 0.
    pieces = []
    while at < length:
        for on, off in zip(pattern[::2], pattern[1::2], strict=True):
            a, b = max(at, 0.), min(at + on, length)
            if b >= a and at < length:
                first, second = sorted((start + sign * a, start + sign * b))
                pieces.append((first, second))
            at += on + off
    return pieces


def _merged(pieces: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for low, high in sorted(pieces):
        if merged and low <= merged[-1][1] + _JOIN_PT:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def _without_solid(
    pieces: Sequence[tuple[float, float]], step: float,
) -> list[tuple[float, float]]:
    """Непрерывные куски не длиннее step; из более длинных убирается сплошная, штрихи остаются.

    Сплошная бывает разбита на куски встык, поэтому уходят все отрезки от половины длиннейшего.
    """
    found: list[tuple[float, float]] = []
    for low, high in _merged(pieces):
        if high - low <= step:
            found.append((low, high))
            continue
        inside = [p for p in pieces if low <= p[0] and p[1] <= high]
        longest = max(b - a for a, b in inside)
        found.extend(_without_solid([p for p in inside if 2 * (p[1] - p[0]) < longest], step))
    return found


def _dots(pieces: Sequence[tuple[float, float]], low: float, high: float) -> int:
    """Точки штрихпунктира в окне: короткий кусок между двумя штрихами с разрывами."""
    count = 0
    for before, dot, after in zip(pieces, pieces[1:], pieces[2:], strict=False):
        if dot[1] < low or dot[0] > high:
            continue
        sides = (before[1] - before[0], after[1] - after[0])
        if (dot[1] - dot[0] <= _DOT_RATIO * min(sides)
                and dot[0] - before[1] <= sides[0] and after[0] - dot[1] <= sides[1]):
            count += 1
    return count


@dataclass(frozen=True)
class _Look:
    """Оформление контура, не зависящее от его размера."""

    fill: float
    dark: float
    outline: float
    pen: float

    def like(self, other: _Look) -> bool:
        return (
            abs(self.fill - other.fill) <= _FILL_TOL
            and abs(self.outline - other.outline) <= _OUTLINE_TOL
            and min(self.dark, other.dark) >= _DARK_RATIO * max(self.dark, other.dark)
            and min(self.pen, other.pen) >= _PEN_RATIO * max(self.pen, other.pen)
        )


def _sides(shape: Polygon) -> tuple[float, float]:
    ring = shape.minimum_rotated_rectangle.exterior.coords
    a, b = math.dist(ring[0], ring[1]), math.dist(ring[1], ring[2])
    return max(a, b), min(a, b)


def _same_outline(a: Polygon, b: Polygon) -> bool:
    """Стороны (с поворотом), число внутренних колец и площадь: уголок не равен прямоугольнику."""
    long, short = _sides(a)
    other_long, other_short = _sides(b)
    return (
        abs(long - other_long) <= _SIZE_TOL_PT
        and abs(short - other_short) <= _SIZE_TOL_PT
        and len(a.interiors) == len(b.interiors)
        and abs(a.area - b.area) <= _SIZE_TOL_PT * (long + short)
    )


def _centre(shape: Polygon) -> tuple[float, float]:
    x, y, u, v = shape.bounds
    return (x + u) / 2, (y + v) / 2


def _half(shape: Polygon) -> tuple[float, float]:
    x, y, u, v = shape.bounds
    return (u - x) / 2, (v - y) / 2


def _spread(positions: Sequence[float], gap: float) -> int:
    """Сколько мест ряда разнесены не ближе gap."""
    count, last = 0, -math.inf
    for value in sorted(positions):
        if value - last >= gap:
            count, last = count + 1, value
    return count


class OffGrid:
    """Решение по всем спорным вида сразу: ряды и столбики видны только вместе.

    axis_lines — по каждой сетке вида позиции вертикальных (x) и горизонтальных (y) осей в pt.
    Без них не принимается ничего. raster — сведённые тайлы вида; без него лист
    векторный и рисуется MuPDF. Растровые тайлы MuPDF не рисует: уменьшенную картинку он берёт
    из кэша большего разрешения, и доли штриха зависят от того, что рисовали раньше.
    """

    def __init__(
        self, page: pymupdf.Page, gray_min: int, gray_max: int,
        axis_lines: AxisLines = (), raster: Raster | None = None,
    ) -> None:
        self._page = page
        self._gray = (gray_min, gray_max)
        self._raster = raster
        self._pixels: tuple[np.ndarray, float, float, float] | None = None
        self._display: pymupdf.DisplayList | None = None
        self._looks: dict[bytes, _Look | None] = {}
        self._segments: list[
            tuple[tuple[float, float], tuple[float, float], str, _Pen]
        ] | None = None
        self._strokes: dict[tuple[int, float], list[_Stroke]] = {}
        self._pieces: dict[tuple[int, float, _Pen | None], list[tuple[float, float]]] = {}
        self._grids = [g for xs, ys in axis_lines if (g := _grid_of(xs, ys)) is not None]

    def __call__(
        self, candidates: Sequence[Polygon], samples: Sequence[Polygon],
    ) -> list[bool]:
        if not samples or not self._grids:
            return [False] * len(candidates)
        alike = [shape for shape in candidates if self._alike(shape, samples)]
        stacked = self._stacked(alike)
        free = [shape for shape in alike if id(shape) not in stacked]
        members = [*samples, *free]
        accepted = {id(shape) for shape in free if self._placed(shape, members, samples)}
        return [id(shape) in accepted for shape in candidates]

    def _step(self, shape: Polygon) -> float:
        """Шаг той сетки вида, к которой контур ближе.

        Общие оси одного направления — не сетка: до них расстояние поперёк не определено.
        """
        at = _centre(shape)
        full = [grid for grid in self._grids if all(grid.lines)]
        return min(full or self._grids, key=lambda grid: grid.distance(*at)).step

    def _joined(
        self, grid: _Grid, axis: int, line: float, at: float, half: float, step: float,
    ) -> bool:
        """Ось связана со своей сеткой, а общая ось одного направления — с одной из сеток вида."""
        own = grid.lines[1 - axis]
        crosses = [own] if own else [g.lines[1 - axis] for g in self._grids if g.lines[1 - axis]]
        return any(self._connected(axis, line, cross, at, half, step) for cross in crosses)

    def _placed(
        self, shape: Polygon, members: Sequence[Polygon], samples: Sequence[Polygon],
    ) -> bool:
        """Место: прочерченная ось или ячейка осей, а для повторяющегося сечения — ещё и ряд."""
        step = self._step(shape)
        if any(self._on_axis(shape, axis, step) for axis in (0, 1)):
            return True
        if all(self._between_axes(shape, axis, step) for axis in (0, 1)):
            return True
        repeated = self._twin(shape, samples) or sum(
            _same_outline(shape, other) for other in members
        ) >= _SERIES
        return repeated and self._series(shape, members, samples, step)

    def _alike(self, shape: Polygon, samples: Sequence[Polygon]) -> bool:
        look = self._look(shape)
        if look is None:
            return False
        return any(
            other is not None and look.like(other) for other in map(self._look, samples)
        )

    def _twin(self, shape: Polygon, samples: Sequence[Polygon]) -> bool:
        look = self._look(shape)
        for other in samples:
            if _same_outline(shape, other):
                sample = self._look(other)
                if look is not None and sample is not None and look.like(sample):
                    return True
        return False

    def _stacked(self, shapes: Sequence[Polygon]) -> set[int]:
        """Столбики и сетки образцов: одинаковые контуры цепочкой ближе полушага."""
        seen: set[int] = set()
        stacked: set[int] = set()
        for start in shapes:
            if id(start) in seen:
                continue
            seen.add(id(start))
            gap = self._step(start) * _STEP_SHARE
            chain = [start]
            for current in chain:
                at = _centre(current)
                for other in shapes:
                    if (id(other) not in seen and math.dist(at, _centre(other)) < gap
                            and _same_outline(start, other)):
                        seen.add(id(other))
                        chain.append(other)
            if len(chain) >= _SERIES:
                stacked.update(map(id, chain))
        return stacked

    def _series(
        self, shape: Polygon, members: Sequence[Polygon], samples: Sequence[Polygon],
        step: float,
    ) -> bool:
        """Ряд, привязанный к конструкциям плана.

        Либо ряд доходит до принятых, либо в нём не меньше трёх мест и хотя бы два его члена
        лежат на прямых плана поперёк ряда: таблица одинаковых сечений так не привязана.
        """
        for axis in (0, 1):
            along = 1 - axis
            row = self._run(shape, members, axis, step)
            places = _spread([_centre(m)[along] for m in row], step * _STEP_SHARE)
            if places >= 2 and self._accepted(row, samples) >= _ACCEPTED_ROW:
                return True
            if places >= _SERIES and sum(
                self._on_line(m, along, members, samples, step) for m in row
            ) >= _CROSS:
                return True
        return False

    @staticmethod
    def _run(
        shape: Polygon, members: Sequence[Polygon], axis: int, step: float,
    ) -> list[Polygon]:
        """Участок прямой через контур без разрывов: на ней координата axis постоянна."""
        centre, tol, along = _centre(shape)[axis], min(_half(shape)), 1 - axis
        line = sorted(
            (m for m in members if abs(_centre(m)[axis] - centre) <= tol),
            key=lambda m: _centre(m)[along],
        )
        runs: list[list[Polygon]] = []
        for member in line:
            if runs and _centre(member)[along] - _centre(runs[-1][-1])[along] <= _GAP_STEPS * step:
                runs[-1].append(member)
            else:
                runs.append([member])
        return next(run for run in runs if any(m is shape for m in run))

    @staticmethod
    def _accepted(run: Sequence[Polygon], samples: Sequence[Polygon]) -> int:
        kept = {id(m) for m in run}
        return sum(id(s) in kept for s in samples)

    def _on_line(
        self, shape: Polygon, axis: int, members: Sequence[Polygon],
        samples: Sequence[Polygon], step: float,
    ) -> bool:
        run = self._run(shape, members, axis, step)
        return (
            self._accepted(run, samples) >= _ACCEPTED_ROW
            or self._on_axis(shape, axis, step)
        )

    def _on_axis(self, shape: Polygon, axis: int, step: float) -> bool:
        """Центр в пределах полуширины от оси, и эта ось прочерчена у контура от самой сетки."""
        centre, half = _centre(shape), _half(shape)
        along = 1 - axis
        for grid in self._grids:
            for line in grid.lines[axis]:
                if (abs(centre[axis] - line) <= half[axis]
                        and self._drawn(axis, line, centre[along], step / 2)
                        and self._joined(grid, axis, line, centre[along], half[along], step)):
                    return True
        return False

    def _between_axes(self, shape: Polygon, axis: int, step: float) -> bool:
        """С обеих сторон от контура рядом прочерчены оси плана, и промежуток не больше шага ряда.

        Оси могут быть из разных сеток: между корпусами ячейку замыкают соседние. Образец легенды
        и таблица внутри ячейки не стоят — через них оси не чертят.
        """
        centre, half, along = _centre(shape), _half(shape), 1 - axis
        sides: list[list[float]] = [[], []]
        for grid in self._grids:
            for line in grid.lines[axis]:
                if (abs(line - centre[axis]) < _GAP_STEPS * step
                        and self._drawn(axis, line, centre[along], step / 2)
                        and self._joined(grid, axis, line, centre[along], half[along], step)):
                    sides[line > centre[axis]].append(line)
        below, above = sides
        return bool(below and above) and min(above) - max(below) <= _GAP_STEPS * step

    def _on_axis_strokes(self, axis: int, line: float) -> list[_Stroke]:
        """Все отрезки, прочерченные по прямой оси."""
        if self._segments is None:
            self._segments = [
                (
                    (item[1].x, item[1].y), (item[2].x, item[2].y), str(path.get("dashes") or ""),
                    (
                        round(float(path.get("width") or 0), 2),
                        tuple(round(float(v), 3) for v in path.get("color") or ()),
                    ),
                )
                for path in page_cache.drawings(self._page)
                for item in path["items"]
                if item[0] == "l"
            ]
        if (axis, line) not in self._strokes:
            found: list[_Stroke] = []
            for p, q, dashes, pen in self._segments:
                if abs(p[axis] - line) <= _AXIS_TOL_PT and abs(q[axis] - line) <= _AXIS_TOL_PT:
                    low, high = sorted((p[1 - axis], q[1 - axis]))
                    found.append((pen, low, high, _dash_pieces(low, high, p[1 - axis], dashes)))
            self._strokes[axis, line] = found
        return self._strokes[axis, line]

    def _axis_pieces(
        self, axis: int, line: float, pen: _Pen | None = None,
    ) -> list[tuple[float, float]]:
        """Прочерченное по прямой оси (всем или одним пером), слитое в непрерывные куски."""
        if (axis, line, pen) not in self._pieces:
            self._pieces[axis, line, pen] = _merged([
                piece
                for own, _, _, strokes in self._on_axis_strokes(axis, line)
                if pen is None or own == pen
                for piece in strokes
            ])
        return self._pieces[axis, line, pen]

    def _drawn(
        self, axis: int, line: float, at: float, reach: float, pen: _Pen | None = None,
    ) -> bool:
        """У контура прочерчен штрихпунктир: и покрытие, и точки между штрихами."""
        pieces = self._axis_pieces(axis, line, pen)
        low, high = at - reach, at + reach
        covered = sum(max(0., min(b, high) - max(a, low)) for a, b in pieces)
        return covered >= _AXIS_COVER * 2 * reach and _dots(pieces, low, high) >= _DOTS

    def _connected(
        self, axis: int, line: float, cross: Sequence[float], at: float, half: float,
        step: float,
    ) -> bool:
        """Линия доходит от крайней поперечной оси сетки до контура без длинных разрывов.

        Идти можно только пером, которое само даёт штрихпунктир у контура.
        """
        if not cross:
            return False
        if cross[0] <= at <= cross[-1]:
            return True
        # Обход всегда в сторону роста: ниже сетки координаты берутся с обратным знаком.
        sign = 1 if at > cross[-1] else -1
        edge = cross[-1] if sign > 0 else -cross[0]
        target = sign * at - half - _AXIS_BREAK * step
        return any(
            self._drawn(axis, line, at, step / 2, pen)
            and self._reach(axis, line, pen, sign, edge, step) >= target
            for pen in dict.fromkeys(s[0] for s in self._on_axis_strokes(axis, line))
        )

    def _reach(
        self, axis: int, line: float, pen: _Pen, sign: int, edge: float, step: float,
    ) -> float:
        """Докуда от крайней оси edge идёт перо без длинных разрывов, в координатах обхода.

        Сплошное длиннее шага сетки за крайней осью — размерная или выносная, а не ось.
        """
        def turned(low: float, high: float) -> tuple[float, float]:
            return (low, high) if sign > 0 else (-high, -low)

        pieces = [
            turned(*piece)
            for own, _, _, strokes in self._on_axis_strokes(axis, line)
            if own == pen
            for piece in strokes
        ]
        reached = edge
        for low, high in _without_solid([(max(a, edge), b) for a, b in pieces if b > edge], step):
            if low - reached > _AXIS_BREAK * step:
                break
            reached = max(reached, high)
        return reached

    def _look(self, shape: Polygon) -> _Look | None:
        key = shape.wkb
        if key not in self._looks:
            self._looks[key] = self._measure(shape)
        return self._looks[key]

    def _patch(self, shape: Polygon) -> _Patch:
        """Пиксели вокруг контура в родном растре вида или в рендере векторного листа."""
        x0, y0, x1, y1 = shape.bounds
        x0, y0, x1, y1 = x0 - 2, y0 - 2, x1 + 2, y1 + 2
        if self._raster is not None:
            if self._pixels is None:
                self._pixels = self._raster()
            array, left, top, rate = self._pixels
            i, j = max(0, int((x0 - left) * rate)), max(0, int((y0 - top) * rate))
            return _Patch(
                array[j:int((y1 - top) * rate) + 1, i:int((x1 - left) * rate) + 1], rate,
                lambda col, row: (left + (i + col + .5) / rate, top + (j + row + .5) / rate),
                lambda x, y: (math.floor((x - left) * rate) - i, math.floor((y - top) * rate) - j),
            )
        if self._display is None:
            self._display = self._page.get_displaylist(annots=False)
        rate = _VECTOR_RATE
        pix = self._display.get_pixmap(
            matrix=pymupdf.Matrix(rate, rate),
            clip=pymupdf.Rect(x0, y0, x1, y1) * self._page.rotation_matrix,
            alpha=False,
        )
        m, turn = self._page.derotation_matrix, self._page.rotation_matrix
        left_px, top_px = pix.x, pix.y

        def coords(col: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x, y = (left_px + col + .5) / rate, (top_px + row + .5) / rate
            return x * m.a + y * m.c + m.e, x * m.b + y * m.d + m.f

        def index(x: float, y: float) -> tuple[int, int]:
            u = x * turn.a + y * turn.c + turn.e
            v = x * turn.b + y * turn.d + turn.f
            return math.floor(u * rate) - left_px, math.floor(v * rate) - top_px

        samples = np.frombuffer(pix.samples, dtype=np.uint8)
        return _Patch(samples.reshape(pix.height, pix.width, pix.n), rate, coords, index)

    def _measure(self, shape: Polygon) -> _Look | None:
        """Доли заливки и штриха внутри, доля периметра под пером и ширина пера."""
        inner = shape.buffer(-_INSET_PT)
        if inner.is_empty:
            return None
        patch = self._patch(shape)
        height, width = patch.pixels.shape[:2]
        band = shape.buffer(_BAND_OUT_PT).difference(shape.buffer(-_BAND_IN_PT))
        shapely.prepare(inner)
        shapely.prepare(band)
        low, high = self._gray
        inside_px = fill_px = hatch_px = pen_px = 0
        for top in range(0, height, _STRIP_ROWS):
            gray, x, y = patch.window(slice(top, top + _STRIP_ROWS), slice(0, width))
            inside = gray[intersects_xy(inner, x, y)]
            inside_px += inside.size
            fill_px += int(((inside >= low) & (inside <= high)).sum())
            hatch_px += int((inside < low).sum())
            dark = gray < _PEN_GRAY
            pen_px += int(intersects_xy(band, x[dark], y[dark]).sum())
        if not inside_px:
            return None
        rate = patch.rate
        pen = pen_px / rate**2 / shape.exterior.length
        ring = shape.exterior
        points = shapely.get_coordinates(
            shapely.line_interpolate_point(ring, np.arange(0., ring.length, .5))
        )
        # Перо на расстоянии не больше пункта от контура: смотрим только окно у точки.
        near = math.ceil(rate) + 1
        hits = 0
        for px, py in points.tolist():
            col, row = patch.index(px, py)
            left, up = max(0, col - near), max(0, row - near)
            gray, x, y = patch.window(
                slice(up, max(up, row + near + 1)), slice(left, max(left, col + near + 1))
            )
            hits += bool(
                ((gray < _PEN_GRAY) & (np.abs(x - px) <= 1) & (np.abs(y - py) <= 1)).any()
            )
        outline = hits / len(points)
        fill, hatch = fill_px / inside_px, hatch_px / inside_px
        # Пустое место в тайлах (например, конструкция нарисована вектором поверх) не сравнимо.
        if fill < _FILL_TOL and hatch < .01 and outline < .5:
            return None
        return _Look(fill, hatch, outline, float(pen))
