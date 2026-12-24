"""Векторные марки составных осей. Только диагностический поиск внутри вида."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import pairwise

import pymupdf

from cad_monolith.axes import GOST_AXIS_LETTERS, Axes, DashTracks, Window, Word
from cad_monolith.params import Params


@dataclass(frozen=True)
class Bubble:
    x: float
    y: float
    radius: float


def circles(drawings: Iterable[Mapping[str, object]]) -> list[Bubble]:
    """Четыре замкнутые четверти окружности; одного квадратного bbox недостаточно."""
    result = []
    for path in drawings:
        items, box = path.get("items"), path.get("rect")
        if (path.get("type") not in ("s", "fs") or not isinstance(box, pymupdf.Rect)
                or not isinstance(items, list) or len(items) != 4
                or any(it[0] != "c" for it in items)):
            continue
        radius = box.width / 2
        if radius <= 0 or abs(box.height - box.width) > 0.04 * radius:
            continue
        x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        for i, (_, a, b, c, d) in enumerate(items):
            # Проверяем стыки, длину хорды и радиус в начале и середине кубики.
            mx = (a.x + 3*b.x + 3*c.x + d.x) / 8
            my = (a.y + 3*b.y + 3*c.y + d.y) / 8
            if (math.dist(a, items[i-1][-1]) > 0.02 * radius
                    or abs(math.dist(a, d) / radius - math.sqrt(2)) > 0.04
                    or abs(math.hypot(a.x-x, a.y-y) / radius - 1) > 0.02
                    or abs(math.hypot(mx-x, my-y) / radius - 1) > 0.02):
                break
        else:
            result.append(Bubble(x, y, radius))
    return result


type Marks = dict[str, list[Bubble]]


@dataclass
class Evidence:
    marks: Marks
    used: list[str] = field(default_factory=list)
    confirmed: set[str] = field(default_factory=set)
    periodic: list[str] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def diagnostics(self, ws: list[Word]) -> dict[str, object]:
        if not (self.used or self.warnings):
            return {}
        restored = sorted(self.confirmed.intersection(self.restored))
        repeats = [f"{label}: повтор подписи, выбран ряд у края плана" for label in restored
                   if sum(w[4] == label for w in ws) > 1]
        return {
            "circle_marks": sorted(self.used),
            "line_confirmed_marks": sorted(self.confirmed),
            "periodic_marks": sorted(self.periodic),
            "recovered_letters": restored,
            "marker_warnings": self.warnings + repeats,
        }


def region_marks(ws: list[Word], rings: list[Bubble], clip: Window) -> Marks:
    """Ровно одна окружность подходящего размера вокруг подписи, целиком внутри ROI."""
    left, top, right, bottom = clip
    visible = [r for r in rings if left <= r.x-r.radius and r.x+r.radius <= right
               and top <= r.y-r.radius and r.y+r.radius <= bottom]
    marks: Marks = defaultdict(list)
    for x0, y0, x1, y1, label in ws:
        if "/" not in label:
            continue
        x, y = (x0+x1)/2, (y0+y1)/2
        size = max(x1-x0, y1-y0)
        matches = {r for r in visible if 0.4*r.radius <= size <= 2.4*r.radius
                   and math.hypot(r.x-x, r.y-y) <= 0.45*r.radius}
        if len(matches) == 1:
            marks[label].append(matches.pop())
    return marks


def _ordered(values: list[float]) -> bool:
    return len(values) >= 2 and (all(a < b for a, b in pairwise(values))
                                 or all(a > b for a, b in pairwise(values)))


def _edge_rows(marks: Marks, suffix: str, rot: int, p: Params) -> list[Axes]:
    """Резерв: строгий ряд цифр и ступенчатый ряд букв за одним краем плана."""
    digits: list[tuple[int, float, float, float]] = []
    letters: list[tuple[str, float, float, float]] = []
    for label, rings in marks.items():
        head, _, tail = label.partition("/")
        if tail != suffix:
            continue
        for r in rings:
            x, y = (r.y, r.x) if rot == 90 else (r.x, r.y)
            if (head.isascii() and head.isdigit() and len(head) <= 2
                    and 1 <= int(head) <= p.count("axis_digit_max") and str(int(head)) == head):
                digits.append((int(head), x, y, r.radius))
            elif len(head) == 1 and head in GOST_AXIS_LETTERS:
                letters.append((head, x, y, r.radius))
    if len(digits) < 4 or len(letters) < 4:
        return []
    radius = statistics.median(r for _, _, _, r in digits)
    gap = p.num("axis_letter_cluster_gap_pt")
    results: list[Axes] = []
    for edge in sorted({y for _, _, y, _ in digits}):
        row = [(n, x) for n, x, y, r in digits if abs(y-edge) <= p.num("axis_row_bin_pt")
               and abs(r-radius) <= radius*0.1]
        xs = dict(row)
        if len(xs) < 4 or len(row) != len(xs) or not _ordered([xs[n] for n in sorted(xs)]):
            continue
        for sign in (-1, 1):
            outer = max(sign*x for x in xs.values())
            side = [(ch, x, y) for ch, x, y, r in letters if sign*x > outer
                    and abs(r-radius) <= radius*0.1]
            if len(side) < 4:
                continue
            # Допускаем вынос до четырёх диаметров от ряда, без цепочки смещений.
            first = min(sign*x for _, x, _ in side)
            group = [(ch, x, y) for ch, x, y in side if sign*x-first <= 8*radius]
            ys = {ch: y for ch, _, y in group}
            order = [ch for ch in GOST_AXIS_LETTERS if ch in ys]
            if (len(ys) < 4 or len(ys) != len(group) or not _ordered([ys[k] for k in order])
                    or any(GOST_AXIS_LETTERS.index(b)-GOST_AXIS_LETTERS.index(a) != 1
                           for a, b in pairwise(order))
                    or min(ys.values()) <= edge <= max(ys.values())):
                continue
            # Одна основная колонка и внутренний вынос или две пары (2+2).
            support = [sum(abs(x-other) <= gap for _, other, _ in group) for _, x, _ in group]
            if min(support) < 2 and (max(support) < 3 or support.count(1) > 1):
                continue
            results.append(Axes(xs, ys, [edge], sorted({x for _, x, _ in group}),
                                adaptive_fallback=True, rotation_deg=rot, building_suffix=suffix,
                                x_labels={n: f"{n}/{suffix}" for n in xs},
                                y_labels={ch: f"{ch}/{suffix}" for ch in ys}))
    return results


def recover(marks: Marks, p: Params, original: Axes | None = None) -> Axes | None:
    """Добавлять только внутренние пропуски; конкурирующие решения не усреднять."""
    if original and not original.building_suffix:
        return original
    choices: list[Axes] = []
    for suffix in sorted({s.partition("/")[2] for s in marks}):
        if not (1 <= len(suffix) <= 3 and suffix.isalnum()):
            continue
        if original and suffix != original.building_suffix:
            continue
        for rotation in ((original.rotation_deg,) if original else (0, 90)):
            for grid in _edge_rows(marks, suffix, rotation, p):
                if original:
                    old = original.y_by_let
                    if not old.keys() < grid.y_by_let.keys() or not old:
                        continue
                    tol = p.num("axis_pick_tol_pt")
                    if (grid.x_by_num.keys() != original.x_by_num.keys()
                            or any(abs(grid.x_by_num[n]-x) > tol
                                   for n, x in original.x_by_num.items())
                            or any(abs(grid.y_by_let[k]-y) > tol for k, y in old.items())):
                        continue
                    extra = {k: v for k, v in grid.y_by_let.items() if k not in old}
                    if not all(min(old.values()) < v < max(old.values()) for v in extra.values()):
                        continue
                    grid = replace(original, y_by_let=old | extra, y_labels=grid.y_labels)
                if not any((g.rotation_deg, g.x_labels, g.y_labels, g.x_by_num, g.y_by_let)
                           == (grid.rotation_deg, grid.x_labels, grid.y_labels,
                               grid.x_by_num, grid.y_by_let) for g in choices):
                    choices.append(grid)
    return choices[0] if len(choices) == 1 else original


def _periodic(segments: set[tuple[float, float]], resolution: float,
              extent: tuple[float, float]) -> bool:
    """Цепочка одинаковых неперекрывающихся штрихов на большей части сетки."""
    lo, hi = extent
    seq = sorted((a, length) for a, length in segments if a < hi and a+length > lo)
    if len(seq) < 8 or hi <= lo:
        return False
    typical = statistics.median(length for _, length in seq)
    starts = [a for a, length in seq if abs(length-typical) <= resolution]
    if len(starts) < 8:
        return False
    pitch = statistics.median(b-a for a, b in pairwise(starts))
    if not typical+resolution < pitch <= 3*typical:
        return False
    first = 0
    for i, (a, b) in enumerate(pairwise(starts), 1):
        if abs(b-a-pitch) > resolution:
            first = i
        if i-first >= 7 and min(hi, b+typical)-max(lo, starts[first]) >= .75*(hi-lo):
            return True
    return False


def crossing_dashes(segments: set[tuple[float, float]], resolution: float,
                    extent: tuple[float, float]) -> bool:
    """Короткая ось небольшого плана: ровная цепочка штрихов через всю сетку.

    Крайние штрихи обрезаны где угодно, внутренние равны между собой, зазоры тоже.
    """
    lo, hi = extent
    before = [q for q in segments if q[0] <= lo]
    after = [q for q in segments if sum(q) >= hi]
    if hi <= lo or not before or not after:
        return False
    seq = sorted(q for q in segments if max(before) <= q <= min(after))
    if len(seq) < 4:
        return False
    inner = [length for _, length in seq[1:-1]]
    gaps = [b-a-length for (a, length), (b, _) in pairwise(seq)]
    return (max(inner)-min(inner) <= resolution and max(gaps)-min(gaps) <= resolution
            and min(gaps) > 0 and max(gaps) < min(inner))


def refine(grid: Axes, evidence: Evidence, x: dict[int, float], y: dict[str, float],
           p: Params, matched: set[str], tracks: DashTracks) -> None:
    """Уточнить только привязанные к слову позиции. В остальных случаях остаётся snap_axes."""
    resolution = 1/p.num("axis_snap_round_div")
    for digit in (True, False):
        project_y = digit == (grid.rotation_deg == 90)
        for label, text, target in (
            [(grid.digit_label(n), v, n) for n, v in grid.x_by_num.items()] if digit else
            [(grid.letter_label(k), v, k) for k, v in grid.y_by_let.items()]
        ):
            coords = [r.y if project_y else r.x for r in evidence.marks.get(label, [])]
            close = [v for v in coords if abs(v-text) <= p.num("axis_pick_tol_pt")]
            if coords and max(coords)-min(coords) > resolution:
                evidence.warnings.append(f"{label}: разные центры одноимённых марок")
            if not close or max(close)-min(close) > resolution:
                matched.discard(label)
                continue
            center = statistics.median(close)
            if isinstance(target, int):
                line = x[target]
                x[target] = center
            else:
                line = y[target]
                y[target] = center
            if label not in matched or abs(line-center) > resolution:
                cross = grid.y_by_let.values() if digit else grid.x_by_num.values()
                extent = (min(cross), max(cross))
                periodic = {pos for (horizontal, pos, _), segments in tracks.items()
                            if horizontal == project_y and abs(pos-center) <= resolution
                            and _periodic(segments, resolution, extent)}
                if len(periodic) == 1:
                    matched.add(label)
                    evidence.periodic.append(label)
                    line = periodic.pop()
            if label in matched and abs(line-center) > resolution:
                matched.discard(label)
                evidence.warnings.append(
                    f"{label}: линия и центр расходятся на {abs(line-center):.2f} pt"
                )
            if label not in evidence.restored or label in matched:
                evidence.used.append(label)
    for ch in list(y):
        name = grid.letter_label(ch)
        if name in evidence.restored and name not in matched:
            del y[ch]
            evidence.warnings.append(f"{name}: вынос без подтверждающей линии, марка исключена")
    evidence.confirmed.update(matched)
