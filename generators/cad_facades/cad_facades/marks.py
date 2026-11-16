"""Отметки вида фасада и вертикальная привязка `z(мм) = z0 − (y − y0)·k`.

Отметка — текст по `mark_regex` («+12,350», «±0,000», «-0,300»). Уровень отметки — острие её знака,
а не текст: текст стоит на полке над треугольником, на 1:100 разница — сотни миллиметров. Острие —
общая вершина двух коротких наклонных отрезков (`tip_seg_*`, угол `tip_angle_*`), расходящихся в
разные стороны по x и в одну сторону по y, не дальше `tip_reach_pt` от текста. Знака в векторах нет
(растровый фасад, знак нарисован картинкой) — у отметки нет острия, её уровень известен только
числом.

Привязка — по острию: перебор пар отметок, масштаб `k` (мм на пт) в пределах `scale_*_mm_per_pt`,
самая большая группа согласных отметок (отклонение не больше `fit_tol_mm`), затем наименьшие
квадраты по ней. Абсолютные отметки («127,140» рядом с «+0,230») и отметки других видов выпадают как
несогласные. Согласных не меньше `fit_min_marks` — `fitted`, две — `weak`, иначе по острию привязки
нет; тогда, если чисел хватает, привязка по низу текста — `text_only` (только для порядка этажей,
окна по ней не строятся).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cad_facades.extract import Box, PageData, Seg, Word
from cad_facades.params import Params


@dataclass(frozen=True, slots=True)
class Mark:
    value_mm: int
    text: str
    box: Box
    tip_y: float | None
    tip_x: float | None


@dataclass(frozen=True, slots=True)
class Fit:
    status: str  # fitted | weak | text_only | none
    k: float | None  # мм на пт
    y0: float | None
    z0: float | None
    residual_mm: float | None
    used: tuple[int, ...]

    def z(self, y: float) -> float | None:
        if self.k is None or self.y0 is None or self.z0 is None:
            return None
        return self.z0 - (y - self.y0) * self.k

    def y(self, z: float) -> float | None:
        if self.k is None or self.y0 is None or self.z0 is None:
            return None
        return self.y0 + (self.z0 - z) / self.k


NO_FIT = Fit("none", None, None, None, None, ())


def parse_value(text: str) -> int | None:
    m = re.fullmatch(r"([+\-±−]?)\s*(\d{1,3})[.,](\d{3})", text)
    if not m:
        return None
    value = int(m.group(2)) * 1000 + int(m.group(3))
    return -value if m.group(1) in ("-", "−") else value


class SegIndex:
    """Сетка коротких наклонных отрезков листа для поиска острия знака отметки."""

    def __init__(self, segs: Sequence[Seg], p: Params) -> None:
        self.cell = max(p.num("tip_reach_pt"), 1.0)
        lo, hi = p.num("tip_seg_min_pt"), p.num("tip_seg_max_pt")
        amin, amax = p.num("tip_angle_min_deg"), p.num("tip_angle_max_deg")
        self._grid: dict[tuple[int, int], list[Seg]] = {}
        for s in segs:
            if not lo <= s.length <= hi:
                continue
            a = s.angle_deg()
            tilt = min(a, 180.0 - a)
            if not amin <= tilt <= amax:
                continue
            for x, y in ((s.x0, s.y0), (s.x1, s.y1)):
                key = (int(x / self.cell), int(y / self.cell))
                bucket = self._grid.setdefault(key, [])
                if not bucket or bucket[-1] is not s:
                    bucket.append(s)

    def near(self, box: Box) -> list[Seg]:
        found: dict[int, Seg] = {}
        for gx in range(int(box.x0 / self.cell), int(box.x1 / self.cell) + 1):
            for gy in range(int(box.y0 / self.cell), int(box.y1 / self.cell) + 1):
                for s in self._grid.get((gx, gy), ()):
                    found[id(s)] = s
        return list(found.values())


def _tip(text_box: Box, index: SegIndex, p: Params) -> tuple[float, float] | None:
    reach = p.num("tip_reach_pt")
    join = p.num("tip_join_pt")
    segs = index.near(text_box.grow(reach))
    best: tuple[float, float, float] | None = None
    for i, a in enumerate(segs):
        for b in segs[i + 1 :]:
            for pa, oa in (((a.x0, a.y0), (a.x1, a.y1)), ((a.x1, a.y1), (a.x0, a.y0))):
                for pb, ob in (((b.x0, b.y0), (b.x1, b.y1)), ((b.x1, b.y1), (b.x0, b.y0))):
                    if math.dist(pa, pb) > join:
                        continue
                    px, py = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
                    if (oa[0] - px) * (ob[0] - px) >= 0 or (oa[1] - py) * (ob[1] - py) <= 0:
                        continue
                    dist = text_box.gap(Box(px, py, px, py))
                    if dist <= reach and (best is None or dist < best[0]):
                        best = (dist, px, py)
    return None if best is None else (best[1], best[2])


def _merge_sign(words: Sequence[Word]) -> list[tuple[str, Box]]:
    """Слова-отметки; знак «+»/«−» отдельным словом слева на той же строке приклеивается."""
    out: list[tuple[str, Box]] = []
    for i, w in enumerate(words):
        text = w.text.replace("−", "-")
        if text in ("+", "-", "±") or not re.search(r"\d", text):
            continue
        box = w.box
        if i > 0:
            prev = words[i - 1]
            same_line = (prev.block, prev.line) == (w.block, w.line)
            if same_line and prev.text in ("+", "-", "±", "−") and w.box.x0 - prev.box.x1 < 3:
                text = prev.text.replace("−", "-") + text
                box = Box(
                    prev.box.x0, min(prev.box.y0, w.box.y0), w.box.x1, max(prev.box.y1, w.box.y1)
                )
        out.append((text, box))
    return out


def read_marks(
    page: PageData, owns: Callable[[float, float], bool], index: SegIndex, p: Params
) -> list[Mark]:
    mark_re = re.compile(p.text("mark_regex"))
    words = [w for w in page.words if owns(w.box.cx, w.box.cy)]
    out: list[Mark] = []
    for text, box in _merge_sign(words):
        if not mark_re.fullmatch(text):
            continue
        value = parse_value(text)
        if value is None:
            continue
        tip = _tip(box, index, p)
        out.append(
            Mark(value, text, box, None if tip is None else tip[1], None if tip is None else tip[0])
        )
    out.sort(key=lambda m: (m.box.cy, m.box.x0))
    return out


def _consensus(points: Sequence[tuple[float, float]], p: Params) -> tuple[list[int], float] | None:
    """Индексы самой большой согласной группы и её масштаб k (мм на пт)."""
    kmin, kmax = p.num("scale_min_mm_per_pt"), p.num("scale_max_mm_per_pt")
    tol = p.num("fit_tol_mm")
    best: tuple[int, float, list[int], float] | None = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            (yi, vi), (yj, vj) = points[i], points[j]
            if abs(yj - yi) < 1e-6:
                continue
            k = (vi - vj) / (yj - yi)
            if not kmin <= k <= kmax:
                continue
            inliers = [n for n, (y, v) in enumerate(points) if abs(vi - (y - yi) * k - v) <= tol]
            spread = sum(abs(vi - (points[n][0] - yi) * k - points[n][1]) for n in inliers)
            key = (len(inliers), -spread)
            if best is None or key > (best[0], best[1]):
                best = (len(inliers), -spread, inliers, k)
    return None if best is None else (best[2], best[3])


def _lsq(points: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
    """z = z0 − (y − y0)·k по наименьшим квадратам; y0 — средний y. Возвращает k, y0, z0."""
    n = len(points)
    my = sum(y for y, _ in points) / n
    mv = sum(v for _, v in points) / n
    sxx = sum((y - my) ** 2 for y, _ in points)
    sxy = sum((y - my) * (v - mv) for y, v in points)
    return -sxy / sxx, my, mv


def fit(marks: Sequence[Mark], p: Params) -> Fit:
    tipped = [(i, m) for i, m in enumerate(marks) if m.tip_y is not None]
    status_by_tip = _fit_points([(m.tip_y or 0.0, float(m.value_mm)) for _, m in tipped], p)
    if status_by_tip is not None:
        status, k, y0, z0, res, used = status_by_tip
        return Fit(status, k, y0, z0, res, tuple(tipped[u][0] for u in used))
    by_text = _fit_points([(m.box.y1, float(m.value_mm)) for m in marks], p)
    if by_text is not None:
        _, k, y0, z0, res, used = by_text
        return Fit("text_only", k, y0, z0, res, tuple(used))
    return NO_FIT


def _fit_points(
    points: Sequence[tuple[float, float]], p: Params
) -> tuple[str, float, float, float, float, list[int]] | None:
    if len(points) < 2:
        return None
    found = _consensus(points, p)
    if found is None:
        return None
    used, _ = found
    if len(used) < 2:
        return None
    chosen = [points[i] for i in used]
    k, y0, z0 = _lsq(chosen)
    if not p.num("scale_min_mm_per_pt") <= k <= p.num("scale_max_mm_per_pt"):
        return None
    residual = max(abs(z0 - (y - y0) * k - v) for y, v in chosen)
    status = "fitted" if len(used) >= p.count("fit_min_marks") else "weak"
    return status, k, y0, z0, residual, used
