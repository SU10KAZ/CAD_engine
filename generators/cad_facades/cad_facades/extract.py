"""Векторы и текст страницы в системе отображаемой страницы (пт, начало — левый верхний угол).

PyMuPDF отдаёт пути и слова в системе неповёрнутой страницы; при `/Rotate` всё переводится матрицей
`page.rotation_matrix`. Растр страницы не читается: у изображений берётся только габарит (доля вида,
закрытая картинкой, решает, векторный вид или растровый).

Ловушка PyMuPDF: габарит строго горизонтального или вертикального отрезка — пустой прямоугольник, и
`Rect.intersects` для него всегда ложь. Поэтому все проверки попадания здесь — по координатам.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pymupdf
from numpy.typing import NDArray

from cad_facades.params import Params

Pt = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def grow(self, d: float) -> Box:
        return Box(self.x0 - d, self.y0 - d, self.x1 + d, self.y1 + d)

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def gap(self, other: Box) -> float:
        """Расстояние между прямоугольниками (0 — пересекаются или касаются)."""
        dx = max(other.x0 - self.x1, self.x0 - other.x1, 0.0)
        dy = max(other.y0 - self.y1, self.y0 - other.y1, 0.0)
        return math.hypot(dx, dy)

    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)

    def overlap(self, other: Box) -> float:
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        return w * h if w > 0 and h > 0 else 0.0


def union(boxes: Iterable[Box]) -> Box:
    items = list(boxes)
    return Box(
        min(b.x0 for b in items),
        min(b.y0 for b in items),
        max(b.x1 for b in items),
        max(b.y1 for b in items),
    )


@dataclass(frozen=True, slots=True)
class Seg:
    """Отрезок пути: концы, цвет обводки (у заливки — цвет заливки) и признак заливки."""

    x0: float
    y0: float
    x1: float
    y1: float
    color: tuple[float, float, float] | None
    filled: bool

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    def angle_deg(self) -> float:
        """Угол к горизонтали листа, 0..180 (ось y вверх)."""
        return math.degrees(math.atan2(-(self.y1 - self.y0), self.x1 - self.x0)) % 180.0


@dataclass(frozen=True, slots=True)
class Circle:
    cx: float
    cy: float
    d: float


@dataclass(frozen=True, slots=True)
class Word:
    box: Box
    text: str
    block: int
    line: int


@dataclass(frozen=True, slots=True)
class Span:
    """Фрагмент текста одного шрифта: нужен размер (индекс секции у марки оси — мельче)."""

    box: Box
    text: str
    size: float


@dataclass(frozen=True, slots=True)
class TextLine:
    box: Box
    text: str
    words: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class _Arc:
    """Кусок кружка, нарисованного несколькими путями (328: две полудуги)."""

    box: Box
    points: tuple[Pt, ...]
    n_line: int
    n_curve: int


def _arc(items: Sequence[Sequence[object]], rect: Box, p: Params) -> _Arc | None:
    if not items or any(it[0] not in ("l", "c") for it in items):
        return None
    if not any(it[0] == "c" for it in items):
        return None
    if max(rect.w, rect.h) > p.num("axis_bubble_max_d_pt"):
        return None
    n_line = sum(1 for it in items if it[0] == "l")
    points = tuple(pt for it in items for pt in _item_points(it))
    return _Arc(rect, points, n_line, len(items) - n_line)


def _circles_from_arcs(arcs: Sequence[_Arc], p: Params) -> list[Circle]:
    """Кружки из соседних дуг: дуги с касающимися габаритами склеиваются, итог — по `_round`."""
    parent = list(range(len(arcs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(arcs)), key=lambda i: arcs[i].box.x0)
    for n, i in enumerate(order):
        a = arcs[i].box
        for j in order[n + 1 :]:
            b = arcs[j].box
            if b.x0 > a.x1 + 0.5:
                break
            if a.gap(b) <= 0.5:
                parent[find(j)] = find(i)
    groups: dict[int, list[_Arc]] = {}
    for i in range(len(arcs)):
        groups.setdefault(find(i), []).append(arcs[i])
    out: list[Circle] = []
    for group in groups.values():
        if len(group) < 2:
            continue
        box = union(a.box for a in group)
        points = [pt for a in group for pt in a.points]
        n_line = sum(a.n_line for a in group)
        circle = _round(points, box, n_line, sum(a.n_curve for a in group), p)
        if circle is not None:
            out.append(circle)
    return out


@dataclass
class PageData:
    index: int
    width: float
    height: float
    cell: float = 4.0
    # Занятость листа путями и картинками по сетке `cell` пт (без рамки листа и крупных путей)
    occ: NDArray[np.bool_] = field(default_factory=lambda: np.zeros((1, 1), dtype=np.bool_))
    segs: list[Seg] = field(default_factory=list)
    images: list[Box] = field(default_factory=list)
    circles: list[Circle] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    lines: list[TextLine] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)

    def norm(self, box: Box) -> list[float]:
        """Прямоугольник в долях отображаемой страницы, как `bbox` у разрезов."""
        return [
            round(box.x0 / self.width, 5),
            round(box.y0 / self.height, 5),
            round(box.x1 / self.width, 5),
            round(box.y1 / self.height, 5),
        ]


class _Mapper:
    def __init__(self, page: pymupdf.Page) -> None:
        self._rot = bool(page.rotation)
        self._m = page.rotation_matrix

    def pt(self, x: float, y: float) -> Pt:
        if not self._rot:
            return x, y
        p = pymupdf.Point(x, y) * self._m
        return float(p.x), float(p.y)

    def box(self, x0: float, y0: float, x1: float, y1: float) -> Box:
        if not self._rot:
            return Box(x0, y0, x1, y1)
        a, b = self.pt(x0, y0), self.pt(x1, y1)
        return Box(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


def _color(raw: object) -> tuple[float, float, float] | None:
    if not isinstance(raw, Sequence) or len(raw) < 3:
        return None
    values = [float(cast(float, v)) for v in raw[:3]]
    return values[0], values[1], values[2]


def _xy(raw: object) -> Pt:
    seq = cast(Sequence[float], raw)
    return float(seq[0]), float(seq[1])


def _item_points(item: Sequence[object]) -> list[Pt]:
    """Вершины элемента пути в системе неповёрнутой страницы (для «c» — концы кривой)."""
    op = item[0]
    if op == "l":
        return [_xy(item[1]), _xy(item[2])]
    if op == "c":
        return [_xy(item[1]), _xy(item[4])]
    if op == "re":
        x0, y0, x1, y1 = (float(v) for v in cast(Sequence[float], item[1]))
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    if op == "qu":
        quad = cast(Sequence[object], item[1])
        pts = [_xy(q) for q in quad]
        # quad: ul, ur, ll, lr — обход ul, ur, lr, ll
        return [pts[0], pts[1], pts[3], pts[2], pts[0]]
    return []


def _circle(items: Sequence[Sequence[object]], rect: Box, p: Params) -> Circle | None:
    """Замкнутый почти круговой путь подходящего диаметра (кружок марки оси)."""
    if not items or any(it[0] not in ("l", "c") for it in items):
        return None
    n_line = sum(1 for it in items if it[0] == "l")
    points = [pt for it in items for pt in _item_points(it)]
    if math.dist(points[0], points[-1]) > 0.05 * (rect.w + rect.h) / 2:
        return None
    return _round(points, rect, n_line, len(items) - n_line, p)


def _round(points: Sequence[Pt], rect: Box, n_line: int, n_curve: int, p: Params) -> Circle | None:
    """Вершины лежат на окружности, вписанной в габарит, и габарит — квадрат подходящего размера."""
    w, h = rect.w, rect.h
    d = (w + h) / 2
    if not p.num("axis_bubble_min_d_pt") <= d <= p.num("axis_bubble_max_d_pt"):
        return None
    if abs(w - h) > p.num("axis_square_tol") * max(w, h):
        return None
    if n_line < p.count("axis_min_segments") and n_curve < p.count("axis_min_beziers"):
        return None
    cx, cy, r = rect.cx, rect.cy, d / 2
    tol = p.num("axis_circle_dev") * r
    if any(abs(math.dist(pt, (cx, cy)) - r) > tol for pt in points):
        return None
    return Circle(cx, cy, d)


def read_page(page: pymupdf.Page, index: int, p: Params) -> PageData:
    """Отрезки, габариты путей и картинок, кружки, слова и строки текста страницы."""
    mapper = _Mapper(page)
    width, height = float(page.rect.width), float(page.rect.height)
    cell = p.num("view_grid_pt")
    data = PageData(index=index, width=width, height=height, cell=cell)
    data.occ = np.zeros((math.ceil(height / cell) + 1, math.ceil(width / cell) + 1), dtype=np.bool_)
    big = p.num("view_big_item_ratio")
    seg_min = p.num("seg_min_pt")
    arcs: list[_Arc] = []

    def mark(box: Box) -> None:
        if box.w > big * width or box.h > big * height:
            return
        r0, r1 = max(int(box.y0 / cell), 0), max(int(box.y1 / cell), 0)
        c0, c1 = max(int(box.x0 / cell), 0), max(int(box.x1 / cell), 0)
        data.occ[r0 : r1 + 1, c0 : c1 + 1] = True

    for drawing in cast(list[dict[str, object]], page.get_cdrawings()):
        raw_rect = cast(Sequence[float], drawing["rect"])
        mark(mapper.box(*(float(v) for v in raw_rect[:4])))
        items = cast(Sequence[Sequence[object]], drawing.get("items") or ())
        kind = str(drawing.get("type") or "")
        stroked = "s" in kind
        color = _color(drawing.get("color")) if stroked else _color(drawing.get("fill"))
        raw_box = Box(*(float(v) for v in raw_rect[:4]))
        if stroked and (circle := _circle(items, raw_box, p)) is not None:
            cx, cy = mapper.pt(circle.cx, circle.cy)
            data.circles.append(Circle(cx, cy, circle.d))
            continue
        if stroked and (arc := _arc(items, raw_box, p)) is not None:
            arcs.append(arc)
        for item in items:
            if item[0] == "c":
                continue
            pts = _item_points(item)
            for a, b in itertools.pairwise(pts):
                if math.dist(a, b) < seg_min:
                    continue
                (x0, y0), (x1, y1) = mapper.pt(*a), mapper.pt(*b)
                data.segs.append(Seg(x0, y0, x1, y1, color, not stroked))
    for circle in _circles_from_arcs(arcs, p):
        cx, cy = mapper.pt(circle.cx, circle.cy)
        data.circles.append(Circle(cx, cy, circle.d))
    for info in cast(list[dict[str, object]], page.get_image_info()):
        x0, y0, x1, y1 = (float(v) for v in cast(Sequence[float], info["bbox"])[:4])
        image = mapper.box(x0, y0, x1, y1)
        data.images.append(image)
        mark(image)
    for raw in cast(list[Sequence[object]], page.get_text("words")):
        x0, y0, x1, y1 = (float(cast(float, v)) for v in raw[:4])
        data.words.append(
            Word(
                mapper.box(x0, y0, x1, y1),
                str(raw[4]),
                int(cast(int, raw[5])),
                int(cast(int, raw[6])),
            )
        )
    data.lines = text_lines(data.words)
    text_dict = cast(dict[str, object], page.get_text("dict"))
    for block in cast(list[dict[str, object]], text_dict.get("blocks") or []):
        for line in cast(list[dict[str, object]], block.get("lines") or []):
            for span in cast(list[dict[str, object]], line.get("spans") or []):
                text = str(span.get("text") or "").strip()
                if not text:
                    continue
                x0, y0, x1, y1 = (float(v) for v in cast(Sequence[float], span["bbox"])[:4])
                size = float(cast(float, span.get("size") or 0.0))
                data.spans.append(Span(mapper.box(x0, y0, x1, y1), text, size))
    return data


def text_lines(words: Sequence[Word]) -> list[TextLine]:
    """Строки текста по блоку и строке PyMuPDF, слова в порядке слева направо."""
    grouped: dict[tuple[int, int], list[Word]] = {}
    for word in words:
        grouped.setdefault((word.block, word.line), []).append(word)
    out: list[TextLine] = []
    for items in grouped.values():
        items.sort(key=lambda w: w.box.x0)
        out.append(
            TextLine(union(w.box for w in items), " ".join(w.text for w in items), tuple(items))
        )
    return out
