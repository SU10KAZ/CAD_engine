"""Вид с собственным заголовком: на листе рядом стоят план плиты и план вертикалей.

Тип такого вида называет его заголовок, а не штамп листа. Легенды у видов нет, поэтому тон
заливки доказывают марки: у пятен вертикалей стоят «К12» или «Ст3», по одной на пятно.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

import pymupdf
from shapely import STRtree
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint

_TITLE: Final = re.compile(r"\bсхема\s+расположения\b")
_KINDS: Final = (
    ("vertical", re.compile(r"\bвертикальн\w+\s+несущ\w+\s+конструкц")),
    ("horizontal", re.compile(r"\bгоризонтальн\w+\s+несущ\w+\s+конструкц")),
    (
        "combined",
        re.compile(r"\bрасположения\s+несущ\w+\s+конструкц\w+\b(?!\s+(?:покрыт|перекрыт))"),
    ),
    ("foundation", re.compile(r"\bфундамент")),
    ("horizontal", re.compile(r"\b(?:плит\w+|конструкц\w+|расположения)\s+(?:покрыт|перекрыт)")),
)
# Заголовок крупнее марок и размеров и стоит у верхнего края рамки вида.
_TITLE_SIZE: Final = 1.35
_ABOVE_PT: Final = 60.0
_BELOW_PT: Final = 170.0
_LINE_STEP: Final = 2.0
_UPRIGHT_MARK: Final = re.compile(r"^(?:К|Ст|Пм?)\d{1,3}[а-я]?$")
_MARK_PT: Final = 25.0
_THICKNESS: Final = re.compile(r"^t\s*=\s*\d{3,4}$")
_PLATE_MARK_PT: Final = 40.0
# Доля пятен тона с маркой рядом; остальные пятна уходят в спорные.
_MARKED: Final = 0.7
_MIN_SHAPES: Final = 3
_MIN_SIDE_MM: Final = 140.0


def view_kind(page: pymupdf.Page, win: Window) -> str | None:
    """Тип вида по единственному заголовку «Схема расположения …» у его верхнего края."""
    view = pymupdf.Rect(win) * page.rotation_matrix
    view.normalize()
    lines: list[tuple[pymupdf.Rect, float, str]] = []
    sizes: list[float] = []
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = " ".join("".join(s["text"] for s in line["spans"]).split())
            if not text:
                continue
            size = max(s["size"] for s in line["spans"])
            rect = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
            rect.normalize()
            middle = (rect.x0 + rect.x1) / 2
            if view.x0 <= middle <= view.x1:
                sizes.append(size)
                if view.y0 - _ABOVE_PT < rect.y0 < view.y0 + _BELOW_PT:
                    lines.append((rect, size, text))
    if not sizes:
        return None
    common = sorted(sizes)[len(sizes) // 2]
    heads = sorted(
        (item for item in lines if item[1] >= _TITLE_SIZE * common), key=lambda item: item[0].y0
    )
    kinds = set()
    for i, (rect, size, text) in enumerate(heads):
        if not _TITLE.search(text.lower()):
            continue
        whole, last = text, rect
        for other, other_size, more in heads[i + 1 :]:
            same = abs(other_size - size) < 0.1 * size and other.x0 < last.x1 and last.x0 < other.x1
            if not same or _TITLE.search(more.lower()):
                continue
            if other.y0 - last.y0 > _LINE_STEP * size:
                break
            whole, last = f"{whole} {more}", other
        found = {kind for kind, pattern in _KINDS if pattern.search(whole.lower())}
        kinds.add(next(iter(found)) if len(found) == 1 else None)
    return next(iter(kinds)) if len(kinds) == 1 else None


def _marks(page: pymupdf.Page, allowed: BaseGeometry) -> list[Point]:
    marks = []
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            point = box(*line["bbox"]).centroid
            if _UPRIGHT_MARK.match(text) and allowed.contains(point):
                marks.append(point)
    return marks


def only_plates(page: pymupdf.Page, allowed: BaseGeometry) -> bool:
    """План плиты без вертикалей: все марки вида — «Пм…» над рамками «t=…».

    План без единой марки ничего не доказывает: вертикали там бывают и без марок.
    """
    labels, marks = [], []
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            point = box(*line["bbox"]).centroid
            if _THICKNESS.match(text):
                labels.append(point)
            elif _UPRIGHT_MARK.match(text) and allowed.contains(point):
                marks.append((text, point))
    return bool(marks) and all(
        text.startswith("Пм") and any(point.distance(label) <= _PLATE_MARK_PT for label in labels)
        for text, point in marks
    )


def named_uprights(
    page: pymupdf.Page, shapes: Sequence[Polygon], allowed: BaseGeometry
) -> tuple[list[Polygon], list[Polygon]]:
    """Заштрихованные вертикали с маркой рядом и остальные.

    Соседний корпус чертят на том же плане без марок. Если марок почти нет, штриховка
    принадлежит ему, и своими не становятся даже случайно отмеченные пятна.
    """
    tree = STRtree(_marks(page, allowed))
    near = [len(tree.query(g, predicate="dwithin", distance=_MARK_PT)) > 0 for g in shapes]
    if sum(near) < _MARKED * len(shapes):
        return [], list(shapes)
    pairs = list(zip(shapes, near, strict=True))
    return [g for g, own in pairs if own], [g for g, own in pairs if not own]


def marked_fill(
    page: pymupdf.Page, paints: Sequence[Paint], allowed: BaseGeometry, k: float
) -> tuple[list[Polygon], list[Polygon]]:
    """Вертикали с маркой у пятна и пятна того же тона без марки — их проверяет человек."""
    marks = _marks(page, allowed)
    sure: list[Polygon] = []
    unsure: list[Polygon] = []
    if len(marks) < _MIN_SHAPES:
        return sure, unsure
    tree = STRtree(marks)
    tones: dict[int, list[Polygon]] = {}
    for paint in paints:
        tones.setdefault(paint.gray, []).extend(
            g
            for g in polygons_of(paint.shape.intersection(allowed))
            if not g.buffer(-_MIN_SIDE_MM / k / 2).is_empty
        )
    for shapes in tones.values():
        near = [tree.query(g, predicate="dwithin", distance=_MARK_PT) for g in shapes]
        named = sum(len(hits) > 0 for hits in near)
        # Одна подпись на весь фон ничего не доказывает: марок не меньше половины пятен.
        used = {int(i) for hits in near for i in hits}
        if (
            len(shapes) < _MIN_SHAPES
            or named < _MARKED * len(shapes)
            or 2 * len(used) < len(shapes)
        ):
            continue
        for shape, hits in zip(shapes, near, strict=True):
            (sure if len(hits) else unsure).append(shape)
    return sure, unsure
