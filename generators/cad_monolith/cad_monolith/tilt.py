"""Наклонный план: содержимое страницы поворачивается одной матрицей, дальше правила обычные.

Угол берётся у линий самого листа, а не у подписей: подписи марок обычно стоят прямо и на
наклонном плане. Исходный файл не меняется, поворот живёт в копии документа.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Final

import pymupdf

# Короткая линия даёт угол с ошибкой засечки и штриховки, pt.
_MIN_LINE_PT: Final = 24.0
# Углы, которые на любом чертеже занимают рамка, таблицы и штриховка.
_COMMON: Final = (0.0, 45.0, 90.0)
_NEAR_COMMON: Final = 1.0
_BIN_DEG: Final = 0.25
# Наклон есть, если его линии составляют заметную долю прямых и заведомо больше прочих углов.
_MIN_SHARE: Final = 0.1
_LEAD: Final = 2.0


def angle(page: pymupdf.Page) -> float | None:
    """Наклон линий плана к рамке листа в неповёрнутых пунктах, градусы от −45 до 45."""
    bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
    straight = 0.0
    for path in page.get_drawings():
        if path["type"] not in ("s", "fs"):
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1], item[2]
            length = math.dist(a, b)
            if length < _MIN_LINE_PT:
                continue
            deg = math.degrees(math.atan2(b.y - a.y, b.x - a.x)) % 90
            if min(abs(deg - c) for c in _COMMON) < _NEAR_COMMON:
                straight += length
            else:
                bins[round(deg / _BIN_DEG)].append((deg, length))
    if not bins:
        return None
    total = {n: sum(w for _, w in rows) for n, rows in bins.items()}
    near = {n: sum(total.get(n + d, 0.0) for d in (-1, 0, 1)) for n in total}
    best = max(near, key=lambda n: near[n])
    rest = max((v for n, v in near.items() if abs(n - best) > 2), default=0.0)
    if near[best] < _MIN_SHARE * (straight + sum(total.values())) or near[best] < _LEAD * rest:
        return None
    # Длинные линии определяют угол точнее: ошибка конца делится на длину.
    rows = [row for d in (-1, 0, 1) for row in bins.get(best + d, [])]
    top = sorted(rows, key=lambda row: row[1], reverse=True)[: max(5, len(rows) // 10)]
    top.sort()
    half, seen = sum(w for _, w in top) / 2, 0.0
    deg = top[-1][0]
    for turned, weight in top:
        seen += weight
        if seen >= half:
            deg = turned
            break
    return deg if deg <= 45 else deg - 90


def turn(page: pymupdf.Page, deg: float) -> pymupdf.Matrix:
    """Матрица из неповёрнутых пунктов листа в выровненные: поворот вокруг центра листа."""
    box = page.rect * page.derotation_matrix
    cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return pymupdf.Matrix(c, -s, s, c, cx - c * cx - s * cy, cy + s * cx - c * cy)


def level(doc: pymupdf.Document, number: int, deg: float) -> pymupdf.Matrix:
    """Выровнять страницу копии документа. Возвращает матрицу прямого перехода."""
    page = doc[number - 1]
    matrix = turn(page, deg)
    # Содержимое живёт в осях PDF (вверх), пункты PyMuPDF — вниз: матрица сопрягается.
    flip = page.transformation_matrix
    inner = flip * matrix * ~flip
    page.clean_contents()
    xref = page.get_contents()[0]
    head = " ".join(f"{v:.9f}" for v in inner)
    body = doc.xref_stream(xref)
    doc.update_stream(xref, b"q " + head.encode() + b" cm\n" + body + b"\nQ")
    return matrix
