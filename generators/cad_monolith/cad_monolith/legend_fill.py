"""Сплошная серая заливка, назначение которой названо в условных обозначениях листа.

На части планов вертикали не штрихуют, а заливают сплошным серым. Сам тон ничего не доказывает:
тем же серым рисуют подложку и нижележащие конструкции. Тон принимается, только если на листе
есть строка условных обозначений с прямоугольным образцом этого тона и подписью о вертикальных
конструкциях. Образцы и куски образца «проём» в маску не попадают.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import pymupdf
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint, probe

# Строка условных обозначений: тире и дальше слово, а не число отметки «-10,750».
_ROW: Final = re.compile(r"^[-–—]\s*[^\W\d]")
_VERTICAL: Final = re.compile(r"вертикальн\w+\s+(?:несущ\w+\s+)?конструкци")
_OPENING: Final = re.compile(r"про[её]м|отверсти")
# Геометрия образца в долях высоты строки подписи h.
_MAX_GAP: Final = 3.        # от образца до начала подписи
_MAX_SHIFT: Final = .35     # сдвиг середины образца поперёк строки
_MIN_HEIGHT: Final = .5
_MAX_HEIGHT: Final = 2.
_MAX_LENGTH: Final = 8.
# Образец — сплошной прямоугольник: доля заливки в его рамке.
_SOLID: Final = .99


@dataclass(frozen=True)
class Sample:
    gray: int
    bounds: Window
    text: str
    vertical: bool


@dataclass(frozen=True)
class LegendFill:
    """Заливки вида тоном образца вертикалей и сами образцы легенды."""

    sample: Sample
    tone: int
    shapes: list[Polygon]
    # Все куски заливки в строках условных обозначений: в маски они не идут.
    legend: BaseGeometry


def _rows(page: pymupdf.Page) -> list[tuple[str, tuple[float, float], Window]]:
    """Строки с тире: текст, направление письма и рамка в неповёрнутых пунктах."""
    rows = []
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = " ".join(" ".join(s["text"] for s in line["spans"]).split()).lower()
            dx, dy = line["dir"]
            if _ROW.match(text) and max(abs(dx), abs(dy)) > .9999:
                rows.append((text, (round(dx), round(dy)), tuple(line["bbox"])))
    return rows


def _frame(bounds: Window, direction: tuple[float, float]) -> tuple[float, float, float, float]:
    """Рамка в осях строки: (начало, конец) вдоль письма и (низ, верх) поперёк."""
    x0, y0, x1, y1 = bounds
    dx, dy = direction
    along = sorted((x0*dx+y0*dy, x1*dx+y1*dy))
    across = sorted((y0*dx-x0*dy, y1*dx-x1*dy))
    return along[0], along[1], across[0], across[1]


def samples(page: pymupdf.Page, paints: Sequence[Paint]) -> tuple[list[Sample], BaseGeometry]:
    """Образцы строк условных обозначений и все куски заливки перед подписями."""
    found: list[Sample] = []
    pieces: list[BaseGeometry] = []
    for text, direction, bounds in _rows(page):
        start, _, low, high = _frame(bounds, direction)
        h = high-low
        if h <= 0:
            continue
        hits = []
        for paint in paints:
            a, b, c, d = paint.shape.bounds
            p0, p1, q0, q1 = _frame((a, b, c, d), direction)
            # Перед подписью, в полосе строки: и целый образец, и куски образца с разрывом.
            if not (start-p1 > 0 and start-p0 < (_MAX_GAP+_MAX_LENGTH)*h
                    and low-_MIN_HEIGHT*h <= q0 and q1 <= high+_MIN_HEIGHT*h):
                continue
            pieces.append(box(a, b, c, d))
            if (start-p1 < _MAX_GAP*h and abs((q0+q1-low-high)/2) < _MAX_SHIFT*h
                    and _MIN_HEIGHT*h <= q1-q0 <= _MAX_HEIGHT*h
                    and 2*(q1-q0) <= p1-p0 <= _MAX_LENGTH*h
                    and paint.shape.area >= _SOLID*(c-a)*(d-b)):
                hits.append(Sample(paint.gray, (a, b, c, d), text,
                                   bool(_VERTICAL.search(text)) and not _OPENING.search(text)))
        if len(hits) > 1:
            raise ValueError("ambiguous_legend")
        found.extend(hits)
    return found, unary_union(pieces)


def vertical_fill(
    page: pymupdf.Page, paints: Sequence[Paint], allowed: BaseGeometry,
) -> LegendFill | None:
    """Заливки вида тоном единственного образца вертикалей. Нет образца — None.

    paints — заливки вида; образцы ищутся по всему листу: легенда бывает за рамкой вида.
    Тот же тон у образца с другой подписью — отказ: назначение тона на листе неоднозначно.
    """
    sheet = probe(page, tuple(page.rect * page.derotation_matrix)).paints
    rows, legend = samples(page, sheet)
    chosen = [s for s in rows if s.vertical]
    if not chosen:
        return None
    tones = {s.gray for s in chosen}
    if len(tones) != 1 or any(s.gray in tones for s in rows if not s.vertical):
        raise ValueError("ambiguous_legend")
    (tone,) = tones
    area = allowed.difference(legend)
    shapes = [
        part for paint in paints if paint.gray == tone
        for part in polygons_of(paint.shape.intersection(area))
    ]
    return LegendFill(chosen[0], tone, shapes, legend)

