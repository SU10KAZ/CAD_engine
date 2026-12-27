"""Чтение одной страницы PDF через PyMuPDF: заливки стен, вершины векторов, слова."""

from __future__ import annotations

import re
from array import array
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from numpy.typing import NDArray

from cad_mep import parking_const as pc
from cad_mep.errors import MepError
from cad_mep.params import Params

PtList = list[tuple[float, float]]
Matrix6 = tuple[float, float, float, float, float, float]
IDENTITY: Matrix6 = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def display_matrix(page: pymupdf.Page) -> Matrix6:
    """Матрица пт до поворота -> пт отображаемой страницы (/Rotate); без поворота — единичная.

    get_drawings и get_text отдают координаты до /Rotate, а DXF движка и калибровка листа — в
    отображаемом виде: без этой матрицы привязка PDF -> DXF (frame.find_frame) на повёрнутых листах
    не находит совпадений.
    """
    if not page.rotation:
        return IDENTITY
    m = page.rotation_matrix
    return (float(m.a), float(m.b), float(m.c), float(m.d), float(m.e), float(m.f))


def _pt(m: Matrix6, x: float, y: float) -> tuple[float, float]:
    if m == IDENTITY:
        return (x, y)
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _rect(
    m: Matrix6, x0: float, y0: float, x1: float, y1: float
) -> tuple[float, float, float, float]:
    """Рамка после поворота кратного 90 градусам: снова рамка (углы упорядочены)."""
    ax, ay = _pt(m, x0, y0)
    bx, by = _pt(m, x1, y1)
    return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))


def zone_to_page(
    m: Matrix6, zone: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Рамка в пт отображаемой страницы -> рамка в пт до поворота (обратная матрица)."""
    if m == IDENTITY:
        return zone
    inv = ~pymupdf.Matrix(*m)
    return _rect((inv.a, inv.b, inv.c, inv.d, inv.e, inv.f), *zone)


@dataclass(frozen=True)
class WordPt:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class WallFill:
    pts: PtList
    bbox: tuple[float, float, float, float]


@dataclass
class PageData:
    width: float
    height: float
    wall_fills: list[WallFill] = field(default_factory=list)
    vertices: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2)))
    words: list[WordPt] = field(default_factory=list)
    # пт до поворота -> пт отображаемой страницы; все данные PageData уже в отображаемом виде
    rotation: Matrix6 = IDENTITY


def item_points(items: list[Any]) -> PtList:
    """Вершины элементов пути (линии, прямоугольники, четырёхугольники, кривые) в порядке обхода.

    Элементы get_drawings — кортежи PyMuPDF разных видов, поэтому тип элемента здесь Any.
    """
    pts: PtList = []
    for it in items:
        kind = it[0]
        if kind == "l":
            if not pts:
                pts.append((float(it[1].x), float(it[1].y)))
            pts.append((float(it[2].x), float(it[2].y)))
        elif kind == "re":
            r = it[1]
            pts += [
                (float(r.x0), float(r.y0)),
                (float(r.x1), float(r.y0)),
                (float(r.x1), float(r.y1)),
                (float(r.x0), float(r.y1)),
            ]
        elif kind == "qu":
            q = it[1]
            pts += [(float(c.x), float(c.y)) for c in (q.ul, q.ur, q.lr, q.ll)]
        elif kind == "c":
            if not pts:
                pts.append((float(it[1].x), float(it[1].y)))
            pts.append((float(it[4].x), float(it[4].y)))
    return pts


def read_page(pdf: Path, page_index: int, params: Params) -> PageData:
    """Заливки цветов стены (белые — только небольшие), все вершины векторов и слова страницы."""
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MepError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise MepError(
                "page_out_of_range", f"страницы {page_index} нет (страниц: {doc.page_count})"
            )
        page = doc[page_index]
        wall_colors = {tuple(round(v, 2) for v in c) for c in params.colors("wall_fill_colors")}
        big_white = params.num("big_white_fill_pt2")
        data = PageData(float(page.rect.width), float(page.rect.height))
        m = display_matrix(page)
        data.rotation = m
        verts = array("d")
        for dr in page.get_drawings():
            pts = item_points(dr["items"])
            pts = [_pt(m, x, y) for x, y in pts]
            for x, y in pts:
                verts.append(x)
                verts.append(y)
            fill = dr.get("fill")
            if dr["type"] != "f" or not fill:
                continue
            color = tuple(round(float(v), 2) for v in fill)
            if color not in wall_colors or len(pts) < 3:
                continue
            rect = dr["rect"]
            if color == (1.0, 1.0, 1.0) and rect.width * rect.height > big_white:
                continue
            box = _rect(m, float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            data.wall_fills.append(WallFill(pts, box))
        data.vertices = np.frombuffer(verts, dtype=np.float64).reshape(-1, 2).copy()
        seen: set[tuple[str, int, int]] = set()
        for w in page.get_text("words"):
            text = w[4]
            x0, y0, x1, y1 = _rect(m, float(w[0]), float(w[1]), float(w[2]), float(w[3]))
            key = (str(text), round(x0), round(y0))
            if key in seen:  # жирный шрифт рисуется дважды
                continue
            seen.add(key)
            data.words.append(WordPt(str(text), x0, y0, x1, y1))
        data.words = dotted_room_marks(data.words)
        return data
    finally:
        doc.close()


_DASHED_MARK = re.compile(r"^\d+-\d+[/.]\d+$")
_DOTTED_ROOM = re.compile(r"^(\d{1,2})\.(\d{1,4})\.(\d{1,2})$")
_DOTTED_MOP = re.compile(r"^(\d{1,2})\.МОП\.(\d{1,2})$")
DOTTED_MOP_INDEX = 0  # «5.МОП.3» -> «5-0.3»: квартиры с номером 0 не бывает


def dotted_room_marks(words: list[WordPt]) -> list[WordPt]:
    """Марки через точку «корпус.квартира.комната» и «корпус.МОП.помещение» -> «5-396/1» и «5-0.3».

    Признак такого оформления — марки «N.МОП.M» на самом листе; лист с марками «5-396/1» не меняется.
    Без признака «30.09.25» в штампе не отличить от марки, поэтому слова остаются как есть. Берутся
    только марки корпусов, у которых на листе есть и МОП: дата в штампе под это не подходит.
    """
    if any(_DASHED_MARK.match(w.text) for w in words):
        return words
    corps = {m.group(1) for w in words if (m := _DOTTED_MOP.match(w.text))}
    if not corps:
        return words
    out: list[WordPt] = []
    for w in words:
        text = w.text
        if (m := _DOTTED_MOP.match(text)) is not None:
            text = f"{m.group(1)}-{DOTTED_MOP_INDEX}.{m.group(2)}"
        elif (m := _DOTTED_ROOM.match(text)) is not None and m.group(1) in corps:
            text = f"{m.group(1)}-{m.group(2)}/{m.group(3)}"
        out.append(replace(w, text=text))
    return out


@dataclass
class Strokes:
    """Штрихи и заливки векторов страницы в рамке плана: пункты PDF, по одной строке на отрезок.

    Кривая Безье берётся хордой (начало -> конец), прямоугольник и четырёхугольник — четырьмя
    сторонами. Признаки цвета: black — ровно (0, 0, 0); dark — наибольший канал не выше dark_max;
    solid — линия без штриха; red — красный (R >= 0.9, G <= 0.2, B <= 0.4: чистый (1, 0, 0) и
    розово-красный (1, 0.13, 0.34) пунктир границ комнат; штрихи нарисованы отдельными отрезками,
    признак solid у них истинен).
    """

    seg: NDArray[np.float64]  # (n, 4): x1, y1, x2, y2
    width: NDArray[np.float64]
    black: NDArray[np.bool_]
    dark: NDArray[np.bool_]
    solid: NDArray[np.bool_]
    red: NDArray[np.bool_]
    fills: list[tuple[PtList, tuple[float, ...]]]  # контур заливки и её цвет


def _fill_points(items: list[Any]) -> PtList:
    pts: PtList = []
    for it in items:
        if it[0] == "l":
            if not pts:
                pts.append((float(it[1].x), float(it[1].y)))
            pts.append((float(it[2].x), float(it[2].y)))
        elif it[0] == "re":
            q = it[1]
            pts += [(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1)]
        elif it[0] == "qu":
            q = it[1]
            pts += [(float(c.x), float(c.y)) for c in (q.ul, q.ur, q.lr, q.ll)]
    return pts


def _stroke_segments(items: list[Any]) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for it in items:
        if it[0] == "l":
            out.append((it[1].x, it[1].y, it[2].x, it[2].y))
        elif it[0] == "c":
            out.append((it[1].x, it[1].y, it[4].x, it[4].y))
        elif it[0] in ("re", "qu"):
            q = it[1]
            cs = (
                [(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1)]
                if it[0] == "re"
                else [(c.x, c.y) for c in (q.ul, q.ur, q.lr, q.ll)]
            )
            out += [(*cs[i], *cs[(i + 1) % 4]) for i in range(4)]
    return out


def read_strokes(
    pdf: Path, page_index: int, zone: tuple[float, float, float, float], dark_max: float
) -> Strokes:
    """Штрихи и заливки страницы, чьи рамки пересекают рамку плана zone (пт)."""
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MepError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise MepError(
                "page_out_of_range", f"страницы {page_index} нет (страниц: {doc.page_count})"
            )
        zx0, zy0, zx1, zy1 = zone
        m = display_matrix(doc[page_index])
        rows: list[tuple[float, float, float, float, float, bool, bool, bool, bool]] = []
        fills: list[tuple[PtList, tuple[float, ...]]] = []
        for dr in doc[page_index].get_drawings():
            r = dr["rect"]
            rx0, ry0, rx1, ry1 = _rect(m, float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            if rx1 < zx0 or rx0 > zx1 or ry1 < zy0 or ry0 > zy1:
                continue
            kind, fill, col = dr["type"], dr.get("fill"), dr.get("color")
            if kind in ("f", "fs") and fill:
                pts = [_pt(m, x, y) for x, y in _fill_points(dr["items"])]
                if len(pts) >= 3:
                    fills.append((pts, tuple(round(float(v), 2) for v in fill)))
            if kind in ("s", "fs") and col:
                width = float(dr.get("width") or 0.0)
                c = tuple(round(float(v), 2) for v in col)
                flags = (
                    c == (0.0, 0.0, 0.0),
                    max(c) <= dark_max,
                    str(dr.get("dashes")) in ("[] 0", "None"),
                    len(c) == 3 and c[0] >= 0.9 and c[1] <= 0.2 and c[2] <= 0.4,
                )
                rows += [
                    (*_pt(m, s[0], s[1]), *_pt(m, s[2], s[3]), width, *flags)
                    for s in _stroke_segments(dr["items"])
                ]
    finally:
        doc.close()
    arr = np.array(rows, dtype=np.float64).reshape(-1, 9)
    return Strokes(
        arr[:, :4], arr[:, 4], arr[:, 5] > 0, arr[:, 6] > 0, arr[:, 7] > 0, arr[:, 8] > 0, fills
    )


def read_gray_rects(
    pdf: Path,
    page_index: int,
    zone: tuple[float, float, float, float],
    grays: tuple[float, ...],
    tol: float,
) -> NDArray[np.float64]:
    """Рамки штриховых путей (x0, y0, x1, y1, пт), цвет которых — один из серых grays с допуском tol
    по каждому каналу, в пределах рамки плана zone. Один путь PDF — одна строка."""
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MepError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    rows: list[tuple[float, float, float, float]] = []
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise MepError(
                "page_out_of_range", f"страницы {page_index} нет (страниц: {doc.page_count})"
            )
        zx0, zy0, zx1, zy1 = zone
        m = display_matrix(doc[page_index])  # зона и результат — в отображаемом виде (/Rotate)
        for dr in doc[page_index].get_drawings():
            r = dr["rect"]
            box = _rect(m, float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            if dr["type"] != "s" or box[2] < zx0 or box[0] > zx1 or box[3] < zy0 or box[1] > zy1:
                continue
            col = dr.get("color")
            if col and any(max(abs(float(c) - g) for c in col) < tol for g in grays):
                rows.append(box)
    finally:
        doc.close()
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


@dataclass(frozen=True)
class GrayPath:
    """Серый (или штриховочный) штриховой путь страницы: рамка в пт и его линии.

    segs — прямые отрезки (прямоугольник даёт четыре стороны), chords — кривые Безье хордой.
    """

    hatch: bool
    bbox: tuple[float, float, float, float]
    segs: NDArray[np.float64]  # (k, 4): x1, y1, x2, y2
    chords: NDArray[np.float64]  # (m, 4)


@dataclass
class ParkingPage:
    """Страница для поиска машиномест: серые пути и слова в НЕповёрнутых пт, поворот в экран."""

    width: float  # размер страницы в экранной (повёрнутой) ориентации, пт
    height: float
    rotation: tuple[float, float, float, float, float, float]  # a, b, c, d, e, f: пт -> экран
    paths: list[GrayPath] = field(default_factory=list)
    words: list[WordPt] = field(default_factory=list)


def _gray_kind(color: object) -> str | None:
    """«gray» — серый штрих мест, «hatch» — серая штриховка, иначе None."""
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        return None
    r, g, b = (float(v) for v in color)
    if max(r, g, b) - min(r, g, b) > pc.COLOR_SPREAD_MAX:
        return None
    if pc.GRAY_MIN <= r <= pc.GRAY_MAX:
        return "gray"
    return "hatch" if pc.HATCH_MIN <= r <= pc.HATCH_MAX else None


def _split_items(items: list[Any]) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Отрезки (линии, стороны прямоугольника) и хорды кривых одного пути."""
    segs: list[tuple[float, ...]] = []
    chords: list[tuple[float, ...]] = []
    for it in items:
        if it[0] == "l":
            segs.append((it[1].x, it[1].y, it[2].x, it[2].y))
        elif it[0] == "c":
            chords.append((it[1].x, it[1].y, it[4].x, it[4].y))
        elif it[0] == "re":
            q = it[1]
            cs = [(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1)]
            segs += [(*cs[i], *cs[(i + 1) % 4]) for i in range(4)]
    return segs, chords


def read_parking_page(pdf: Path, page_index: int) -> ParkingPage:
    """Серые штриховые пути и слова страницы (для поиска машиномест и легенды)."""
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MepError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise MepError(
                "page_out_of_range", f"страницы {page_index} нет (страниц: {doc.page_count})"
            )
        page = doc[page_index]
        m = page.rotation_matrix
        out = ParkingPage(
            float(page.rect.width),
            float(page.rect.height),
            (float(m.a), float(m.b), float(m.c), float(m.d), float(m.e), float(m.f)),
        )
        for dr in page.get_drawings():
            kind = _gray_kind(dr.get("color")) if dr["type"] == "s" else None
            if kind is None:
                continue
            segs, chords = _split_items(dr["items"])
            r = dr["rect"]
            out.paths.append(
                GrayPath(
                    kind == "hatch",
                    (float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                    np.array(segs, dtype=np.float64).reshape(-1, 4),
                    np.array(chords, dtype=np.float64).reshape(-1, 4),
                )
            )
        seen: set[tuple[str, int, int]] = set()
        for w in page.get_text("words"):
            x0, y0, x1, y1, text = w[:5]
            key = (str(text), round(float(x0)), round(float(y0)))
            if key not in seen:  # жирный шрифт рисуется дважды
                seen.add(key)
                out.words.append(WordPt(str(text), float(x0), float(y0), float(x1), float(y1)))
        out.words = dotted_room_marks(out.words)
        return out
    finally:
        doc.close()
