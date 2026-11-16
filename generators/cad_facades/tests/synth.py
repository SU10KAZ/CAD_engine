"""Синтетические листы фасадов для тестов: никаких клиентских данных.

Масштаб 1:100 — 1 пт листа = 100·25,4/72 мм. Векторный фасад: три этажа по 3000 мм, на этаже два
окна по две створки (импост 60 мм), подоконник 900 мм, верх окна 2400 мм от уровня этажа; рамы —
отрезки, стекло — серые штрихи 45°; отметки этажей справа со знаком (треугольник остриём вниз на
уровне); рядом с ±0,000 — абсолютная отметка без знака (помеха привязке); марки осей 1, 2, 3 под
фасадом; подписи этажей слева.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf

K = 100 * 25.4 / 72  # мм на пт при 1:100
FONT = pymupdf.Font("helv")
GLASS = (0.5, 0.5, 0.5)
BLACK = (0.0, 0.0, 0.0)

FLOOR_MM = 3000
SILL_MM = 900
HEAD_MM = 2400
WINDOWS_U_MM = ((1500, 3300), (6000, 9000))
MULLION_MM = 60
WIDTH_MM = 12000


def mm(v: float) -> float:
    return v / K


@dataclass(frozen=True)
class Place:
    """Положение вида на листе: левый край фасада (пт) и уровень ±0,000 (пт)."""

    x: float
    y0: float

    def ux(self, u_mm: float) -> float:
        return self.x + mm(u_mm)

    def yz(self, z_mm: float) -> float:
        return self.y0 - mm(z_mm)


def _text(page: pymupdf.Page, x: float, y: float, text: str, size: float = 7.0) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append((x, y), text, font=FONT, fontsize=size)
    tw.write_text(page)


def _line(
    page: pymupdf.Page, a: tuple[float, float], b: tuple[float, float], color: Sequence[float]
) -> None:
    page.draw_line(a, b, color=color, width=0.24)


def _sash(page: pymupdf.Page, x0: float, y0: float, x1: float, y1: float, hatch: bool) -> None:
    for a, b in (
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ):
        _line(page, a, b, BLACK)
    if hatch:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for dx, dy in ((-6, -6), (4, 2), (-2, 10)):
            sx, sy = cx + dx, cy + dy
            _line(page, (sx - 3, sy + 3), (sx + 3, sy - 3), GLASS)
    else:
        # створка без штриховки: диагонали открывания
        _line(page, (x0, y1), ((x0 + x1) / 2, y0), BLACK)
        _line(page, ((x0 + x1) / 2, y0), (x1, y1), BLACK)


def _mark(page: pymupdf.Page, x: float, y: float, text: str, tip: bool) -> None:
    if tip:
        _line(page, (x, y), (x - 4, y - 4), BLACK)
        _line(page, (x, y), (x + 4, y - 4), BLACK)
        _line(page, (x - 4, y - 4), (x + 30, y - 4), BLACK)
    _text(page, x + 1, y - 6, text)


def _axis(page: pymupdf.Page, x: float, y: float, label: str, split: bool = False) -> None:
    if not split:
        page.draw_circle((x, y), 7, color=BLACK, width=0.24)
        _text(page, x - 2.5 * len(label), y + 2.5, label)
        return
    # кружок двумя полудугами (каждая — два куска Безье) и индекс секции «4» мелким шрифтом
    r, c = 7.0, 7.0 * 0.5523
    for sign in (1, -1):
        shape = page.new_shape()
        shape.draw_bezier(
            (x - r, y), (x - r, y + sign * c), (x - c, y + sign * r), (x, y + sign * r)
        )
        shape.draw_bezier(
            (x, y + sign * r), (x + c, y + sign * r), (x + r, y + sign * c), (x + r, y)
        )
        shape.finish(color=BLACK, width=0.24, closePath=False)
        shape.commit()
    _text(page, x - 3.5, y + 2.5, label)
    _text(page, x + 0.5, y + 4.0, "4", 3.5)


def vector_facade(
    page: pymupdf.Page,
    place: Place,
    title: str | None = "Фасад в осях 1-3",
    tips: bool = True,
    floors: int = 3,
    open_sash: bool = False,
    split_axes: bool = False,
) -> None:
    top = floors * FLOOR_MM
    x0, x1 = place.ux(0), place.ux(WIDTH_MM)
    for a, b in (
        ((x0, place.yz(top)), (x1, place.yz(top))),
        ((x1, place.yz(top)), (x1, place.yz(0))),
        ((x1, place.yz(0)), (x0, place.yz(0))),
        ((x0, place.yz(0)), (x0, place.yz(top))),
    ):
        _line(page, a, b, BLACK)
    for level in range(1, floors):
        z = level * FLOOR_MM
        page.draw_rect(
            pymupdf.Rect(x0, place.yz(z), x1, place.yz(z - 300)), color=None, fill=(0.26, 0.28, 0.3)
        )
    for level in range(floors):
        base = level * FLOOR_MM
        ys, yh = place.yz(base + SILL_MM), place.yz(base + HEAD_MM)
        for u0, u1 in WINDOWS_U_MM:
            mid = (u0 + u1) / 2
            _sash(page, place.ux(u0), yh, place.ux(mid - MULLION_MM / 2), ys, True)
            _sash(page, place.ux(mid + MULLION_MM / 2), yh, place.ux(u1), ys, not open_sash)
        _text(page, x0 - 60, place.yz(base + FLOOR_MM / 2), f"{level + 1} этаж")
    for level in range(floors + 1):
        z = level * FLOOR_MM
        label = "±0,000" if z == 0 else f"+{z // 1000},{z % 1000:03d}"
        _mark(page, x1 + 20, place.yz(z), label, tips)
    _text(page, x1 + 60, place.yz(0) + 14, "127,140")
    axis_y = place.yz(0) + 40
    for u, label in ((0, "1"), (WIDTH_MM / 2, "2"), (WIDTH_MM, "3")):
        _axis(page, place.ux(u), axis_y, label, split_axes)
        _line(page, (place.ux(u), place.yz(0)), (place.ux(u), axis_y - 7), BLACK)
    if title is not None:
        _text(page, x0, axis_y + 30, title, 9)


def raster_facade(page: pymupdf.Page, place: Place, title: str = "Фасад 1-13 ( 1 : 100)") -> None:
    """Фасад картинкой: поверх — только числа отметок (знак — в картинке) и подписи этажей."""
    rect = pymupdf.Rect(place.ux(0), place.yz(3 * FLOOR_MM), place.ux(WIDTH_MM), place.yz(0))
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 30), False)
    pix.set_rect(pix.irect, (200, 190, 180))
    page.insert_image(rect, pixmap=pix)
    for level in range(4):
        z = level * FLOOR_MM
        label = "+0,000" if z == 0 else f"+{z // 1000},{z % 1000:03d}"
        _text(page, place.ux(0) - 40, place.yz(z), label)
        if level < 3:
            head = z + HEAD_MM
            _text(
                page, place.ux(WIDTH_MM) + 10, place.yz(head), f"+{head // 1000},{head % 1000:03d}"
            )
            _text(page, place.ux(0) - 40, place.yz(z) + 9, f"{level + 1} этаж")
    axis_y = place.yz(0) + 40
    for u, label in ((0, "1"), (WIDTH_MM, "13")):
        _axis(page, place.ux(u), axis_y, label)
    _text(page, place.ux(0), place.yz(3 * FLOOR_MM) - 40, title, 9)


def sheet_list(page: pymupdf.Page) -> None:
    """Ведомость листов комплекта: таблица со строками «Фасад в осях …» и номерами листов."""
    x0, x1, y = 100.0, 600.0, 100.0
    rows = ["Фасад в осях 1-5", "Фасад в осях 5-1", "Фасад в осях А-П", "Фасад в осях П-А"]
    for n, row in enumerate(rows):
        top = y + n * 20
        _line(page, (x0, top), (x1, top), BLACK)
        _text(page, x0 + 5, top + 14, f"{n + 30}")
        _text(page, x0 + 60, top + 14, row)
        _text(page, x1 - 60, top + 14, f"{n + 1},{n * 125:03d}")
    _line(page, (x0, y + len(rows) * 20), (x1, y + len(rows) * 20), BLACK)
    for x in (x0, x0 + 50, x1 - 70, x1):
        _line(page, (x, y), (x, y + len(rows) * 20), BLACK)


def make_pdf(path: Path, pages: Sequence[Sequence[str]], rotation: int = 0) -> Path:
    """Листы по описанию: на странице — виды `vector`, `vector2` (правее), `raster`, `section`,
    `open` (векторный, створки без штриховки), `notips` (векторный, знаки отметок без векторов).
    """
    doc = pymupdf.open()
    for kinds in pages:
        page = doc.new_page(width=1400, height=900)
        for kind in kinds:
            if kind == "vector":
                vector_facade(page, Place(200, 700))
            elif kind == "vector2":
                vector_facade(page, Place(800, 700), title="Фасад в осях 3-1")
            elif kind == "open":
                vector_facade(page, Place(200, 700), open_sash=True)
            elif kind == "split":
                vector_facade(page, Place(200, 700), split_axes=True)
            elif kind == "notips":
                vector_facade(page, Place(200, 700), tips=False)
            elif kind == "raster":
                raster_facade(page, Place(200, 700))
            elif kind == "sheetlist":
                sheet_list(page)
            elif kind == "section":
                vector_facade(page, Place(800, 700), title="Разрез 1-1")
    if rotation:
        doc = _rotated(doc, rotation)
    doc.save(str(path))
    doc.close()
    return path


def _rotated(src: pymupdf.Document, rotation: int) -> pymupdf.Document:
    """Те же листы с /Rotate: содержимое повёрнуто обратно, на экране вид стоит прямо."""
    out = pymupdf.open()
    for index in range(src.page_count):
        rect = src[index].rect
        page = out.new_page(width=rect.height, height=rect.width)
        page.show_pdf_page(page.rect, src, index, rotate=rotation)
        page.set_rotation(rotation)
    src.close()
    return out
