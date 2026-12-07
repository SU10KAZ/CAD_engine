"""Синтетические листы схем КР для тестов: никаких данных реального объекта.

Лист 1000×800 pt, масштаб 1:100 (1 пт = 100·25,4/72 мм). Оси: цифры 1…8 рядом внизу (y = 750),
буквы А…Ж колонкой слева (x = 40), штрихпунктир осей — тонкие линии. Название листа крупным кеглем.
Монолит «вертикалей» — контур пером 1,42 со штриховкой 135° пером 0,28; в режиме легенды — заливки
цветов образцов «Условных обозначений»; плита — линии пера 1,42 и подписи «+3.000 / t=200 / B30».
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

K = 100 * 25.4 / 72  # мм на пт при 1:100
FONT = pymupdf.Font("helv")
BLACK = (0.0, 0.0, 0.0)
GRAY = (0.58, 0.58, 0.58)
WIDTH, HEIGHT = 1000.0, 800.0
DIGIT_Y = 750.0
LETTER_X = 40.0
DIGIT_X0, DIGIT_DX = 100.0, 90.0
LETTERS = "АБВГДЕЖ"
LETTER_Y0, LETTER_DY = 650.0, 90.0

TITLE_VERTICAL = "Схема расположения вертикальных конструкций на отм. +3.000"
TITLE_SLAB = "Схема расположения горизонтальных конструкций на отм. +3.000"
TITLE_FOUNDATION = "Схема расположения фундаментной плиты на отм. -3.000"


def mm_to_pt(v: float) -> float:
    return v / K


def _outline(page: pymupdf.Page, x0: float, y0: float, x1: float, y1: float, width: float) -> None:
    """Контур прямоугольника отрезками (в PDF — линии, а не путь «re», как в реальных схемах)."""
    for a, b in (
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ):
        page.draw_line(a, b, color=BLACK, width=width)


def text(page: pymupdf.Page, x: float, y: float, text: str, size: float = 7.0) -> None:
    tw = pymupdf.TextWriter(page.rect)
    tw.append((x, y), text, font=FONT, fontsize=size)
    tw.write_text(page)


def digit_x(n: int) -> float:
    return DIGIT_X0 + DIGIT_DX * (n - 1)


def letter_y(i: int) -> float:
    return LETTER_Y0 - LETTER_DY * i


def _sheet(doc: pymupdf.Document, title: str | None, axes: bool = True) -> pymupdf.Page:
    page = doc.new_page(width=WIDTH, height=HEIGHT)
    if title:
        text(page, 150, 40, title, size=14)
    if axes:
        for n in range(1, 9):
            text(page, digit_x(n) - 2, DIGIT_Y, str(n), size=8)
            page.draw_line((digit_x(n), 60), (digit_x(n), 740), color=BLACK, width=0.3)
        for i, letter in enumerate(LETTERS):
            text(page, LETTER_X, letter_y(i) + 3, letter, size=8)
            page.draw_line((60, letter_y(i)), (760, letter_y(i)), color=BLACK, width=0.3)
    return page


def vertical_hatch_pdf(path: Path) -> Path:
    """Стена 300×3500 мм (контур со штриховкой) и колонна 400×400 мм, без легенды (hatch)."""
    doc = pymupdf.open()
    page = _sheet(doc, TITLE_VERTICAL)
    wall_w, wall_l = mm_to_pt(300), mm_to_pt(3500)
    col = mm_to_pt(400)
    _wall_hatch(page, 200, 300, wall_l, wall_w)
    _wall_hatch(page, 450, 300, wall_w, wall_l)
    _column_hatch(page, 300, 500, col)
    doc.save(str(path))
    doc.close()
    return path


def _wall_hatch(page: pymupdf.Page, x0: float, y0: float, w: float, h: float) -> None:
    """Стена: контур и 45° штрихи одного направления (135°) поперёк короткой стороны."""
    _outline(page, x0, y0, x0 + w, y0 + h, 1.42)
    short, long_ = min(w, h), max(w, h)
    step = 4.0
    t = 1.0
    while t + short < long_:
        if w >= h:  # горизонтальная: штрих от верхней кромки к нижней, dx = dy
            page.draw_line((x0 + t, y0 + short), (x0 + t + short, y0), color=BLACK, width=0.28)
        else:
            page.draw_line((x0, y0 + t + short), (x0 + short, y0 + t), color=BLACK, width=0.28)
        t += step


def _column_hatch(page: pymupdf.Page, x0: float, y0: float, s: float) -> None:
    _outline(page, x0, y0, x0 + s, y0 + s, 1.42)
    t = 1.5
    while t < s - 1.5:
        # диагональ 135°, целиком внутри колонны
        length = min(s - 1.0 - t, 7.0)
        page.draw_line(
            (x0 + t, y0 + s - 1.0),
            (x0 + t + length, y0 + s - 1.0 - length),
            color=BLACK,
            width=0.28,
        )
        t += 3.0


def vertical_legend_pdf(path: Path) -> Path:
    """Режим легенды: образец цвета справа, стена 200×3500 и колонна 500×500 мм цвета образца."""
    doc = pymupdf.open()
    page = _sheet(doc, TITLE_VERTICAL)
    hx, hy = 880.0, 60.0  # легенда правее окна плана
    text(page, hx, hy, "Условные обозначения", size=9)
    page.draw_rect(pymupdf.Rect(hx - 30, hy + 20, hx + 5, hy + 34), color=None, fill=GRAY)
    text(page, hx, hy + 30, "- стены монолитные 200", size=8)
    wall_w, wall_l = mm_to_pt(200), mm_to_pt(3500)
    page.draw_rect(pymupdf.Rect(200, 300, 200 + wall_l, 300 + wall_w), color=None, fill=GRAY)
    col = mm_to_pt(500)
    page.draw_rect(pymupdf.Rect(400, 450, 400 + col, 450 + col), color=None, fill=GRAY)
    doc.save(str(path))
    doc.close()
    return path


def slab_pdf(path: Path) -> Path:
    """Плита 400×300 пт с отверстием 20×20 пт и знаком отверстия (серая заливка из 4 сегментов)."""
    doc = pymupdf.open()
    page = _sheet(doc, TITLE_SLAB)
    x0, y0, x1, y1 = 150.0, 200.0, 550.0, 500.0
    _outline(page, x0, y0, x1, y1, 1.42)
    hx0, hy0, hx1, hy1 = 300.0, 300.0, 320.0, 320.0
    _outline(page, hx0, hy0, hx1, hy1, 1.42)
    shape = page.new_shape()
    shape.draw_polyline([(302, 302), (318, 302), (318, 318), (302, 318), (302, 302)])
    shape.finish(color=None, fill=(0.5, 0.5, 0.5), closePath=True)
    shape.commit()
    text(page, 200, 430, "+3.000", size=8)
    text(page, 200, 442, "t=200", size=8)
    text(page, 200, 454, "B30", size=8)
    doc.save(str(path))
    doc.close()
    return path


def foundation_pdf(path: Path) -> Path:
    """Фундаментная плита: серая заливка зоны 300×200 пт, подпись «-3.000 / t=800»."""
    doc = pymupdf.open()
    page = _sheet(doc, TITLE_FOUNDATION)
    page.draw_rect(pymupdf.Rect(200, 250, 500, 450), color=None, fill=(0.7, 0.7, 0.7))
    text(page, 320, 340, "-3.000", size=8)
    text(page, 320, 352, "t=800", size=8)
    doc.save(str(path))
    doc.close()
    return path


def no_plan_pdf(path: Path) -> Path:
    """Лист с названием схемы, но без меток осей."""
    doc = pymupdf.open()
    _sheet(doc, TITLE_VERTICAL, axes=False)
    doc.save(str(path))
    doc.close()
    return path


def other_sheet_pdf(path: Path) -> Path:
    """Лист не схемы конструкций (тип неизвестен)."""
    doc = pymupdf.open()
    _sheet(doc, "Общие данные", axes=False)
    doc.save(str(path))
    doc.close()
    return path


def scale_file(
    path: Path,
    mm_per_pt: float | None = K,
    source: str = "dimension_chains",
    status: str = "dimension_checks_passed",
) -> Path:
    """Файл масштаба движка (`Масштаб.json`) в минимальном виде: поля, которые читает генератор."""
    path.write_text(
        json.dumps(
            {"source": source, "status": status, "mm_per_pdf_point_fitted": mm_per_pt},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path
