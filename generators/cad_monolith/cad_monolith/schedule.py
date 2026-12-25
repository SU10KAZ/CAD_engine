"""Ведомость элементов тома: марка → сечение балки, капители, колонны.

Сечение берётся только из строки ведомости того же PDF; номер её страницы остаётся источником.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import pymupdf

from cad_monolith import page_cache
from cad_monolith.sheet_marks import Row, rows

BEAM = "beam"
CAPITAL = "capital"
COLUMN = "column"
_KINDS = {"балка": BEAM, "капитель": CAPITAL, "колонна": COLUMN}
# Сколько размеров у сечения: балка bxh, капитель axbxh, колонна axb.
_SIZES = {BEAM: 2, CAPITAL: 3, COLUMN: 2}
_TITLE = "Ведомость элементов"
_SIZE = r"\d{3,5}(?:\s*[xхX×]\s*\d{3,5}){1,2}"
_SECTION = re.compile(rf"(балка|капитель|колонна)\D*({_SIZE})\s*(\(\s*h\s*\))?\s*(?:мм)?", re.I)
MARK = re.compile(r"([А-ЯA-Z][а-яa-z]{0,2})-?\d{1,3}(?:\.\d{1,2})?[а-я]?")
_LEGEND = re.compile(rf"{MARK.pattern}\s*[-–—]\s*(балка|капитель)\b.*", re.I)


@dataclass(frozen=True)
class Section:
    kind: str
    sizes: tuple[int, ...]
    page: int


def legend(page: pymupdf.Page) -> dict[str, str]:
    """Что значат марки листа: «Б1 - балка …», «Кп1 - капитель …» → буквы марки и вид."""
    found = (_LEGEND.fullmatch(row.text) for row in rows(page_cache.blocks(page)))
    return {m[1]: _KINDS[m[2].lower()] for m in found if m}


def read(doc: pymupdf.Document) -> dict[str, tuple[Section, ...]]:
    """Сечения всех ведомостей документа. Одна марка с двумя сечениями хранит оба."""
    saved: dict[str, tuple[Section, ...]] | None = doc.__dict__.get("_cad_schedule")
    if saved is None:
        found: dict[str, list[Section]] = defaultdict(list)
        for index in range(doc.page_count):
            page = doc[index]
            if _TITLE in page.get_text():
                for mark, section in _sections(rows(page_cache.blocks(page)), index + 1):
                    if section not in found[mark]:
                        found[mark].append(section)
        saved = {mark: tuple(own) for mark, own in found.items()}
        doc.__dict__["_cad_schedule"] = saved
    return saved


def _spans(row: Row) -> tuple[float, float, float, float]:
    """Начало и конец строки по ходу письма, затем поперёк: лист бывает повёрнут."""
    (ux, uy), points = row.along, row.box.exterior.coords
    on = [x * ux + y * uy for x, y in points]
    across = [y * ux - x * uy for x, y in points]
    return min(on), max(on), min(across), max(across)


def _sections(lines: list[Row], page: int) -> list[tuple[str, Section]]:
    marks = [r for r in lines if MARK.fullmatch(r.text)]
    result: list[tuple[str, Section]] = []
    for row in lines:
        m = _SECTION.fullmatch(row.text)
        if not m:
            continue
        kind = _KINDS[m[1].lower()]
        sizes = tuple(int(v) for v in re.findall(r"\d+", m[2]))
        # Высота обязана быть названа высотой: «(h)».
        if len(sizes) != _SIZES[kind] or (kind != COLUMN and not m[3]):
            continue
        start, _, low, high = _spans(row)
        same = [
            (start - end, r.text)
            for r in marks
            for _, end, bottom, top in [_spans(r)]
            if r.along == row.along
            and end < start
            and abs(bottom + top - low - high) < 0.6 * (high - low)
        ]
        if same:
            result.append((min(same)[1], Section(kind, sizes, page)))
    return result
