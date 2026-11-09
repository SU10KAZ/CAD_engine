"""Native-text intake inspection for a local vector PDF viewer.

Opens a local PDF read-only, walks native text blocks only (no rendering,
OCR, attachments, network or other files) and classifies each physical page.
Scale values found here are hints only; a local engine verifies scale
independently from dimension chains.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import pymupdf

MAX_PAGES = 200
MAX_TITLE_LEN = 160
MAX_REASON_LEN = 200
MAX_SCALES = 8
MAX_FILE_BYTES = 512 * 1024 * 1024
SCALE_MIN, SCALE_MAX = 1, 10000
# Title candidates must be short lines; long paragraphs are generic mentions.
MAX_CANDIDATE_LEN = 120


class IntakeError(ValueError):
    """Raised for inputs that cannot be accepted (message is user-facing, Russian)."""


# --- patterns ---------------------------------------------------------------

_ROOF = re.compile(r"\bплан\s+кровли\b", re.IGNORECASE)
_FLOOR = re.compile(
    r"\bплан\s+(?:(?:типов(?:ого|ых)\s+)?[+\-−]?\d+(?:\s*[-–]\s*\d+)?"
    r"(?:\s*,\s*[+\-−]?\d+)*(?:\s*[-–]?\s*го)?\s+этаж\w*|"
    r"(?:первого|второго|третьего|типового|подвального|цокольного|мансардного)\s+этаж\w*|"
    r"подвала|цоколя|мансарды)",
    re.IGNORECASE,
)
_TECH = re.compile(r"\bплан\s+(?:техэтаж\w*|техподполья|технического\s+этаж\w*)", re.IGNORECASE)
_REFERENCE = re.compile(
    r"\b(?:разрез\w*|фасад\w*|узел|узлы|узлов|детал\w*|сечени\w*|развертк\w*)\b",
    re.IGNORECASE,
)
# A plan title may follow a prefix ("Корпус 9. Секция 3. План 14 этажа"), but not a reference
# word or a mention ("см. план 1 этажа", "по плану").
_MENTION_TAIL = re.compile(r"(?:\bсм\.?|\bсогл\w*\.?|\bпо|\bна|\bк|\bот)\s*$", re.IGNORECASE)
# Table-of-contents style lines: leader dots or "лист N" / trailing page refs.
_TOC = re.compile(
    r"(?:\.{3,}|…{2,}|\bсодержание\b|\bведомость\s+(?:рабочих\s+)?чертежей\b|"
    r"\bсм\.\s*лист|\bсм\.\s*стр)",
    re.IGNORECASE,
)
_TOC_LINE_TAIL = re.compile(r"\s(?:\.{2,}|\s{3,})\s*\d{1,3}\s*$")
# Clearly printed scale: optional "М"/"Масштаб", then 1:N (also "1 : N").
_SCALE = re.compile(
    r"(?<![\d.,:/])(?:М\s*|Масштаб\s*)?1\s*:\s*(\d{1,5})(?![\d.,:/])",
    re.IGNORECASE,
)


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _open(path: pathlib.Path) -> pymupdf.Document:
    if not isinstance(path, pathlib.Path):
        raise IntakeError("Ожидается путь к локальному файлу.")
    if not path.is_file():
        raise IntakeError("Файл не найден или не является обычным файлом.")
    size = path.stat().st_size
    if size == 0:
        raise IntakeError("Файл пуст.")
    if size > MAX_FILE_BYTES:
        raise IntakeError("Файл слишком большой.")
    with path.open("rb") as fh:  # read-only; header check before parsing
        if b"%PDF-" not in fh.read(1024):
            raise IntakeError("Файл не является PDF-документом.")
    try:
        doc = pymupdf.open(str(path), filetype="pdf")
    except Exception as exc:  # pymupdf raises various types for corrupt data
        raise IntakeError("PDF-файл повреждён или не может быть открыт.") from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise IntakeError("PDF-файл зашифрован или защищён паролем.")
        if not doc.is_pdf:
            raise IntakeError("Файл не является PDF-документом.")
        if doc.page_count <= 0:
            raise IntakeError("PDF-документ не содержит страниц.")
        if doc.page_count > MAX_PAGES:
            raise IntakeError(f"Слишком много страниц: более {MAX_PAGES}.")
    except BaseException:
        doc.close()
        raise
    return doc


def _lines(page: pymupdf.Page) -> list[tuple[str, float]]:
    """Return (line text, max font size) for native text lines only."""
    out: list[tuple[str, float]] = []
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    for block in data.get("blocks", []):
        if block.get("type") != 0:  # skip image blocks
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = " ".join("".join(s.get("text", "") for s in spans).split())
            if text:
                size = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
                out.append((text, size))
    return out


def _is_title(pattern: re.Pattern[str], head: str) -> bool:
    """The plan pattern occurs in the line, preceded by neither a reference word nor a mention."""
    found = pattern.search(head)
    if found is None:
        return False
    before = head[: found.start()]
    return not (_REFERENCE.search(before) or _MENTION_TAIL.search(before))


def _is_toc(text: str) -> bool:
    return bool(_TOC.search(text) or _TOC_LINE_TAIL.search(text))


def _scales(lines: list[tuple[str, float]]) -> list[int]:
    found: set[int] = set()
    for text, _ in lines:
        if _is_toc(text):
            continue
        for m in _SCALE.finditer(text):
            n = int(m.group(1))
            if SCALE_MIN <= n <= SCALE_MAX:
                found.add(n)
    return sorted(found)[:MAX_SCALES]


def _classify(lines: list[tuple[str, float]]) -> tuple[str, str, str]:
    """Return (kind, title, reason). Conservative: ambiguity -> unknown."""
    # Title candidates: short, non-TOC lines; larger font ranks first.
    cands = [
        (t, s) for t, s in lines if len(t) <= MAX_CANDIDATE_LEN and not _is_toc(t)
    ]
    cands.sort(key=lambda ts: -ts[1])

    hits: dict[str, list[str]] = {"roof_plan": [], "floor_plan": [], "technical_plan": []}
    refs: list[str] = []
    for text, _ in cands:
        # A line starting with a reference word stays a reference. A plan title may follow a
        # prefix ("Корпус 9. Секция 3. План 14 этажа"), but not a reference word or a mention.
        head = text.lstrip(" «\"'")
        if _REFERENCE.match(head):
            refs.append(text)
        elif _is_title(_ROOF, head):
            hits["roof_plan"].append(text)
        elif _is_title(_TECH, head):
            hits["technical_plan"].append(text)
        elif _is_title(_FLOOR, head):
            hits["floor_plan"].append(text)

    kinds = [k for k, v in hits.items() if v]
    if len(kinds) == 1:
        kind = kinds[0]
        distinct = {_SCALE.sub("", text).strip(" .()").casefold() for text in hits[kind]}
        if len(distinct) > 1:
            return "unknown", hits[kind][0], "Несколько заголовков планов на странице. Нужен отдельный лист."
        return kind, hits[kind][0], "Найден заголовок плана в нативном тексте."
    if len(kinds) > 1:
        # Several distinct plan titles on one sheet: do not guess.
        first = next(t for t, _ in cands if any(t in v for v in hits.values()))
        return "unknown", first, "Несколько разных типов планов на странице."
    if refs:
        return "reference", refs[0], "Только разрезы/фасады/узлы, план не найден."
    return "unknown", "", "Заголовок плана не найден."


def inspect_pdf(path: pathlib.Path) -> dict[str, Any]:
    """Inspect a local PDF and return one bounded record per physical page."""
    doc = _open(path)
    try:
        pages: list[dict[str, Any]] = []
        for index in range(doc.page_count):
            try:
                lines = _lines(doc.load_page(index))
            except Exception:
                lines = []  # unreadable page content -> conservative fallback
            if not lines:
                kind, title, reason, scales = "unknown", "", "Нет нативного текста.", []
            else:
                kind, title, reason = _classify(lines)
                scales = _scales(lines)
            pages.append(
                {
                    "pdf_page": index + 1,
                    "title": _clip(title, MAX_TITLE_LEN),
                    "kind": kind,
                    # Only plan kinds with a found title are selected.
                    "selected": kind in {"floor_plan", "roof_plan", "technical_plan"},
                    "scale_labels": scales,
                    "reason": _clip(reason, MAX_REASON_LEN),
                }
            )
        return {"page_count": doc.page_count, "pages": pages}
    finally:
        doc.close()
