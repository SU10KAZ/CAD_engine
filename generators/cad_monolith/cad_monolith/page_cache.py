"""Ленивый снимок одного открытого Page, без глобального удержания PDF.

Движок читает документ без редактирования. После замены потока на месте
(тот же xref) нужно заново открыть страницу либо вызвать invalidate().
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import pymupdf
import shapely

from cad_monolith import version

EXTRACTION_VERSION = 3
_TEXT_BLOCK_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
Window = tuple[float, float, float, float]
Word = tuple[float, float, float, float, str, int, int, int]
Record = dict[str, Any]


@dataclass
class _Snapshot:
    key: tuple[object, ...]
    paths: list[Record] | None = None
    path_index: shapely.STRtree | None = None
    word_index: shapely.STRtree | None = None
    words: dict[Window | None, list[Word]] = field(default_factory=dict)
    blocks: dict[tuple[int, Window | None], list[Record]] = field(default_factory=dict)
    images: dict[bool, list[Record]] = field(default_factory=dict)
    text: str | None = None


def invalidate(page: pymupdf.Page) -> None:
    page.__dict__.pop("_cad_snapshot", None)
    # PyMuPDF сохраняет результат get_image_info(xrefs=True) без ключа кадра.
    page.__dict__.pop("_image_info", None)


def reads(page: pymupdf.Page) -> dict[str, int]:
    """Число нативных чтений через этот снимок, без повторных обращений к кешу."""
    saved = _snapshot(page)
    return {
        "drawings": int(saved.paths is not None),
        "words": len(saved.words),
        "blocks": len(saved.blocks),
        "text": int(saved.text is not None),
        "images": len(saved.images),
    }


def _snapshot(page: pymupdf.Page) -> _Snapshot:
    key = (
        EXTRACTION_VERSION, version.GENERATOR_VERSION, page.number, page.xref,
        page.rotation, tuple(page.cropbox), tuple(page.mediabox), tuple(page.get_contents()),
    )
    saved: _Snapshot | None = getattr(page, "_cad_snapshot", None)
    if saved is None or saved.key != key:
        invalidate(page)
        saved = _Snapshot(key)
        page.__dict__["_cad_snapshot"] = saved
    return saved


# У PyMuPDF даже координаты изменяемы. Контейнеры выдаём свежими, вершины
# разделяем только в неизменяемом виде, сохраняя методы и isinstance PyMuPDF.
@dataclass(frozen=True, eq=False, repr=False)
class _Point(pymupdf.Point):
    x: float
    y: float


@dataclass(frozen=True, eq=False, repr=False)
class _Rect(pymupdf.Rect):
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, eq=False, repr=False)
class _Quad(pymupdf.Quad):
    ul: _Point
    ur: _Point
    ll: _Point
    lr: _Point


def _freeze(item: tuple[Any, ...]) -> tuple[Any, ...]:
    if item[0] == "re":
        a, b, c, d = item[1]
        return "re", _Rect(min(a, c), min(b, d), max(a, c), max(b, d)), item[2]
    if item[0] == "qu":
        return "qu", _Quad(*(_Point(p.x, p.y) for p in pymupdf.Quad(item[1])))
    if item[0] == "l":
        return "l", _Point(*item[1]), _Point(*item[2])
    return (item[0], *(_Point(*p) for p in item[1:]))


def _bounds(rect: pymupdf.Rect) -> Window:
    return rect.x0, rect.y0, rect.x1, rect.y1


def drawings(
    page: pymupdf.Page, *, extended: bool = False, clip: pymupdf.Rect | None = None
) -> list[Record]:
    """clip — грубый отбор по bbox, не обрезка; порядок PDF сохраняется."""
    if extended and clip is not None:
        raise ValueError("Нельзя отбрасывать родителей clip/group")
    saved = _snapshot(page)
    if saved.paths is None:
        # Нативные кортежи сразу переводим в неизменяемые координаты.
        # get_drawings сначала создаёт вторую, изменяемую копию каждой вершины.
        paths = page.get_cdrawings(extended=True)
        for path in paths:
            key = "scissor" if path["type"] == "clip" else "rect"
            path[key] = _Rect(*path[key])
            if path["type"] == "s":
                path.setdefault("fill", None)
                path.setdefault("fill_opacity", None)
                path.setdefault("even_odd", None)
            elif path["type"] == "f":
                for field_name in ("closePath", "color", "width", "lineCap",
                                   "lineJoin", "dashes", "stroke_opacity"):
                    path.setdefault(field_name, None)
            if "items" in path:
                path["items"] = [_freeze(item) for item in path["items"]]
        saved.paths = paths
    paths = saved.paths
    if clip is not None and paths:
        if saved.path_index is None:
            bounds = [p["scissor"] if p["type"] == "clip" else p["rect"] for p in paths]
            saved.path_index = shapely.STRtree(shapely.box(
                [r.x0 for r in bounds], [r.y0 for r in bounds],
                [r.x1 for r in bounds], [r.y1 for r in bounds],
            ))
        paths = [paths[i] for i in sorted(saved.path_index.query(shapely.box(*_bounds(clip))))]
    result = []
    for path in paths:
        if not extended and path["type"] in ("clip", "group"):
            continue
        copy = path.copy()
        if not extended:
            copy.pop("level")
        if "items" in path:
            copy["items"] = path["items"].copy()
        result.append(copy)
    return result


def words(page: pymupdf.Page, *, clip: pymupdf.Rect | None = None) -> list[Word]:
    """Нативный clip может разрезать слово: не подменять фильтрацией готовых слов."""
    saved = _snapshot(page)
    key = None if clip is None else _bounds(clip)
    if key not in saved.words:
        saved.words[key] = page.get_text("words", clip=clip)
    return saved.words[key].copy()


def region_words(page: pymupdf.Page, region: Window) -> list[Word]:
    """Центры слов в нормализованных координатах повёрнутого листа, включая границу."""
    saved = _snapshot(page)
    if saved.word_index is None:
        ws = words(page)
        rect, matrix = page.rect, page.rotation_matrix
        centers = [
            pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) * matrix for w in ws
        ]
        saved.word_index = shapely.STRtree(
            [shapely.Point(c.x / rect.width, c.y / rect.height) for c in centers]
        )
    return [saved.words[None][i] for i in sorted(saved.word_index.query(shapely.box(*region)))]


def blocks(
    page: pymupdf.Page, *, flags: int = _TEXT_BLOCK_FLAGS, clip: pymupdf.Rect | None = None
) -> list[Record]:
    """По умолчанию извлекаем только текст; явные флаги передаём без изменений."""
    saved = _snapshot(page)
    key = flags, None if clip is None else _bounds(clip)
    if key not in saved.blocks:
        saved.blocks[key] = page.get_text("dict", flags=flags, clip=clip)["blocks"]
    return deepcopy(saved.blocks[key])


def text(page: pymupdf.Page) -> str:
    saved = _snapshot(page)
    if saved.text is None:
        saved.text = page.get_text("text")
    return saved.text


def images(page: pymupdf.Page, *, xrefs: bool = False) -> list[Record]:
    saved = _snapshot(page)
    if xrefs not in saved.images:
        saved.images[xrefs] = deepcopy(page.get_image_info(xrefs=xrefs))
    return deepcopy(saved.images[xrefs])
