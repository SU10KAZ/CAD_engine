"""Сборка facades.json: страницы → виды фасадов → оси, отметки, привязка, этажи, окна.

Все `bbox` — `[x0, y0, x1, y1]` в долях отображаемой страницы (как у разрезов `cad_sections`).
Высоты — мм от ±0,000 по отметкам вида (`z`), горизонталь окна — мм вдоль фасада от марки первой оси
заголовка (`u`, слева направо, тем же масштабом листа, что и высоты). Всё — кандидат: в расчёт после
проверки человеком.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from cad_facades.axes import Axis, view_axes
from cad_facades.errors import FacadesError, Issue
from cad_facades.extract import Box, PageData, read_page
from cad_facades.floors import floor_out, read_floors
from cad_facades.marks import Fit, Mark, SegIndex, fit, read_marks
from cad_facades.params import Params, load_params
from cad_facades.version import GENERATOR_VERSION, SCHEMA
from cad_facades.views import Title, assign_titles, titles, view_boxes
from cad_facades.windows import WindowBox, find_windows, snap_mm

OUT_NAME = "facades.json"


@dataclass(frozen=True, slots=True)
class _View:
    box: Box
    title: Title


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_cover(page: PageData, box: Box) -> float:
    area = box.area()
    if area <= 0:
        return 0.0
    return min(1.0, sum(box.overlap(img) for img in page.images) / area)


def _origin(axes: Sequence[Axis], title: Title) -> Axis | None:
    if not axes:
        return None
    named = [a for a in axes if a.label == title.axis_from]
    return named[0] if named else axes[0]


def _mark_out(page: PageData, m: Mark, used: bool, f: Fit) -> dict[str, object]:
    return {
        "value_mm": m.value_mm,
        "text": m.text,
        "bbox": page.norm(m.box),
        "tip": None
        if m.tip_y is None or m.tip_x is None
        else [
            round(m.tip_x / page.width, 5),
            round(m.tip_y / page.height, 5),
        ],
        "used": used,
        "fit_dev_mm": None
        if m.tip_y is None or f.status not in ("fitted", "weak")
        else round((f.z(m.tip_y) or 0.0) - m.value_mm),
    }


def _window_out(page: PageData, w: WindowBox, f: Fit, origin: Axis | None) -> dict[str, object]:
    k = f.k or 0.0
    z_top, z_bottom = f.z(w.box.y0) or 0.0, f.z(w.box.y1) or 0.0
    return {
        "bbox": page.norm(w.box),
        "u0_mm": None if origin is None else snap_mm((w.box.x0 - origin.x) * k),
        "u1_mm": None if origin is None else snap_mm((w.box.x1 - origin.x) * k),
        "width_mm": snap_mm(w.box.w * k),
        "z_bottom_mm": snap_mm(z_bottom),
        "z_top_mm": snap_mm(z_top),
        "height_mm": snap_mm(z_top - z_bottom),
        "cells": w.cells,
        "hatch": w.hatch,
        "sash": w.sash,
        "source": "observed",
    }


def _owner(boxes: Sequence[Box], i: int, margin: float) -> Callable[[float, float], bool]:
    """Точка принадлежит виду `i`: в его запасе `margin` и ближе к нему, чем к другим видам."""
    area = boxes[i].grow(margin)

    def owns(x: float, y: float) -> bool:
        if not area.contains(x, y):
            return False
        point = Box(x, y, x, y)
        mine = boxes[i].gap(point)
        return all(mine <= b.gap(point) for j, b in enumerate(boxes) if j != i)

    return owns


def _view_out(
    page: PageData,
    n: int,
    view: _View,
    owns: Callable[[float, float], bool],
    index: SegIndex,
    p: Params,
    issues: list[Issue],
) -> dict[str, object] | None:
    """Вид фасада или `None`.

    Не вид: область без марок осей и без привязки по знакам отметок (`fitted`/`weak`) — штамп с
    тем же названием листа, ведомость листов комплекта («Фасад в осях …» строкой таблицы на
    листе А4, 342 АР1.1 стр. 7–15), примечания. Числа в таких местах похожи на отметки, но знаков
    отметок у них нет, поэтому привязка — в лучшем случае `text_only`.
    """
    box, title = view.box, view.title
    marks = read_marks(page, owns, index, p)
    axes = view_axes(page, owns, p)
    f = fit(marks, p)
    if not axes and f.status not in ("fitted", "weak"):
        return None
    floors = read_floors(page, owns, marks, p)
    cover = _image_cover(page, box)
    body = "raster" if cover >= p.num("raster_cover_min") else "vector"
    origin = _origin(axes, title)
    nbox = page.norm(box)
    bbox = (nbox[0], nbox[1], nbox[2], nbox[3])

    def issue(code: str, message: str) -> None:
        issues.append(Issue(code, f"{title.text}: {message}", page.index, bbox))

    windows: list[WindowBox] = []
    if f.status in ("fitted", "weak") and f.k is not None:
        if body == "vector":
            windows = find_windows(page.segs, box, f.k, p)
            if not windows:
                issue("facade_windows_none", "окна не найдены (нет рам со штриховкой стекла)")
    elif f.status == "text_only":
        issue(
            "facade_scale_text_only",
            "у отметок нет знака в векторах: уровни известны только числами, окна не строятся",
        )
    else:
        issue("facade_scale_missing", "отметок с согласным масштабом меньше двух: окна не строятся")
    if f.status == "weak":
        issue("facade_scale_weak", "привязка по двум отметкам без проверки третьей")
    if body == "raster":
        issue(
            "facade_raster", "фасад нарисован картинкой: окна по листу не читаются, только отметки"
        )
    if not axes:
        issue("facade_axes_missing", "марки осей вида не найдены: горизонталь не привязана")
    elif title.axis_from is not None and title.axis_from not in {a.label for a in axes}:
        issue("facade_axis_from_missing", f"марки оси {title.axis_from} из заголовка нет под видом")
    if title.axis_from is None:
        issue("facade_title_axes_missing", "в заголовке вида не прочитаны оси")
    used = set(f.used)
    k = f.k if f.status in ("fitted", "weak") else None
    return {
        "id": f"p{page.index}v{n}",
        "page_index": page.index,
        "bbox": nbox,
        "title": title.text,
        "axis_from": title.axis_from,
        "axis_to": title.axis_to,
        "corps": title.corps,
        "section": title.section,
        "body": body,
        "image_cover": round(cover, 3),
        "scale": {
            "status": f.status,
            "mm_per_pt": None if f.k is None else round(f.k, 4),
            "residual_mm": None if f.residual_mm is None else round(f.residual_mm, 1),
            "marks_used": len(used),
        },
        "axes": [
            {
                "label": a.label,
                "label_full": a.full,
                "x": round(a.x / page.width, 5),
                "y": round(a.y / page.height, 5),
                "u_mm": None if origin is None or k is None else snap_mm((a.x - origin.x) * k),
            }
            for a in axes
        ],
        "marks": [_mark_out(page, m, i in used, f) for i, m in enumerate(marks)],
        "floors": [floor_out(page, fl, f) for fl in floors],
        "windows": [_window_out(page, w, f, origin) for w in windows],
    }


def _facade_views(page: PageData, p: Params) -> tuple[list[_View], list[Box]]:
    """Виды фасадов листа и все виды листа (для принадлежности текста ближайшему виду)."""
    boxes = view_boxes(page, p)
    found = titles(page, p)
    assigned = assign_titles(boxes, found, p)
    views: list[_View] = []
    for i, box in enumerate(boxes):
        facade = [t for t in assigned.get(i, []) if t.facade]
        if facade:
            facade.sort(key=lambda t: box.gap(t.box))
            views.append(_View(box, facade[0]))
    return views, boxes


def _page_has_title(page: pymupdf.Page, p: Params) -> bool:
    facade_re = re.compile(p.text("title_regex"))
    skip_re = re.compile(p.text("title_skip_regex"))
    for line in str(page.get_text("text")).splitlines():
        text = " ".join(line.split())
        if facade_re.search(text) and not skip_re.search(text):
            return True
    return False


def extract_facades(
    pdf: Path, pages: Sequence[int] | None, params_path: Path | None
) -> dict[str, object]:
    p = load_params(params_path)
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise FacadesError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    issues: list[Issue] = []
    views_out: list[dict[str, object]] = []
    scanned: list[int] = []
    try:
        if pages is not None:
            bad = [i for i in pages if not 0 <= i < doc.page_count]
            if bad:
                raise FacadesError("bad_page", f"в PDF нет страниц с индексами {bad}")
            candidates = list(pages)
        else:
            candidates = [i for i in range(doc.page_count) if _page_has_title(doc[i], p)]
        for index in candidates:
            page = read_page(doc[index], index, p)
            scanned.append(index)
            views, boxes = _facade_views(page, p)
            if not views:
                issues.append(
                    Issue(
                        "facade_views_none", "на листе не найдено видов фасада с заголовком", index
                    )
                )
                continue
            seg_index = SegIndex(page.segs, p)
            margin = p.num("view_margin_pt")
            n = 0
            for view in views:
                owns = _owner(boxes, boxes.index(view.box), margin)
                out = _view_out(page, n + 1, view, owns, seg_index, p, issues)
                if out is not None:
                    n += 1
                    views_out.append(out)
    finally:
        doc.close()
    if not views_out:
        raise FacadesError("facades_not_found", "в PDF не найдено видов фасада с заголовком")
    return {
        "schema": SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "params": {"version": p.version, "sha256": p.sha256},
        "source": {"pdf_sha256": _sha256(pdf), "pages": scanned},
        "views": views_out,
        "issues": [i.out() for i in issues],
    }


def write_facades(out: Path, data: dict[str, object]) -> None:
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
