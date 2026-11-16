"""Виды листа: связные области путей и картинок, заголовки видов и их оси.

Вид — связная область занятости листа (сетка `view_grid_pt`), куски которой разделены не больше чем
`view_gap_pt`; рамка листа и крупные пути (больше `view_big_item_ratio` листа) в занятость не
входят. Область меньше `view_min_pt` по любой стороне — не вид (подчёркивание заголовка, выноска,
штамп мелкий).

Заголовок вида — строка текста по `title_regex`: «Фасад в осях 1-5», «Корпус 14. Фасад в осях
21.1-21.2», «Фасад 1-13 ( 1 : 100)», «Фасад в осях 1-5. Квартирография». Оси заголовка — первая и
вторая марки; на одной строке несколько фасадов («Фасад в осях 3.1-3.6. Фасад в осях 3.А-3.Г») —
несколько заголовков. Прочие заголовки (`other_title_regex`: разрез, план, узел) тоже привязываются
к видам, чтобы разрез на листе фасадов не стал фасадом. Заголовок достаётся ближайшему виду не
дальше `view_title_reach_pt`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cad_facades.extract import Box, PageData, TextLine
from cad_facades.params import Params


@dataclass(frozen=True, slots=True)
class Title:
    box: Box
    text: str
    facade: bool
    axis_from: str | None
    axis_to: str | None
    corps: str | None
    section: str | None


def _dilate(occ: NDArray[np.bool_], r: int) -> NDArray[np.bool_]:
    out = occ.copy()
    for _ in range(r):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def components(occ: NDArray[np.bool_]) -> list[tuple[int, int, int, int]]:
    """Габариты связных областей сетки (4-связность по отрезкам строк): (r0, c0, r1, c1)."""
    runs: list[tuple[int, int, int]] = []  # строка, столбец начала, столбец конца (вкл.)
    row_runs: list[list[int]] = []
    for r in range(occ.shape[0]):
        row = occ[r].astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row, [0]))))
        ids: list[int] = []
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            ids.append(len(runs))
            runs.append((r, int(start), int(stop) - 1))
        row_runs.append(ids)
    parent = list(range(len(runs)))
    for r in range(1, len(row_runs)):
        prev, cur = row_runs[r - 1], row_runs[r]
        i = 0
        for k in cur:
            _, a0, a1 = runs[k]
            while i < len(prev) and runs[prev[i]][2] < a0:
                i += 1
            j = i
            while j < len(prev) and runs[prev[j]][1] <= a1:
                ra, rb = _find(parent, prev[j]), _find(parent, k)
                if ra != rb:
                    parent[rb] = ra
                j += 1
    boxes: dict[int, list[int]] = {}
    for k, (r, a0, a1) in enumerate(runs):
        root = _find(parent, k)
        b = boxes.get(root)
        if b is None:
            boxes[root] = [r, a0, r, a1]
        else:
            b[0], b[1], b[2], b[3] = min(b[0], r), min(b[1], a0), max(b[2], r), max(b[3], a1)
    return [(b[0], b[1], b[2], b[3]) for b in boxes.values()]


def view_boxes(page: PageData, p: Params) -> list[Box]:
    """Прямоугольники видов листа в пт отображаемой страницы."""
    cell = page.cell
    r = max(1, math.ceil(p.num("view_gap_pt") / 2 / cell))
    min_side = p.num("view_min_pt")
    out: list[Box] = []
    for r0, c0, r1, c1 in components(_dilate(page.occ, r)):
        box = Box(
            max((c0 + r) * cell, 0.0),
            max((r0 + r) * cell, 0.0),
            min((c1 + 1 - r) * cell, page.width),
            min((r1 + 1 - r) * cell, page.height),
        )
        if box.w >= min_side and box.h >= min_side:
            out.append(box)
    out.sort(key=lambda b: (round(b.y0 / 50), b.x0))
    return out


_SPLIT = re.compile(r"(?=(?:Корпус\s*\S+?\.?\s*)?[Фф]асад\s)")


def _axis_pair(text: str, p: Params) -> tuple[str | None, str | None]:
    for name in ("title_axes_spaced_regex", "title_axes_regex"):
        m = re.search(p.text(name), text)
        if m:
            return m.group(1).strip(" .,"), m.group(2).strip(" .,(")
    return None, None


def titles(page: PageData, p: Params) -> list[Title]:
    """Заголовки видов листа: фасады с осями, корпусом и секцией; прочие — без осей."""
    facade_re = re.compile(p.text("title_regex"))
    other_re = re.compile(p.text("other_title_regex"))
    skip_re = re.compile(p.text("title_skip_regex"))
    corps_re = re.compile(p.text("title_corps_regex"))
    section_re = re.compile(p.text("title_section_regex"))
    out: list[Title] = []
    for line in page.lines:
        text = " ".join(line.text.split())
        if skip_re.search(text):
            continue
        if facade_re.search(text):
            out.extend(_facade_titles(line, text, p, corps_re, section_re))
        elif other_re.search(text):
            out.append(Title(line.box, text, False, None, None, None, None))
    return out


def _facade_titles(
    line: TextLine, text: str, p: Params, corps_re: re.Pattern[str], section_re: re.Pattern[str]
) -> list[Title]:
    corps_m, section_m = corps_re.search(text), section_re.search(text)
    corps = corps_m.group(1) if corps_m else None
    section = section_m.group(1) if section_m else None
    parts = [part for part in _SPLIT.split(text) if part.strip()]
    found: list[Title] = []
    for part in parts:
        if not re.search(p.text("title_regex"), part):
            continue
        a, b = _axis_pair(part, p)
        found.append(Title(line.box, part.strip(), True, a, b, corps, section))
    return found or [Title(line.box, text, True, None, None, corps, section)]


def assign_titles(boxes: list[Box], found: list[Title], p: Params) -> dict[int, list[Title]]:
    """Заголовок — ближайшему виду не дальше `view_title_reach_pt` (индекс вида → заголовки)."""
    reach = p.num("view_title_reach_pt")
    out: dict[int, list[Title]] = {}
    for title in found:
        best: tuple[float, int] | None = None
        for i, box in enumerate(boxes):
            gap = box.gap(title.box)
            if gap <= reach and (best is None or gap < best[0]):
                best = (gap, i)
        if best is not None:
            out.setdefault(best[1], []).append(title)
    return out
