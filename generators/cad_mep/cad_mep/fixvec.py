"""А4: УГО сантехприборов по векторам плана АР: серые штрихи оборудования, группы, класс.

Правила переписаны из engine/source/АР_Обработка/90_Пайплайн: pipeline.category (серые штрихи
0.667/0.824 — оборудование), element_catalog.py (поиск кандидатов: двухступенчатая группировка по
рамкам путей 85 и 15 мм, размер не менее 250 мм, classify_equipment) и
templates/element-reference-v1.json (equipment_rules: габариты и число путей). Код каталога не
импортируется: он тянет конвейер АР.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from shapely import STRtree
from shapely.geometry import box

from cad_mep import pdfsrc

if TYPE_CHECKING:
    from pathlib import Path

    from cad_mep.frame import Frame
    from cad_mep.params import Params

Rects = NDArray[np.float64]  # (n, 4): x0, y0, x1, y1 в локальных мм, y вверх


@dataclass(frozen=True)
class Group:
    """Связная группа серых путей: габарит рамки, число путей, класс (None — не подошла)."""

    cls: str | None
    cx: float
    cy: float
    long_mm: float
    short_mm: float
    paths: int


def read_gray_rects(
    pdf: Path,
    page_index: int,
    zone: tuple[float, float, float, float],
    frame: Frame,
    params: Params,
) -> Rects:
    """Рамки серых штриховых путей страницы (цвет оборудования) в локальных мм."""
    pt = pdfsrc.read_gray_rects(
        pdf, page_index, zone, params.nums("fix_stroke_gray"), params.num("fix_stroke_gray_tol")
    )
    fr = frame
    out = np.empty_like(pt)
    out[:, 0] = (pt[:, 0] - fr.ox) * fr.scale - fr.x0
    out[:, 2] = (pt[:, 2] - fr.ox) * fr.scale - fr.x0
    out[:, 1] = (fr.oy - pt[:, 3]) * fr.scale - fr.y0
    out[:, 3] = (fr.oy - pt[:, 1]) * fr.scale - fr.y0
    return out


def join(rects: Rects, idx: list[int], dist: float) -> list[list[int]]:
    """Группы путей из idx: рамки ближе dist друг к другу (или пересекаются) — одна группа."""
    if not idx:
        return []
    shapes = [box(*rects[i]) for i in idx]
    tree = STRtree(shapes)
    parent = list(range(len(idx)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, s in enumerate(shapes):
        for j in tree.query(s.buffer(dist), predicate="intersects").tolist():
            a, b = find(i), find(int(j))
            if a != b:
                parent[b] = a
    out: dict[int, list[int]] = {}
    for k, i in enumerate(idx):
        out.setdefault(find(k), []).append(i)
    return list(out.values())


def classify(
    params: Params, long_mm: float, short_mm: float, paths: int, allowed: list[str]
) -> str | None:
    """Класс с наименьшим нормированным отклонением габарита (габарит и число путей в диапазоне).

    Кроме fix_dims_<класс> у класса могут быть варианты УГО (fix_dims_variants: класс=ключ).
    """
    best: tuple[str, float] | None = None
    tol = params.num("fix_dims_tol_mm")
    for cls in allowed:
        for key in (f"fix_dims_{cls}", *_variants(params).get(cls, ())):
            lo_l, hi_l, lo_s, hi_s, lo_n, hi_n = params.nums(key)
            if not (
                lo_l - tol <= long_mm <= hi_l + tol
                and lo_s - tol <= short_mm <= hi_s + tol
                and lo_n <= paths <= hi_n
            ):
                continue
            score = max(
                abs(long_mm - (lo_l + hi_l) / 2) / ((hi_l - lo_l) / 2 or 1.0),
                abs(short_mm - (lo_s + hi_s) / 2) / ((hi_s - lo_s) / 2 or 1.0),
            )
            if best is None or score < best[1]:
                best = (cls, score)
    return best[0] if best else None


def _variants(params: Params) -> dict[str, tuple[str, ...]]:
    """fix_dims_variants «класс=ключ1,ключ2» -> {класс: ключи параметров габаритов}."""
    out: dict[str, tuple[str, ...]] = {}
    for e in params.texts("fix_dims_variants"):
        cls, _, keys = e.partition("=")
        out[cls.strip()] = tuple(k.strip() for k in keys.split(",") if k.strip())
    return out


def _group(params: Params, rects: Rects, ids: list[int], allowed: list[str]) -> Group:
    r = rects[ids]
    w, h = float(r[:, 2].max() - r[:, 0].min()), float(r[:, 3].max() - r[:, 1].min())
    long_mm, short_mm = max(w, h), min(w, h)
    return Group(
        classify(params, long_mm, short_mm, len(ids), allowed),
        float((r[:, 0].min() + r[:, 2].max()) / 2),
        float((r[:, 1].min() + r[:, 3].max()) / 2),
        long_mm,
        short_mm,
        len(ids),
    )


def find_groups(
    params: Params, rects: Rects, comp_of: NDArray[np.int64], allowed_of: dict[int, list[str]]
) -> dict[int, list[Group]]:
    """Группы серых путей по помещениям: сначала целые символы (join_symbol), остаток — по частям.

    comp_of — помещение рамки каждого пути (0 — не мокрое помещение). Группа учитывается, если
    max(габарит) не меньше fix_min_size_mm; не подошедшая ни под один класс — Group.cls None.
    """
    sym, part = params.num("fix_join_symbol_mm"), params.num("fix_join_part_mm")
    min_size = params.num("fix_min_size_mm")
    idx = [i for i in range(len(rects)) if int(comp_of[i]) in allowed_of]
    out: dict[int, list[Group]] = {}

    def comp_for(ids: list[int]) -> int:
        """Помещение группы — то, в котором лежит большинство её путей."""
        return Counter(int(comp_of[i]) for i in ids).most_common(1)[0][0]

    claimed: set[int] = set()
    symbols = set(params.texts("fix_symbol_classes"))
    for ids in join(rects, idx, sym):
        cid = comp_for(ids)
        g = _group(params, rects, ids, [c for c in allowed_of[cid] if c in symbols])
        if g.cls is not None and g.long_mm >= min_size:
            out.setdefault(cid, []).append(g)
            claimed.update(ids)
    for ids in join(rects, [i for i in idx if i not in claimed], part):
        cid = comp_for(ids)
        g = _group(params, rects, ids, allowed_of[cid])
        if g.long_mm >= min_size:
            out.setdefault(cid, []).append(g)
    return out
