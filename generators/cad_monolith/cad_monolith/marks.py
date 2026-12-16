"""Марки вертикальных конструкций из текста листа и привязка к элементам.

Пм2-200-1200-3060 (пилон: толщина-ширина-высота), Км01-500-1000-3970 (колонна),
Стм3-200-1800-3860 и Стм02-200 (стена). Только детерминированный текст PDF и геометрия.
Привязка 1:1 «марка → прямоугольный элемент» по совпадению размеров и расстоянию от подписи
до контура.
"""

from __future__ import annotations

import re
from typing import Any

import pymupdf
from shapely.geometry import Point

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.elements import El
from cad_monolith.params import Params

Mark = dict[str, Any]


def parse_marks(page: pymupdf.Page, win: Window, p: Params) -> list[Mark]:
    rx = re.compile(p.text("mark_regex"))
    norm = p.mapping("mark_prefix_normalize")
    cls_by = p.mapping("mark_prefix_class")
    out: list[Mark] = []
    for w in page_cache.words(page):
        if not (win[0] <= w[0] <= win[2] and win[1] <= w[1] <= win[3]):
            continue
        m = rx.match(str(w[4]))
        if not m:
            continue
        pre, num, f = m.group(1), m.group(2), [float(x) for x in m.group(3).split("-")]
        prefix = norm.get(pre, pre)
        series = prefix + num
        t = b = h = None
        if prefix in p.texts("mark_post_prefixes"):
            if len(f) == 3:
                t, b, h = f
            elif len(f) == 2:
                t, h = f
        elif len(f) == 1:
            t = f[0]
        elif len(f) == 2:
            t, h = f
        else:
            t, b, h = f
        out.append(
            {
                "text": str(w[4]),
                "series": series,
                "prefix": prefix,
                "cls": cls_by[prefix],
                "t": t,
                "b": b,
                "h": h,
                "pt": ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2),
            }
        )
    return out


def _tol(v: float, lo: float, rel: float) -> float:
    return max(lo, rel * v)


def match_marks(marks: list[Mark], elements: list[El], p: Params) -> dict[str, dict[str, Any]]:
    """Жадная привязка по возрастанию расстояния: {id элемента: {mark, dist_pt, stage}}."""
    lo_t, lo_l, rel = (
        p.num("mark_tol_thickness_mm"),
        p.num("mark_tol_length_mm"),
        p.num("mark_tol_rel"),
    )
    max_dist = p.num("mark_max_dist_pt")
    geoms = {
        e.id: e.geom for e in elements if not e.details.get("complex") and "rect_L_mm" in e.details
    }
    cands: list[tuple[float, int, str]] = []
    for mi, mk in enumerate(marks):
        if mk["t"] is None or mk["b"] is None:
            continue
        lo, hi = sorted((mk["t"], mk["b"]))
        pt = Point(*mk["pt"])
        for e in elements:
            if e.id not in geoms:
                continue
            d = e.details
            if abs(d["rect_T_mm"] - lo) <= _tol(lo, lo_t, rel) and abs(d["rect_L_mm"] - hi) <= _tol(
                hi, lo_l, rel
            ):
                dist = geoms[e.id].distance(pt)
                if dist <= max_dist:
                    cands.append((dist, mi, e.id))
    cands.sort()
    used_m: set[int] = set()
    used_e: set[str] = set()
    res: dict[str, dict[str, Any]] = {}
    for dist, mi, eid in cands:
        if mi in used_m or eid in used_e:
            continue
        used_m.add(mi)
        used_e.add(eid)
        res[eid] = {"mark": marks[mi], "dist_pt": round(dist, 1), "stage": 1}
    # второй проход: марки «t-h» без ширины — по толщине и близости; стеновые марки — только к
    # элементам не короче заданной длины (простенки и пилоны чужие)
    cands2: list[tuple[float, int, str]] = []
    wall_prefix = p.text("mark_wall_prefix")
    wall_min = p.num("mark_wall_min_length_mm")
    for mi, mk in enumerate(marks):
        if mi in used_m or mk["t"] is None or mk["b"] is not None or not mk["h"]:
            continue
        pt = Point(*mk["pt"])
        for e in elements:
            if e.id not in geoms or e.id in used_e:
                continue
            d = e.details
            if abs(d["rect_T_mm"] - mk["t"]) > _tol(mk["t"], lo_t, rel):
                continue
            if mk["prefix"] == wall_prefix and d["rect_L_mm"] < wall_min:
                continue
            dist = geoms[e.id].distance(pt)
            if dist <= max_dist:
                cands2.append((dist, mi, e.id))
    cands2.sort()
    for dist, mi, eid in cands2:
        if mi in used_m or eid in used_e:
            continue
        used_m.add(mi)
        used_e.add(eid)
        res[eid] = {"mark": marks[mi], "dist_pt": round(dist, 1), "stage": 2}
    return res
