"""Диагностическая привязка планов одного корпуса по именованным осям.

Вход — координаты в исходных PDF-пунктах. Матрица для Canvas переводит
визуальные пункты одного листа в визуальные пункты другого. Коэффициенты
масштаба заданы движком, по отклонениям подбирается только перенос.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

from cad_monolith.axes import GOST_AXIS_LETTERS
from cad_monolith.scale import ScaleInfo

type Point = tuple[float, float]
type Matrix = tuple[float, float, float, float, float, float]
MIN_COMMON = 3


@dataclass(frozen=True)
class View:
    building: str
    digits: Mapping[str, float]
    letters: Mapping[str, float]
    axis_rotation: int
    page_rotation: int
    size_pt: Point
    scale: ScaleInfo


@dataclass(frozen=True)
class Alignment:
    display_matrix: Matrix
    residuals_mm: dict[str, float]
    spans_mm: dict[str, float]
    max_node_mm: float
    max_span_relative: float
    missing: tuple[str, ...]
    extra: tuple[str, ...]


def _rank(label: str, building: str, digit: bool) -> int:
    head, sep, suffix = label.partition("/")
    if not sep or suffix != building or not suffix:
        raise ValueError("wrong_building")
    if digit and head.isascii() and head.isdigit() and int(head) > 0:
        return int(head)
    if not digit and len(head) == 1 and head in GOST_AXIS_LETTERS:
        return GOST_AXIS_LETTERS.index(head)
    raise ValueError("invalid_label")


def _family(coords: Mapping[str, float], building: str, digit: bool) -> tuple[list[str], int]:
    ranked = sorted((_rank(k, building, digit), k) for k in coords)
    if len(ranked) < MIN_COMMON or not all(math.isfinite(v) for v in coords.values()):
        raise ValueError("invalid_family")
    labels = [k for _, k in ranked]
    sign = 1 if coords[labels[-1]] > coords[labels[0]] else -1
    if (len({n for n, _ in ranked}) != len(labels)
            or any(sign * (coords[b] - coords[a]) <= 0 for a, b in pairwise(labels))):
        raise ValueError("nonmonotone")
    return labels, sign


def _scale(view: View) -> float:
    k = view.scale.mm_per_pt
    if (not view.scale.confirmed or k is None or not math.isfinite(k) or k <= 0
            or view.scale.source not in ("axis_grid", "dimension_chains")
            or view.scale.engine_status != "dimension_checks_passed"):
        raise ValueError("unconfirmed_scale")
    if (view.page_rotation not in (0, 90, 180, 270) or view.axis_rotation not in (0, 90)
            or not all(math.isfinite(d) and d > 0 for d in view.size_pt)):
        raise ValueError("invalid_page")
    return k


def _visual(view: View, u: float, v: float) -> Point:
    x, y = (v, u) if view.axis_rotation == 90 else (u, v)
    w, h = view.size_pt
    return {0: (x, y), 90: (w-y, x), 180: (w-x, h-y), 270: (y, h-x)}[view.page_rotation]


def _raw(view: View, x: float, y: float) -> Point:
    w, h = view.size_pt
    u, v = {0: (x, y), 90: (y, w-x), 180: (w-x, h-y), 270: (h-y, x)}[view.page_rotation]
    return (v, u) if view.axis_rotation == 90 else (u, v)


def align(reference: View, moving: View) -> Alignment:
    """Робастный перенос по общим маркам без растяжения, зеркалирования и подмены осей."""
    if reference.building != moving.building:
        raise ValueError("wrong_building")
    k_ref, k_src = _scale(reference), _scale(moving)
    building = reference.building
    residuals: dict[str, float] = {}
    spans: dict[str, float] = {}
    missing: list[str] = []
    extra: list[str] = []
    transforms: list[tuple[float, float]] = []
    worst: list[float] = []
    relative = 0.0
    for digit, ref, src in ((True, reference.digits, moving.digits),
                            (False, reference.letters, moving.letters)):
        labels, ref_sign = _family(ref, building, digit)
        others, src_sign = _family(src, building, digit)
        common = [a for a in labels if a in src]
        if len(common) < MIN_COMMON:
            raise ValueError("insufficient_common_axes")
        missing.extend(a for a in labels if a not in src)
        extra.extend(a for a in others if a not in ref)
        factor = ref_sign * src_sign * k_src / k_ref
        offset = statistics.median(ref[a] - factor * src[a] for a in common)
        transforms.append((factor, offset))
        for a in common:
            residuals[a] = ref_sign * (factor * src[a] + offset - ref[a]) * k_ref
        worst.append(max(abs(residuals[a]) for a in common))
        for a, b in pairwise(common):
            expected = abs(ref[b]-ref[a]) * k_ref
            diff = abs(src[b]-src[a]) * k_src - expected
            spans[f"{a}…{b}"] = diff
            relative = max(relative, abs(diff)/expected)

    (sx, tx), (sy, ty) = transforms

    def project(x: float, y: float) -> Point:
        u, v = _raw(moving, x, y)
        return _visual(reference, sx*u+tx, sy*v+ty)

    e, f = project(0, 0)
    ax, ay = project(1, 0)
    bx, by = project(0, 1)
    matrix = (ax-e, ay-f, bx-e, by-f, e, f)
    if not all(math.isfinite(v) for v in matrix) or (ax-e)*(by-f)-(bx-e)*(ay-f) <= 0:
        raise ValueError("reflection_or_invalid_transform")
    return Alignment(matrix, residuals, spans, math.hypot(*worst), relative,
                     tuple(missing), tuple(extra))
