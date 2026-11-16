"""Конструкции: участки одной толщины с номиналом, видом (колонна, пилон, стена), id."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.cat import MeshError, Pt, RawPiece, decompose, min_rect_sides
from cad_walls.errors import Issue
from cad_walls.fill import Fill
from cad_walls.params import Params

MIN_AXIS_POINTS = 2


@dataclass
class Construction:
    id: str
    kind: str  # masonry | monolith_wall | monolith_pylon | monolith_column
    family: str  # masonry | monolith
    polygon: Polygon
    axis: list[list[Pt]]
    thickness_measured: float
    thickness_nominal: float | None
    length_axis: float
    source_layers: list[str] = field(default_factory=list)
    # параллельно axis: полигон участка линии до склейки одной толщины; в выходной JSON не выводится
    axis_parts: list[Polygon] = field(default_factory=list)

    @property
    def thickness(self) -> float:
        """Толщина для сопоставления: номинал, если он найден, иначе измеренная."""
        return (
            self.thickness_nominal
            if self.thickness_nominal is not None
            else self.thickness_measured
        )


def rect_thickness(area: float, perimeter: float) -> float:
    """Толщина прямоугольника по площади и периметру: t = (P/2 - sqrt((P/2)^2 - 4A)) / 2."""
    half = perimeter / 2
    return (half - math.sqrt(max(half * half - 4 * area, 0.0))) / 2


def match_nominal(t: float, nominals: tuple[float, ...], tol: float) -> float | None:
    best: float | None = None
    best_d = tol + 1e-9
    for nom in nominals:
        d = abs(t - nom)
        if d < best_d:
            best, best_d = nom, d
    return best


def _rect_piece(poly: Polygon) -> RawPiece:
    """Одна конструкция без разбиения: ось — средняя линия повёрнутого прямоугольника."""
    rect = poly.minimum_rotated_rectangle
    c = list(rect.exterior.coords) if isinstance(rect, Polygon) else []
    if len(c) < 4:
        return RawPiece(poly, [], [], [])
    a = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
    b = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
    if a >= b:  # длинная сторона c0-c1: ось между серединами коротких сторон
        p0 = ((c[0][0] + c[3][0]) / 2, (c[0][1] + c[3][1]) / 2)
        p1 = ((c[1][0] + c[2][0]) / 2, (c[1][1] + c[2][1]) / 2)
    else:
        p0 = ((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)
        p1 = ((c[3][0] + c[2][0]) / 2, (c[3][1] + c[2][1]) / 2)
    return RawPiece(poly, [[p0, p1]], [], [poly])


def _axis(raw: RawPiece) -> tuple[list[list[Pt]], list[Polygon]]:
    """Оси конструкции и полигоны их участков; нет оси — средняя линия описанного прямоугольника."""
    parts = (
        raw.axis_parts if len(raw.axis_parts) == len(raw.axis) else [raw.polygon] * len(raw.axis)
    )
    kept = [
        (line, part)
        for line, part in zip(raw.axis, parts, strict=True)
        if len(line) >= MIN_AXIS_POINTS
    ]
    if not kept:
        rect = _rect_piece(raw.polygon)
        return rect.axis, rect.axis_parts
    return [line for line, _ in kept], [part for _, part in kept]


def _measure(raw: RawPiece, p: Params) -> float:
    poly = raw.polygon
    short, _, rect_area = min_rect_sides(poly)
    t_rect = rect_thickness(poly.area, poly.length)
    if rect_area > 0 and poly.area / rect_area >= p.num("rect_fill_ratio"):
        return t_rect
    if raw.widths:
        return float(np.median(raw.widths))
    return t_rect if t_rect > 0 else short


def _monolith_kind(poly: Polygon, t: float, p: Params) -> str:
    """Вид монолита по длине оси: площадь / t² (для прямоугольника — long / short)."""
    aspect = poly.area / t**2 if t > 0 else math.inf
    if aspect <= p.num("column_max_aspect"):
        return "monolith_column"
    if aspect <= p.num("pylon_max_aspect"):
        return "monolith_pylon"
    return "monolith_wall"


def _column_too_large(poly: Polygon, p: Params) -> bool:
    """Монолит больше предела колонны: сторона описанного прямоугольника или площадь."""
    _, long_side, _ = min_rect_sides(poly)
    return long_side > p.num("column_max_side_mm") or poly.area > p.num("column_max_area_mm2")


def _too_large_issue(c: Construction, p: Params) -> Issue:
    _, long_side, _ = min_rect_sides(c.polygon)
    x0, y0, x1, y1 = c.polygon.bounds
    return Issue(
        "column_too_large",
        f"монолит {c.id}: сторона {long_side:.0f} мм, площадь {c.polygon.area / 1e6:.2f} м², "
        f"bbox [{x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}] — больше предела колонны "
        f"({p.num('column_max_side_mm'):.0f} мм, {p.num('column_max_area_mm2') / 1e6:g} м²): "
        "не колонна, вид monolith_wall, толщина не определена — проверить",
    )


def _small_column_side(poly: Polygon, p: Params) -> float | None:
    """Меньшая сторона описанного прямоугольника у малого не-прямоугольного монолита (Т-колонна).

    Площадь меньше `column_small_max_area_mm2`, обе стороны описанного прямоугольника не больше
    `column_small_max_side_mm`, заполнение прямоугольника ниже `rect_fill_ratio`; иначе — None.
    """
    short, long_side, rect_area = min_rect_sides(poly)
    if short <= 0 or rect_area <= 0:
        return None
    if poly.area / rect_area >= p.num("rect_fill_ratio"):
        return None
    if poly.area >= p.num("column_small_max_area_mm2"):
        return None
    if long_side > p.num("column_small_max_side_mm"):
        return None
    return short


def _stable_id(c: Construction) -> str:
    nominal = "check" if c.thickness_nominal is None else f"{c.thickness_nominal:g}"
    cx, cy = c.polygon.centroid.x, c.polygon.centroid.y
    area = round(c.polygon.area / 1000) * 1000
    key = f"{c.kind}|{nominal}|{round(cx / 10) * 10}|{round(cy / 10) * 10}|{area}"
    return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def _layers_of(poly: Polygon, layers: dict[str, BaseGeometry]) -> list[str]:
    return sorted(name for name, geom in layers.items() if geom.intersection(poly).area > 1.0)


def _off_legend_issues(
    cons: list[Construction], legend: tuple[float, ...], p: Params
) -> list[Issue]:
    """Кладка без номинала, чья толщина совпала бы с номиналом общего списка вне легенды листа.

    Предупреждение — на толщину, если таких кусков набралось на `legend_gap_min_area_mm2`:
    обрезки у примыканий остаются только со статусом `check`.
    """
    tol = p.num("tolerance_masonry_mm")
    min_area = p.num("legend_gap_min_area_mm2")
    known = ", ".join(f"{t:g}" for t in legend)
    groups: dict[float, list[Construction]] = {}
    for c in cons:
        if c.family != "masonry" or c.thickness_nominal is not None:
            continue
        other = match_nominal(c.thickness_measured, p.nums("nominals_masonry_mm"), tol)
        if other is not None:
            groups.setdefault(other, []).append(c)
    return [
        Issue(
            "thickness_not_in_legend",
            f"кладка {nominal:g} мм: {len(items)} шт., "
            f"{sum(c.polygon.area for c in items) / 1e6:.2f} м² — толщины нет в легенде листа "
            f"({known} мм), номинал не присвоен — проверить",
        )
        for nominal, items in sorted(groups.items())
        if sum(c.polygon.area for c in items) >= min_area
    ]


def build_constructions(
    fill: Fill,
    layers: dict[str, dict[str, BaseGeometry]],
    p: Params,
    issues: list[Issue] | None = None,
    legend_masonry: tuple[float, ...] = (),
) -> list[Construction]:
    """Конструкции по обоим видам; `layers[family]` — геометрия слоёв для source_layers.

    Кусок, который не триангулируется (`MeshError`), пропускается с предупреждением в `issues`:
    лист не падает целиком из-за одной заливки.

    `legend_masonry` — толщины кладки из легенды листа: номинал кладки подбирается только из них;
    пусто (легенды нет или толщин в ней нет) — из общего списка `nominals_masonry_mm`.
    Монолит больше предела колонны остаётся `monolith_wall` без номинала (`column_too_large`).
    """
    out: list[Construction] = []
    too_large: list[Construction] = []
    min_area = p.num("min_construction_area_mm2")
    for family in ("masonry", "monolith"):
        nominals = p.nums(f"nominals_{family}_mm")
        if family == "masonry" and legend_masonry:
            nominals = tuple(sorted(legend_masonry))
        tol = p.num(f"tolerance_{family}_mm")
        for comp in fill.polygons[family]:
            _, _, rect_area = min_rect_sides(comp)
            if (
                not comp.interiors
                and rect_area > 0
                and comp.area / rect_area >= p.num("rect_fill_ratio")
            ):
                pieces = [_rect_piece(comp)]
            else:
                try:
                    pieces = decompose(comp, nominals, tol, p)
                except MeshError as exc:
                    if issues is not None:
                        c = comp.representative_point()
                        issues.append(
                            Issue(
                                "fill_not_triangulated",
                                f"кусок заливки ({family}, {comp.area / 1e6:.2f} м², точка "
                                f"{c.x:.0f}; {c.y:.0f}) не разбит на конструкции: {exc}",
                            )
                        )
                    continue
            for raw in pieces:
                t = _measure(raw, p)
                if t <= 0 or raw.polygon.area < min_area:
                    continue  # обрывок штриховки: конструкцией не считается
                kind = family if family == "masonry" else _monolith_kind(raw.polygon, t, p)
                if family == "monolith":
                    side = _small_column_side(raw.polygon, p)
                    if side is not None:
                        # Т-образная колонна: толщина — меньшая сторона описанного прямоугольника
                        kind, t = "monolith_column", side
                oversize = kind == "monolith_column" and _column_too_large(raw.polygon, p)
                axis, axis_parts = _axis(raw)
                con = Construction(
                    id="",
                    # блок больше предела колонны: вид — общий монолит, толщина на проверку
                    kind="monolith_wall" if oversize else kind,
                    family=family,
                    polygon=raw.polygon,
                    axis=axis,
                    thickness_measured=t,
                    thickness_nominal=None if oversize else match_nominal(t, nominals, tol),
                    length_axis=raw.polygon.area / t,
                    source_layers=_layers_of(raw.polygon, layers[family]),
                    axis_parts=axis_parts,
                )
                out.append(con)
                if oversize:
                    too_large.append(con)
    order = {"masonry": 0, "monolith_wall": 1, "monolith_pylon": 2, "monolith_column": 3}
    out.sort(
        key=lambda c: (
            order[c.kind],
            round(c.polygon.centroid.y, 1),
            round(c.polygon.centroid.x, 1),
            round(c.polygon.area, 1),
        )
    )
    used: dict[str, int] = {}
    for c in out:
        base = _stable_id(c)
        n = used.get(base, 0)
        used[base] = n + 1
        c.id = base if n == 0 else f"{base}-{n + 1}"
    if issues is not None:
        issues.extend(_too_large_issue(c, p) for c in too_large)
        if legend_masonry:
            issues.extend(_off_legend_issues(out, tuple(sorted(legend_masonry)), p))
    return out
