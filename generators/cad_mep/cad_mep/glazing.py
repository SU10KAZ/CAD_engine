"""Дуги остекления фасада по векторам PDF (v16): радиусный прибор отопления концентричен окну.

Скругление витража на листе АР нарисовано кривыми Безье или ломаной из коротких отрезков. Каждый
штриховой путь страницы в рамке плана приближается окружностью (метод Каса): путь поворачивает
суммарно не меньше glass_arc_min_turn_deg, радиус в пределах glass_arc_r_min_mm…glass_arc_r_max_mm,
среднеквадратичное отклонение точек от окружности не больше glass_arc_fit_mm. Дуги дверей
(радиус до 1,2 м) отсекаются пределом радиуса, прочие — при сопоставлении с прибором (facade):
окружность окна должна быть снаружи линии приборов на небольшом расстоянии и перекрывать прибор
по углу.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from numpy.typing import NDArray

from cad_mep.errors import MepError
from cad_mep.frame import Frame
from cad_mep.params import Params
from cad_mep.pdfsrc import _pt, display_matrix

BEZIER_SAMPLES = 8


@dataclass(frozen=True)
class GlassArc:
    """Окружность дуги остекления в локальных мм и её угловой охват (рад, от t0 на sweep)."""

    cx: float
    cy: float
    r: float
    t0: float
    sweep: float

    def covers(self, t: float, tol: float) -> bool:
        """Угол t в охвате дуги с допуском tol (рад)."""
        rel = (t - self.t0) % (2 * math.pi)
        if self.sweep >= 0:
            return rel <= self.sweep + tol or rel >= 2 * math.pi - tol
        rel = (self.t0 - t) % (2 * math.pi)
        return rel <= -self.sweep + tol or rel >= 2 * math.pi - tol


def fit_circle(pts: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """Окружность по точкам (метод Каса): центр, радиус, СКО отклонения точек от окружности."""
    x, y = pts[:, 0], pts[:, 1]
    a = np.c_[2 * x, 2 * y, np.ones(len(x))]
    sol, *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 0.0))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return cx, cy, r, rms


def turn_deg(pts: NDArray[np.float64]) -> float:
    """Суммарный поворот ломаной, градусы (по модулю)."""
    d = np.diff(pts, axis=0)
    d = d[np.hypot(d[:, 0], d[:, 1]) > 1e-6]
    if len(d) < 2:
        return 0.0
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    return float(abs(np.degrees(turn.sum())))


def _bezier(
    p0: tuple[float, float],
    c1: tuple[float, float],
    c2: tuple[float, float],
    p1: tuple[float, float],
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(1, BEZIER_SAMPLES + 1):
        t = i / BEZIER_SAMPLES
        u = 1 - t
        out.append(
            (
                u**3 * p0[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t**3 * p1[0],
                u**3 * p0[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t**3 * p1[1],
            )
        )
    return out


def arc_of(pts: NDArray[np.float64], params: Params) -> GlassArc | None:
    """Дуга остекления по точкам пути (локальные мм) или None, если путь не дуга фасада."""
    if len(pts) < 4 or turn_deg(pts) < params.num("glass_arc_min_turn_deg"):
        return None
    cx, cy, r, rms = fit_circle(pts)
    if not params.num("glass_arc_r_min_mm") <= r <= params.num("glass_arc_r_max_mm"):
        return None
    if rms > params.num("glass_arc_fit_mm"):
        return None
    t = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    steps = (np.diff(t) + np.pi) % (2 * np.pi) - np.pi
    return GlassArc(cx, cy, r, float(t[0]), float(steps.sum()))


def read_arcs(
    pdf: Path,
    page_index: int,
    zone: tuple[float, float, float, float],
    frame: Frame,
    params: Params,
) -> tuple[GlassArc, ...]:
    """Дуги остекления страницы в рамке плана: по одной окружности на подходящий штриховой путь."""
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MepError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    out: list[GlassArc] = []
    try:
        page = doc[page_index]
        m = display_matrix(page)
        zx0, zy0, zx1, zy1 = zone
        for dr in page.get_drawings():
            if dr["type"] not in ("s", "fs"):
                continue
            pts: list[tuple[float, float]] = []
            for item in dr["items"]:
                kind = item[0]
                if kind == "l":
                    a, b = _pt(m, item[1].x, item[1].y), _pt(m, item[2].x, item[2].y)
                    if not pts or math.dist(pts[-1], a) > 1e-3:
                        pts.append(a)
                    pts.append(b)
                elif kind == "c":
                    a = _pt(m, item[1].x, item[1].y)
                    if not pts or math.dist(pts[-1], a) > 1e-3:
                        pts.append(a)
                    pts += _bezier(
                        a,
                        _pt(m, item[2].x, item[2].y),
                        _pt(m, item[3].x, item[3].y),
                        _pt(m, item[4].x, item[4].y),
                    )
            if len(pts) < 4:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            if max(xs) < zx0 or min(xs) > zx1 or max(ys) < zy0 or min(ys) > zy1:
                continue
            local = np.array([frame.pt_to_local(x, y) for x, y in pts], dtype=np.float64)
            arc = arc_of(local, params)
            if arc is not None:
                out.append(arc)
    finally:
        doc.close()
    return tuple(out)
