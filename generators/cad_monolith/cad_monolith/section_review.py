"""Локальная сверка текстовых цепочек разреза с реестром уровней."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from cad_monolith.plan_evidence import Line, Rect


@dataclass(frozen=True)
class Registration:
    dx: float
    dy: float
    max_error: float


def register_detail(
    reference: Mapping[str, float], detail: Mapping[str, float],
    vertical: set[str], tolerance_pt: float,
) -> Registration:
    """Только перенос по одинаковым сеткам. Не восстанавливает недостающие оси."""
    if (reference.keys() != detail.keys() or not vertical <= reference.keys()
            or min(len(vertical), len(reference)-len(vertical)) < 3
            or not math.isfinite(tolerance_pt) or tolerance_pt <= 0):
        raise ValueError("incomplete_grid")
    offsets = {key: detail[key]-v for key, v in reference.items()}
    if not all(math.isfinite(v) for v in offsets.values()):
        raise ValueError("invalid_coordinate")
    for group in (vertical, reference.keys()-vertical):
        if len({reference[key] for key in group}) != len(group):
            raise ValueError("duplicate_position")
    dx = median(v for key, v in offsets.items() if key in vertical)
    dy = median(v for key, v in offsets.items() if key not in vertical)
    error = max(abs(v-(dx if key in vertical else dy)) for key, v in offsets.items())
    if error > tolerance_pt:
        raise ValueError("grid_mismatch")
    return Registration(dx, dy, error)


@dataclass(frozen=True)
class DropDepth:
    top: int
    base: int
    total: int
    extra: int


def drop_depth(lines: Sequence[Line], bounds: Rect, top: int, base: int) -> DropDepth | None:
    """В одном сечении нужны три отметки и размеры основной, полной и добавочной толщин."""
    if base <= 0:
        raise ValueError("invalid_depth")
    local = [s for s in lines if s.inside(bounds)]
    levels = {z for s in local if (z := s.z_mm) is not None}
    sizes = {int(s.text) for s in local if re.fullmatch(r"[1-9]\d{1,4}", s.text)}
    if not {top, top-base} <= levels or base not in sizes:
        return None
    candidates = [top-z for z in levels if z < top-base and {top-z, top-z-base} <= sizes]
    if len(candidates) != 1:
        return None
    return DropDepth(top, base, candidates[0], candidates[0]-base)


@dataclass(frozen=True)
class SectionBand:
    levels: Rect
    step: Rect
    clear: Rect


@dataclass(frozen=True)
class SectionCheck:
    status: str
    lower: Line | None
    upper: Line | None
    step: Line | None = None
    clear: Line | None = None
    thickness: Line | None = None


def _y(line: Line) -> float:
    return (line.bounds[1] + line.bounds[3]) / 2


def _unique(items: list[Line]) -> Line | None:
    return items[0] if len(items) == 1 else None


def check_interval(
    lines: Sequence[Line], band: SectionBand, lower: int, upper: int, thickness: int,
) -> SectionCheck:
    """Проверить отдельные дорожки шага и просвета, не выбирая по ожидаемому числу."""
    if not 0 < thickness < upper - lower:
        raise ValueError("invalid_interval")
    marks = [line for line in lines if line.inside(band.levels)]
    bottom = _unique([line for line in marks if line.z_mm == lower])
    top = _unique([line for line in marks if line.z_mm == upper])
    if bottom is None or top is None or _y(bottom) <= _y(top):
        return SectionCheck("missing_levels", bottom, top)
    span = _y(bottom) - _y(top)

    def number(window: Rect, start: float, end: float) -> Line | None:
        return _unique([
            line for line in lines
            if line.inside(window) and re.fullmatch(r"[1-9]\d{1,4}", line.text)
            and start <= (_y(line) - _y(top)) / span < end
        ])

    step = number(band.step, .50, .99)
    clear = number(band.clear, .50, .99)
    depth = number(band.clear, .0, .50)
    expected = (upper - lower, upper - lower - thickness, thickness)
    values = (step, clear, depth)
    if any(v and int(v.text) != n for v, n in zip(values, expected, strict=True)):
        status = "conflict"
    elif None in values:
        status = "incomplete"
    else:
        status = "consistent"
    return SectionCheck(status, bottom, top, step, clear, depth)


def hollow_profile(
    width: float, height: float, profile: tuple[int, int, int], tolerance: float,
) -> bool:
    """Совместимость габарита вставки с просветом профиля, без назначения материала."""
    a, b, wall = profile
    if not 0 < 2 * wall < min(a, b) or not 0 < tolerance < wall:
        raise ValueError("invalid_profile")
    return all(
        math.isfinite(actual) and actual > 0 and abs(actual - (outer - 2*wall)) <= tolerance
        for actual, outer in zip(sorted((width, height)), sorted((a, b)), strict=True)
    )
