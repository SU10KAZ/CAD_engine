"""Контекст разбора страницы: страница, векторы, окно плана, масштаб, журнал диагностики."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pymupdf
from shapely.geometry import Polygon

from cad_monolith.axes import Frame, Window
from cad_monolith.params import Params


@dataclass
class Ctx:
    page: pymupdf.Page
    p: Params
    drawings: list[dict[str, Any]]
    win: Window
    k: float | None
    frame: Frame | None
    log: dict[str, Any] = field(default_factory=dict)
    title: str | None = None
    # Грани, которые похожи на стену, но приняты быть не могут: (причина, контур) — в спорные.
    doubtful: list[tuple[str, Polygon]] = field(default_factory=list)
