"""Типы routes3d.v2: полилиния трассы и элемент (фасонина, арматура, гильза)."""

from __future__ import annotations

from dataclasses import dataclass

IPt3 = tuple[int, int, int]


@dataclass(frozen=True)
class RoutePolyline:
    """Полилиния v2: целые мм вида DXF, Z — от отметки этажа (чистый пол)."""

    layer: str
    pts: list[IPt3]
    kind: str | None  # route | jumper | riser | leadin
    shape: str  # round | rect
    dn_mm: int | None  # наружный Ø (round)
    w_mm: int | None  # ширина сечения (rect)
    h_mm: int | None  # высота сечения (rect)
    insulation_mm: int
    slope: float | None
    apt: str | None
    dn_source: str | None = None  # line | registry | rule: откуда Ø или сечение
    mark: str | None = None  # марка стояка из реестра (kind = riser)


@dataclass(frozen=True)
class Element:
    """Элемент v2: type = fitting | valve | sleeve | terminal, subtype — по контракту."""

    type: str
    subtype: str
    layer: str
    pos: IPt3
    axis: IPt3  # единичный вектор оси ×1000, целые
    dn_mm: int | None = None
    w_mm: int | None = None
    h_mm: int | None = None
    length_mm: int | None = None
    outer_d_mm: int | None = None
    apt: str | None = None
    mark: str | None = None  # марка прибора или ПК, если известна
