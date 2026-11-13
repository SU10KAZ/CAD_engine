"""Значки приборов санузлов и кухонь в плане: слой по классу, замкнутый контур условного размера."""

from __future__ import annotations

import math
from dataclasses import dataclass

from cad_mep.layers import SAN_LAYERS
from cad_mep.result import Pt, Result

# условный габарит значка, мм: (длина вдоль X кадра, ширина вдоль Y); остальное — круг
ICON_SIZE_MM: dict[str, tuple[float, float]] = {
    "bath": (1700.0, 700.0),
    "shower_tray": (900.0, 900.0),
    "wc": (400.0, 650.0),
    "basin": (500.0, 400.0),
    "kitchen_sink": (600.0, 500.0),
    "washer": (600.0, 600.0),
}
CIRCLE_R_MM = 150.0  # прочее (например, трап/поломойная раковина)
CIRCLE_SEGMENTS = 24  # аппроксимация круга в превью; в DXF круг — сущность CIRCLE


@dataclass(frozen=True)
class FixtureIcon:
    apt: int  # idx квартиры
    room: str
    cls: str
    source: str
    xy: Pt  # локальные мм
    layer: str

    @property
    def size(self) -> tuple[float, float] | None:
        """(по X, по Y) для прямоугольника; None — круг радиуса CIRCLE_R_MM."""
        return ICON_SIZE_MM.get(self.cls)

    def ring(self, dx: float = 0.0, dy: float = 0.0) -> list[Pt]:
        """Контур значка с замыканием (первая точка повторена), со сдвигом (dx, dy)."""
        x, y = self.xy[0] + dx, self.xy[1] + dy
        size = self.size
        if size is None:
            pts = [
                (
                    x + CIRCLE_R_MM * math.cos(2 * math.pi * k / CIRCLE_SEGMENTS),
                    y + CIRCLE_R_MM * math.sin(2 * math.pi * k / CIRCLE_SEGMENTS),
                )
                for k in range(CIRCLE_SEGMENTS)
            ]
        else:
            hx, hy = size[0] / 2, size[1] / 2
            pts = [(x - hx, y - hy), (x + hx, y - hy), (x + hx, y + hy), (x - hx, y + hy)]
        return [*pts, pts[0]]


def icons(res: Result) -> list[FixtureIcon]:
    """Значки всех приборов по квартирам (порядок — по idx квартиры и порядку расстановки)."""
    out: list[FixtureIcon] = []
    for apt in sorted(res.per_apt):
        rows = res.per_apt[apt].get("fixtures")
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict):
                continue
            cls, xy = str(r["cls"]), r.get("xy")
            layer = SAN_LAYERS.get(cls)
            if layer is None or not isinstance(xy, list):
                continue
            out.append(
                FixtureIcon(
                    apt,
                    str(r["room"]),
                    cls,
                    str(r["source"]),
                    (float(xy[0]), float(xy[1])),
                    layer,
                )
            )
    return out
