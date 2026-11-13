"""Зоны помещений листа (необязательный вход): контуры квартир и МОП в мм DXF для контура плиты.

Файл — список `[{"kind": "...", "shell": [[x, y], ...]}]`. Берутся только `room_apartment` и
`room_mop`; зоны дверей и прочее пропускаются. Повреждённый контур — ошибка входа, а не молчаливый
пропуск: плита от него зависит.

Необязательное поле `name` (или `type`): зона с «лестн» в названии (любого вида) — лестничная
клетка; она не даёт отверстия плиты по кольцу стен и перемычек (cad_walls v1.14).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from shapely.geometry import Polygon

from cad_walls.errors import WallsError

ZONE_KINDS = ("room_apartment", "room_mop")
MIN_ZONE_POINTS = 3
STAIR_MARK = "лестн"


@dataclass(frozen=True)
class ZoneSet:
    """Зоны помещений и отдельно зоны лестничных клеток."""

    rooms: list[Polygon] = field(default_factory=list)
    stairs: list[Polygon] = field(default_factory=list)


def _bad(message: str) -> WallsError:
    return WallsError("zones_invalid", message)


def _ring(raw: object, index: int) -> list[tuple[float, float]]:
    if not isinstance(raw, list) or len(raw) < MIN_ZONE_POINTS:
        raise _bad(f"зона {index}: контур короче трёх точек")
    ring: list[tuple[float, float]] = []
    for point in raw:
        if (
            not isinstance(point, list | tuple)
            or len(point) != 2
            or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in point)
        ):
            raise _bad(f"зона {index}: точка контура не пара чисел")
        ring.append((float(point[0]), float(point[1])))
    return ring


def _polygon(raw: object, index: int) -> Polygon | None:
    poly = Polygon(_ring(raw, index))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly if isinstance(poly, Polygon) and not poly.is_empty else None


def _is_stair(item: dict[str, object]) -> bool:
    return any(
        isinstance(item.get(key), str) and STAIR_MARK in str(item[key]).lower()
        for key in ("name", "type")
    )


def read_zone_set(path: Path) -> ZoneSet:
    """Зоны помещений и лестниц; пустой результат допустим."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _bad(f"не читается файл зон: {exc}") from exc
    if not isinstance(raw, list):
        raise _bad("файл зон: ожидался список")
    rooms: list[Polygon] = []
    stairs: list[Polygon] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise _bad(f"зона {index}: ожидался объект")
        is_room = item.get("kind") in ZONE_KINDS
        is_stair = _is_stair(item)
        if not (is_room or is_stair):
            continue
        poly = _polygon(item.get("shell"), index)
        if poly is None:
            continue
        if is_room:
            rooms.append(poly)
        if is_stair:
            stairs.append(poly)
    return ZoneSet(rooms, stairs)


def read_zones(path: Path) -> list[Polygon]:
    """Полигоны зон помещений; пустой результат допустим."""
    return read_zone_set(path).rooms
