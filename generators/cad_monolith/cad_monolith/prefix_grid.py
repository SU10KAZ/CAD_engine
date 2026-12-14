"""Независимая диагностика сетки «корпус/ось» для планов без готовых ROI."""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import pairwise

import pymupdf

from cad_monolith.axes import Axes, Window, Word
from cad_monolith.axis_markers import Bubble, Marks, recover, region_marks
from cad_monolith.params import Params

type Point = tuple[float, float]


def closed_ring(center: Bubble, segments: Iterable[tuple[Point, Point]]) -> bool:
    """Проверить все рёбра одного замкнутого вписанного многоугольника."""
    r = center.radius
    adj: dict[Point, set[Point]] = defaultdict(set)
    if not math.isfinite(r) or r <= 0:
        return False
    for a, b in segments:
        if .04*r < math.dist(a, b) < .55*r and all(
            abs(math.hypot(x-center.x, y-center.y)-r) < .03*r for x, y in (a, b)
        ):
            adj[a].add(b)
            adj[b].add(a)
    if len(adj) < 12 or any(len(v) != 2 for v in adj.values()):
        return False
    pts = sorted(adj, key=lambda a: math.atan2(a[1]-center.y, a[0]-center.x))
    return all(b in adj[a] for a, b in pairwise(pts + pts[:1]))


def polygon_marks(drawings: Iterable[Mapping[str, object]], ws: list[Word], clip: Window) -> Marks:
    """Фон подписи задаёт окно поиска, но сам по себе не подтверждает марку."""
    boxes: list[Bubble] = []
    cells: dict[tuple[int, int], list[tuple[Point, Point]]] = defaultdict(list)
    for path in drawings:
        items, rect = path.get("items"), path.get("rect")
        if not isinstance(items, list) or not isinstance(rect, pymupdf.Rect):
            continue
        if (path.get("type") == "f" and len(items) == 1 and items[0][0] == "re"
                and abs(rect.height-rect.width) < .02*rect.width):
            boxes.append(Bubble((rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2, rect.width/2))
        if path.get("type") in ("s", "fs"):
            for item in items:
                if item[0] == "l":
                    a, b = item[1:]
                    cells[math.floor(a.x/32), math.floor(a.y/32)].append(((a.x, a.y), (b.x, b.y)))
    result: Marks = {}
    for label, rings in region_marks(ws, boxes, clip).items():
        for ring in rings:
            d = ring.radius*1.04
            segments = (s for i in range(math.floor((ring.x-d)/32), math.floor((ring.x+d)/32)+1)
                        for j in range(math.floor((ring.y-d)/32), math.floor((ring.y+d)/32)+1)
                        for s in cells.get((i, j), []))
            if closed_ring(ring, segments):
                result.setdefault(label, []).append(ring)
    return result


def _trial(marks: Marks, p: Params) -> Axes | None:
    reversed_marks = {f"{axis}/{building}": rings for label, rings in marks.items()
                      for building, _, axis in [label.partition("/")]
                      if building.isascii() and building.isdigit() and axis and "/" not in axis}
    return recover(reversed_marks, p)


def prefix_grid(marks: Marks, p: Params) -> Axes | None:
    """Сохранить исходные марки; не объединять разные корпуса/виды."""
    grid = _trial(marks, p)
    if not grid:
        return None
    prefix = grid.building_suffix
    xs = {n: f"{prefix}/{n}" for n in grid.x_by_num}
    ys = {ch: f"{prefix}/{ch}" for ch in grid.y_by_let}
    if any(len(marks[label]) != 1 for label in (*xs.values(), *ys.values())):
        return None
    return replace(grid, x_labels=xs, y_labels=ys)


def isolate_prefix(marks: Marks, p: Params) -> tuple[Axes, Marks, Window] | None:
    """Выделить одну полную сетку; вторые марки допустимы только вне её окна."""
    trial = _trial(marks, p)
    if not trial:
        return None
    along = [*trial.x_by_num.values(), *trial.col_xs]
    across = [*trial.y_by_let.values(), *trial.row_ys]
    xs, ys = (across, along) if trial.rotation_deg == 90 else (along, across)
    margin = 2*max(b.radius for rings in marks.values() for b in rings)
    left, top = min(xs)-margin, min(ys)-margin
    right, bottom = max(xs)+margin, max(ys)+margin
    local: Marks = {}
    for label, rings in marks.items():
        for b in rings:
            if (left-b.radius <= b.x <= right+b.radius
                    and top-b.radius <= b.y <= bottom+b.radius):
                local.setdefault(label, []).append(b)
    grid = prefix_grid(local, p)
    if (not grid or grid.rotation_deg != trial.rotation_deg
            or grid.building_suffix != trial.building_suffix
            or grid.x_by_num != trial.x_by_num or grid.y_by_let != trial.y_by_let
            or set(local) != set(grid.x_labels.values()) | set(grid.y_labels.values())):
        return None
    return grid, local, (left, top, right, bottom)
