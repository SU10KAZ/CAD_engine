"""Засечки размеров среди штрихов листа: такие штрихи не выбирают стиль штриховки бетона."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import shapely
from shapely.strtree import STRtree

Seg = tuple[float, float, float, float, float, tuple[float, ...]]
PointXY = tuple[float, float]

# Отход стыка от середины засечки: на 194 листах до 0,2 pt (шаг координат PDF 0,12).
_JOINT_OFFSET_PT = 0.3


def _key(x: float, y: float) -> PointXY:
    return round(x, 1), round(y, 1)


def tick_halves(
    segs: Sequence[Seg], outlines: Sequence[Seg], *, max_len: float, max_pen: float, snap: float
) -> set[int]:
    """Номера штрихов — половин засечек: пара равных отрезков встык на одной прямой.

    Штрих бетона, разрезанный гранью соседнего куска, тоже даёт пару, но оба внешних конца
    у неё стоят на контуре. У засечки они свободны.
    """
    # Один и тот же штрих бывает прочерчен дважды, туда и обратно: повтор — не стык.
    strokes: dict[tuple[float, tuple[float, ...]], dict[frozenset[PointXY], list[int]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for i, (x0, y0, x1, y1, pen, color) in enumerate(segs):
        ends = frozenset((_key(x0, y0), _key(x1, y1)))
        if len(ends) == 2 and pen < max_pen and math.hypot(x1 - x0, y1 - y0) < max_len:
            strokes[pen, color][ends].append(i)
    pairs: list[tuple[PointXY, PointXY, list[int]]] = []
    for group in strokes.values():
        joints: dict[PointXY, list[tuple[PointXY, PointXY, list[int]]]] = defaultdict(list)
        for same in group.values():
            x0, y0, x1, y1 = segs[same[0]][:4]
            joints[_key(x0, y0)].append(((x0, y0), (x1, y1), same))
            joints[_key(x1, y1)].append(((x1, y1), (x0, y0), same))
        for met in joints.values():
            if len(met) != 2:
                continue
            (joint, a, first), (_, b, second) = met
            # Дуга и цепочка из многих отрезков — не засечка.
            if len(joints[_key(*a)]) > 1 or len(joints[_key(*b)]) > 1:
                continue
            middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if math.dist(middle, joint) <= min(_JOINT_OFFSET_PT, math.dist(a, b) / 4):
                pairs.append((a, b, first + second))
    if not pairs:
        return set()
    paired = {i for *_, same in pairs for i in same}
    lines = [s[:4] for i, s in enumerate(segs) if i not in paired] + [s[:4] for s in outlines]
    held = np.zeros((len(pairs), 2), dtype=bool)
    if lines:
        tree = STRtree(shapely.linestrings(np.array(lines).reshape(-1, 2, 2)))
        tips = shapely.points(np.array([(a, b) for a, b, _ in pairs]).reshape(-1, 2))
        held.reshape(-1)[tree.query(tips, predicate="dwithin", distance=snap)[0]] = True
    return {i for (*_, same), on in zip(pairs, held, strict=True) if not on.all() for i in same}
