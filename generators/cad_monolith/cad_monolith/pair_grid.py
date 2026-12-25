"""Сетка автостоянки: оси «П.31», «П.Ф», кружки которых стоят с двух сторон плана.

Ряды такого плана неполны: часть номеров принадлежит второй сетке под углом. Непрерывность ряда
здесь ничего не доказывает, поэтому ось берётся, только если две одинаковые марки лежат на одной
прямой у противоположных краёв. Линию каждой взятой оси дальше проверяет привязка сетки.
"""

import re
from itertools import pairwise
from typing import Final

from cad_monolith.axes import Axes, Window, Word
from cad_monolith.axis_markers import Marks

PREFIX: Final = "П"
_LABEL: Final = re.compile(rf"{PREFIX}\.([А-Я]|[1-9][0-9]?)")
_ALPHABET: Final = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
# Две марки одной оси: расхождение поперёк и наименьшее расстояние вдоль, в радиусах.
_SAME: Final = 0.1
_APART: Final = 20.0
# Кружки одного ряда бывают смещены друг от друга, в радиусах.
_ROW: Final = 4.0
_MIN_AXES: Final = 4


def parking_words(ws: list[Word]) -> list[Word]:
    """Марки автостоянки в записи «П/31»; пусто, если повторённых осей мало."""
    result = [(*w[:4], f"{PREFIX}/{m[1]}") for w in ws if (m := _LABEL.fullmatch(w[4]))]
    names = [w[4].partition("/")[2] for w in result]
    twice = {n for n in names if names.count(n) >= 2}
    digits = sum(n.isdigit() for n in twice)
    return result if digits >= _MIN_AXES and len(twice) - digits >= _MIN_AXES else []


def _places(marks: Marks, *, digits: bool) -> dict[str, tuple[float, float, float]]:
    """Ось -> место поперёк и концы вдоль: только пары самого широкого плана листа.

    У врезок того же листа свои пары тех же осей. Две пары в одном плане — ось не берётся.
    """
    found: dict[str, list[tuple[float, float, float]]] = {}
    radius = max((b.radius for rings in marks.values() for b in rings), default=0.0)
    for label, rings in marks.items():
        name = label.partition("/")[2]
        if name.isdigit() != digits:
            continue
        pairs: list[tuple[float, float, float]] = []
        for i, a in enumerate(rings):
            for b in rings[i + 1:]:
                (pa, qa), (pb, qb) = (
                    ((a.x, a.y), (b.x, b.y)) if digits else ((a.y, a.x), (b.y, b.x))
                )
                if abs(pa - pb) <= _SAME * a.radius and abs(qa - qb) >= _APART * a.radius:
                    pairs.append(((pa + pb) / 2, min(qa, qb), max(qa, qb)))
        found[name] = pairs
    _, low, high = max((q for pairs in found.values() for q in pairs),
                       key=lambda q: q[2] - q[1], default=(0.0, 0.0, 0.0))
    result: dict[str, tuple[float, float, float]] = {}
    for name, pairs in found.items():
        main = [q for q in pairs if max(abs(q[1] - low), abs(q[2] - high)) <= _ROW * radius]
        if len(main) == 1:
            result[name] = main[0]
    return result


def pair_grid(marks: Marks) -> tuple[Axes, Marks, Window] | None:
    """Единственная прямая сетка из парных марок; нарушенный порядок осей — отказ."""
    xs, ys = _places(marks, digits=True), _places(marks, digits=False)
    if len(xs) < _MIN_AXES or len(ys) < _MIN_AXES:
        return None
    across = [xs[n][0] for n in sorted(xs, key=int)]
    along = [ys[ch][0] for ch in sorted(ys, key=_ALPHABET.index)]
    for values in (across, along):
        if not (all(a < b for a, b in pairwise(values)) or all(a > b for a, b in pairwise(values))):
            return None
    local = {
        f"{PREFIX}/{n}": rings[:1]
        for n in (*xs, *ys)
        for rings in [[b for b in marks[f"{PREFIX}/{n}"]
                       if abs((b.x - xs[n][0]) if n in xs else (b.y - ys[n][0])) <= b.radius]]
    }
    rows = sorted({v for _, lo, hi in xs.values() for v in (lo, hi)})
    cols = sorted({v for _, lo, hi in ys.values() for v in (lo, hi)})
    grid = Axes(
        {int(n): v[0] for n, v in xs.items()},
        {ch: v[0] for ch, v in ys.items()},
        [rows[-1]],
        [cols[0]],
        adaptive_fallback=True,
        building_suffix=PREFIX,
        x_labels={int(n): f"{PREFIX}/{n}" for n in xs},
        y_labels={ch: f"{PREFIX}/{ch}" for ch in ys},
    )
    return grid, local, (cols[0], rows[0], cols[-1], rows[-1])
