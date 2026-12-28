"""Марка линии -> кабели с наружным диаметром и массой (params/cables.v1.json).

Запись «10х1х240» - десять одножильных кабелей, «5х35» - один пятижильный, «3х4/3х1,5» - один:
первое сечение - магистраль линии, второе - отводы на этажах.
"""

from __future__ import annotations

import functools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from cad_mep.errors import MepError

PATH = Path(__file__).resolve().parents[2] / "params" / "cables.v1.json"

_POWER = re.compile(
    r"(?P<brand>П[пП]Г(?P<kind>\S*?)нг\(А\)-(?P<fire>FR)?HF)\s+"
    r"(?:(?P<n>\d+)[хx×]1[хx×](?P<s1>\d+(?:[.,]\d+)?)|(?P<cores>\d)[хx×](?P<s>\d+(?:[.,]\d+)?))"
)
_WIRE = re.compile(r"(?P<brand>ПуГП?П?нг\(А\)-HF)\s+1[хx×](?P<s>\d+(?:[.,]\d+)?)")


@dataclass(frozen=True)
class Cable:
    """Один вид кабеля в линии: `count` одинаковых ниток."""

    brand: str
    size: str
    od: float
    kg_m: float
    count: int = 1
    assumed: bool = False

    @property
    def title(self) -> str:
        return f"{self.brand} {self.size}".strip()

    @property
    def single(self) -> bool:
        """Одножильный силовой: «1×240». Слаботочная пара «1×2×0,5» сюда не входит."""
        return re.fullmatch(r"1×\d+(?:[.,]\d+)?", self.size) is not None

    @property
    def area(self) -> float:
        """Сумма площадей сечений вместе с оболочкой, мм²."""
        return self.count * math.pi * self.od**2 / 4


@functools.lru_cache(None)
def _table() -> dict[str, dict[str, tuple[float, float]]]:
    raw = json.loads(PATH.read_text(encoding="utf-8"))
    groups = {**raw["power"], "wire": raw["wire"], "signal": raw["signal"]}
    return {
        g: {k: (float(v[0]), float(v[1]) / 1000) for k, v in rows.items() if k != "note"}
        for g, rows in groups.items()
    }


def _num(text: str) -> str:
    return f"{float(text.replace(',', '.')):g}"


def lookup(group: str, size: str) -> tuple[float, float]:
    """Диаметр (мм) и масса (кг/м); сечения нет в таблице - ошибка, а не число на глаз."""
    try:
        return _table()[group][size]
    except KeyError as exc:
        raise MepError("cable_unknown", f"кабеля {group} {size} нет в таблице диаметров") from exc


# силовая марка или сечение, которые должны быть разобраны целиком
_BRAND = re.compile(r"(?:П[пП]Г|ВВГ|ПвВГ|NYM|ПуГ)\S*", re.IGNORECASE)
_SECTION = re.compile(r"\d+\s*[хx×]\s*(?:\(|\d)")


def power(mark: str) -> Cable | None:
    """Силовой кабель или провод из марки линии; `None` - силовой марки в строке нет.

    Марка есть, но понята не целиком (другой тип, второе сечение, группа в скобках) - ошибка: часть
    кабелей иначе потерялась бы молча. Допустим только хвост «/3х1,5» - отводы магистрали.
    """
    m = _POWER.search(mark)
    if m is not None:
        _whole(mark, m)
        if m["kind"]:
            raise MepError("cable_mark_unknown", f"исполнения «{m['brand']}» нет в таблице")
        group = "FRHF" if m["fire"] else "HF"
        brand = f"ППГнг(А)-{group}"
        if m["n"] is not None:
            s = _num(m["s1"])
            # в каталоге нет огнестойкого одножильного этого сечения: диаметр взят у обычного
            own = f"1x{s}" in _table()[group]
            od, kg = lookup(group if own else "HF", f"1x{s}")
            return Cable(brand, f"1×{s}", od, kg, int(m["n"]), assumed=not own)
        s = _num(m["s"])
        od, kg = lookup(group, f"{m['cores']}x{s}")
        return Cable(brand, f"{m['cores']}×{s}", od, kg)
    w = _WIRE.search(mark)
    if w is not None:
        _whole(mark, w)
        s = _num(w["s"])
        od, kg = lookup("wire", f"1x{s}")
        return Cable("ПуГПнг(А)-HF", f"1×{s}", od, kg, assumed=True)
    if _BRAND.search(mark) and _SECTION.search(mark):
        raise MepError("cable_mark_unknown", f"марка кабеля не разобрана: «{mark}»")
    return None


def _whole(mark: str, hit: re.Match[str]) -> None:
    """В строке не осталось второго сечения или группы в скобках."""
    tail = re.sub(r"^/\d+[хx×]\d+(?:[.,]\d+)?", "", mark[hit.end() :])
    if _SECTION.search(mark[: hit.start()]) or _SECTION.search(tail):
        raise MepError("cable_mark_partial", f"марка кабеля разобрана не целиком: «{mark}»")


def signal(brand: str, size: str, key: str, count: int = 1) -> Cable:
    """Слаботочный кабель: марка стадией П не выбрана, диаметр - по таблице однотипных."""
    od, kg = lookup("signal", key)
    return Cable(brand, size, od, kg, count, assumed=True)
