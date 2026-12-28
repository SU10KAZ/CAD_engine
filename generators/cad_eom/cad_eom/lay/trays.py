"""Выбор лотка: место прокладки -> форма, покрытие, крышка, предел заполнения; ширина - по кабелям.

Правила и типоразмеры - params/trays.v1.json. Порядок: правило места -> наименьшая ширина, при
которой заполнение не больше предела, кабели рядами укладываются внутри бортов и одножильные
ложатся не больше чем в два слоя -> проверка нагрузки при шаге опор. Места без правила нет: это
ошибка, лоток не подбирается молча.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cad_mep.errors import MepError

from . import pack
from .cables import Cable

PATH = Path(__file__).resolve().parents[2] / "params" / "trays.v1.json"


@functools.lru_cache(None)
def params() -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return raw


def rule(place: str) -> dict[str, Any]:
    for r in params()["rules"]:
        if r["place"] == place:
            found: dict[str, Any] = r
            return found
    raise MepError("tray_place_unknown", f"для места «{place}» нет правила выбора лотка")


@dataclass(frozen=True)
class Tray:
    """Выбранный лоток и то, чем выбор обоснован."""

    place: str
    form: str
    w: int
    h: int
    t: float
    kg_m: float
    article: str
    coating: str
    cover: bool
    partition: bool
    pitch: int | None
    fill: float
    limit: float
    load: float
    step: int
    support: str
    fits: bool
    source: str
    notes: tuple[str, ...] = field(default=())


def sizes(form: str, h: int) -> list[dict[str, Any]]:
    use = set(params()["widths"]["use"])
    found = [s for s in params()["sizes"] if s["form"] == form and s["h"] == h and s["w"] in use]
    if not found:
        raise MepError("tray_size_unknown", f"нет типоразмеров {form} с бортом {h} мм")
    return sorted(found, key=lambda s: int(s["w"]))


def fill_pct(cables: Sequence[Cable], w: float, h: float) -> float:
    """Заполнение, %: площадь кабелей с оболочкой к полезному сечению лотка."""
    return 100 * sum(c.area for c in cables) / (float(params()["pack"]["useful"]) * w * h)


def _suits(
    cables: Sequence[Cable], s: dict[str, Any], limit: float, split: Sequence[int] | None
) -> bool:
    """Подходит ли типоразмер: заполнение каждого отсека, место внутри бортов, слои одножильных."""
    w, h, t = float(s["w"]), float(s["h"]), float(s["t"])
    each = [c for c in cables for _ in range(c.count)]
    ods = [c.od for c in each]
    part = w if split is None else w / 2
    for n in (0,) if split is None else (0, 1):
        idx = [i for i in range(len(each)) if split is None or split[i] == n]
        area = sum(math.pi * ods[i] ** 2 / 4 for i in idx)
        if 100 * area / (float(params()["pack"]["useful"]) * part * h) > limit:
            return False
        lay = pack.rows([ods[i] for i in idx], part - 2 * t)
        single = sum(1 for r in lay if any(each[idx[k]].single for k in r))
        if single > int(params()["pack"]["single_layers"]):
            return False
    return pack.fits(ods, w, h, t, split=split)


def safe_load(h: int, step: int) -> float:
    """Нагрузка, которую лоток несёт при этом шаге опор, кг/м (наименьшая по ширинам каталога)."""
    table = params()["safe_load_kg_m"]
    span = "1500" if step <= 1500 else "2000"
    if step > 2000:
        raise MepError("tray_span", f"шаг опор {step} мм больше 2000: нагрузки в справочнике нет")
    return float(table[span][str(h)])


def choose(
    place: str,
    cables: Sequence[Cable],
    *,
    max_w: int | None = None,
    min_w: int = 0,
    cover: bool | None = None,
    split: Sequence[int] | None = None,
) -> Tray:
    """Лоток для этих кабелей в этом месте.

    `max_w` - шире нельзя (отверстие в плите, проход). Не помещается - самый широкий допустимый с
    `fits=False`: решение о втором лотке принимает вызывающий и пишет замечание. `split` - отсек
    каждого кабеля при перегородке; не задан - первые слева, поровну по площади (`pack.halves`).
    """
    r = rule(place)
    if not cables:
        raise MepError("tray_no_cables", f"{r['title']}: нет кабелей, лоток не выбирается")
    min_w = max(min_w, int(r.get("min_w", 0)))
    options = [s for s in sizes(r["form"], r["h"]) if s["w"] >= min_w]
    if max_w is not None:
        options = [s for s in options if s["w"] <= max_w]
    if not options:
        raise MepError("tray_no_width", f"{r['title']}: нет ширины от {min_w} до {max_w} мм")
    limit = float(r["limit"])
    if r.get("partition") and split is None:
        split = pack.halves([c.od for c in cables for _ in range(c.count)])
    best = next((s for s in options if _suits(cables, s, limit, split)), None)
    fits = best is not None
    best = best or options[-1]
    load = sum(c.kg_m * c.count for c in cables)
    step = int(r["step"])
    notes = [r["why_limit"], r["why_step"]]
    if load > safe_load(r["h"], step):
        fits = False
        notes.append(f"нагрузка {load:.0f} кг/м больше допустимой при шаге {step} мм")
    return Tray(
        place=place,
        form=r["form"],
        w=int(best["w"]),
        h=int(best["h"]),
        t=float(best["t"]),
        kg_m=float(best["kg_m"]),
        article=str(best["article"]),
        coating=params()["coatings"][r["coating"]],
        cover=bool(r["cover"]) if cover is None else cover,
        partition=bool(r.get("partition", False)),
        pitch=int(best["pitch"]) if "pitch" in best else None,
        fill=round(fill_pct(cables, best["w"], best["h"]), 1),
        limit=limit,
        load=round(load, 1),
        step=step,
        support=str(r["support"]),
        fits=fits,
        source=str(r["source"]),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class Pipe:
    od: float
    id: float
    ratio: float
    fits: bool


def choose_pipe(cables: Sequence[Cable], given_od: float | None = None) -> Pipe:
    """Труба для кабелей: внутренний диаметр не меньше `k` диаметров (у пучка - эквивалентного).

    `given_od` - диаметр задан проектом: не меняется, `fits` говорит, проходит ли он правило.
    """
    p = params()["pipes"]
    n = sum(c.count for c in cables)
    if n == 0:
        raise MepError("pipe_no_cables", "труба без кабелей: диаметр не выбирается")
    d = max(c.od for c in cables) if n == 1 else math.sqrt(sum(c.count * c.od**2 for c in cables))
    if n > 1:
        d *= float(p["bundle"])
    table = [(float(a), float(b)) for a, b in p["od_id"]]
    if given_od is not None:
        found = next((q for q in table if q[0] == float(given_od)), None)
        if found is None:
            raise MepError("pipe_size_unknown", f"трубы Ø{given_od:g} мм нет в таблице диаметров")
        return Pipe(*found, round(found[1] / d, 2), found[1] >= p["k"] * d)
    for od, inner in table:
        if inner >= p["k"] * d:
            return Pipe(od, inner, round(inner / d, 2), True)
    od, inner = table[-1]
    return Pipe(od, inner, round(inner / d, 2), False)


def fire_box(w: float, h: float) -> tuple[int, int, int]:
    """Наружная ширина и высота огнезащитного короба вокруг лотка и толщина плиты, мм."""
    b = params()["fire_box"]
    wall = b["plate"] * b["layers"] + b["frame"]
    return (
        round(w + 2 * (wall + b["side_gap"])),
        round(h + 2 * wall + b["top_gap"] + b["bottom_gap"]),
        b["plate"] * b["layers"],
    )
