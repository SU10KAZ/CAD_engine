"""Что генератору дают готовым: подписи ниш архитектурного листа, реестр стояков, места пожарных
шкафов, границы квартир.

На листах АР ниши подписаны по разделам («ЭОМ», «ЭОМ-СПЗ», «СС-СПЗ»), а модель листа ждёт шифры
«ЭО», «СПЗ», «СС»: подписи переводятся в них. Реестр стояков (файл `--given`) старше подписей: он
собран по листам АР, отверстиям плит КР и схемам ВРУ, поэтому подписи этих систем с листа тогда не
читаются. Границы квартир (`walls`) — из проверенной разметки помещений: там, где перегородка на
листе нарисована одной линией или не распознана, квартиры иначе сливаются через лоджии и террасы.
Координаты файла — мм DXF вида.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_eom.lift_shafts import sheet_walls, wall_fill
from cad_eom.model import Pt
from cad_mep import dxfin, rooms
from cad_mep.dxfin import Door
from cad_mep.errors import EXIT_INPUT, MepError
from cad_mep.frame import Frame
from cad_mep.labels import split_shaft_text
from cad_mep.pdfsrc import WallFill, WordPt
from cad_mep.plan import PlanInput, PlanModel
from cad_mep.raster import lookup_mask

SCHEMA = "quantor.cad_eom.given.v1"
SYSTEMS = ("ЭО", "СПЗ", "СС")
DOOR_CLEAR_MM = 380.0  # проход у полотна двери: толщина стены и откос
DOOR_REACH_MM = 1000.0  # граница поперёк прохода дальше этого — уже не прихожая у двери
DOOR_FREE_MM = 150.0  # от полотна до конца стены, в которой стоит дверь
OUTLINE_MM = 300.0  # наружный контур разметки — по внутренней грани фасада с такой точностью
MARK_REACH_MM = 2000.0  # от места марки до её комнаты: дальше — комната не та
OUTDOOR_SHARE = 0.5  # внутри контура меньше половины помещения — это улица
OUTDOOR_SAMPLES = 2000
ACROSS_SHARE = 0.8  # граница пересекает проход, а не идёт вдоль него
FREE_SHARE = 0.05  # стен в проходе нет
OWN_SHARE = 0.5  # место у двери больше чем наполовину внутри квартиры — дверь внутренняя
WORD_PT = 2.0  # половина рамки слова, которым стояк реестра входит в модель листа


@dataclass(frozen=True)
class Given:
    risers: tuple[tuple[str, Pt], ...] = ()  # система и место, мм DXF
    hydrants: tuple[Pt, ...] = ()
    walls: tuple[tuple[Pt, ...], ...] = ()  # полосы по границам квартир, у дверей разрываются
    facade: tuple[tuple[Pt, ...], ...] = ()  # то же по наружному контуру: и у балконных дверей
    marks: tuple[tuple[str, Pt], ...] = ()  # марки помещений, которых на плане нет: шифр и место
    cold: tuple[str, ...] = ()  # марки лоджий и террас: общая терраса иначе сливает квартиры
    direction_signs: bool = False  # указатель направления эвакуации на этаже (СОУЭ 4 типа)
    lifts: tuple[Pt, ...] = ()  # места лифтов с других этажей: на листе их не подписали
    # наружные контуры отапливаемых комнат и МОП: за ними комнат нет
    outline: tuple[tuple[Pt, ...], ...] = ()
    places: tuple[tuple[str, Pt], ...] = ()  # комната по разметке: шифр марки и место внутри
    apartments: tuple[tuple[Pt, ...], ...] = ()  # контуры квартир по разметке, без лоджий

    @property
    def shapes(self) -> bool:
        """Даны ли сведения о помещениях, а не только стояки и шкафы."""
        return bool(self.walls or self.facade or self.outline or self.places or self.cold)

    def json(self) -> dict[str, object]:
        return {
            "risers": [{"system": s, "x_mm": q[0], "y_mm": q[1]} for s, q in self.risers],
            "hydrants": [list(q) for q in self.hydrants],
            "walls": len(self.walls),
            "facade": len(self.facade),
            "marks": [m for m, _q in self.marks],
            "cold": list(self.cold),
            "direction_signs": self.direction_signs,
            "lifts": [list(q) for q in self.lifts],
            "outline": len(self.outline),
            "places": len(self.places),
            "apartments": len(self.apartments),
        }


def _bad(message: str) -> MepError:
    return MepError("given_invalid", f"--given: {message}", EXIT_INPUT)


def _point(x: object, y: object, what: str) -> Pt:
    for v in (x, y):
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise _bad(f"{what}: ожидались два числа, мм")
    return (float(str(x)), float(str(y)))


def _points(raw: Mapping[str, object], key: str, what: str) -> tuple[Pt, ...]:
    items = raw.get(key, [])
    if not isinstance(items, list) or any(not isinstance(q, list) or len(q) != 2 for q in items):
        raise _bad(f"{what}: ожидались два числа, мм")
    return tuple(_point(q[0], q[1], what) for q in items)


def _marked(raw: Mapping[str, object], key: str) -> tuple[tuple[str, Pt], ...]:
    items = raw.get(key, [])
    if not isinstance(items, list):
        raise _bad(f"{key}: ожидался список марок")
    out: list[tuple[str, Pt]] = []
    for r in items:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str):
            raise _bad(f"{key}: у марки помещения нужны id и место")
        out.append((r["id"], _point(r.get("x_mm"), r.get("y_mm"), "марка помещения")))
    return tuple(out)


def _areas(raw: Mapping[str, object], key: str) -> tuple[tuple[Pt, ...], ...]:
    """Контуры площадей: пересекающий сам себя потерял бы одну из петель молча."""
    out = _rings(raw, key)
    if any(not Polygon(r).is_valid for r in out):
        raise _bad(f"{key}: контур пересекает сам себя")
    return out


def _rings(raw: Mapping[str, object], key: str) -> tuple[tuple[Pt, ...], ...]:
    items = raw.get(key, [])
    if not isinstance(items, list):
        raise _bad(f"{key}: ожидался список контуров")
    out: list[tuple[Pt, ...]] = []
    for ring in items:
        if not isinstance(ring, list) or len(ring) < 3:
            raise _bad(f"{key}: ожидался контур из трёх и более точек")
        if any(not isinstance(q, list) or len(q) != 2 for q in ring):
            raise _bad(f"{key}: точка — два числа, мм")
        out.append(tuple(_point(q[0], q[1], key) for q in ring))
    return tuple(out)


def read_given(path: Path | None) -> Given:
    if path is None:
        return Given()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _bad(f"{path.name} не читается ({exc})") from exc
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise _bad(f"ожидалась схема {SCHEMA}")
    risers: list[tuple[str, Pt]] = []
    listed = raw.get("risers", [])
    if not isinstance(listed, list):
        raise _bad("risers: ожидался список стояков")
    for r in listed:
        if not isinstance(r, dict) or r.get("system") not in SYSTEMS:
            raise _bad(f"стояк: система — одна из {', '.join(SYSTEMS)}")
        risers.append((str(r["system"]), _point(r.get("x_mm"), r.get("y_mm"), "стояк")))
    hydrants = _points(raw, "hydrants", "пожарный шкаф")
    cold = raw.get("cold", [])
    if not isinstance(cold, list) or not all(isinstance(c, str) for c in cold):
        raise _bad("cold: ожидался список марок")
    signs = raw.get("direction_signs", False)
    if not isinstance(signs, bool):
        raise _bad("direction_signs: да или нет")
    return Given(
        tuple(risers),
        hydrants,
        _rings(raw, "walls"),
        _rings(raw, "facade"),
        _marked(raw, "marks"),
        tuple(cold),
        signs,
        _points(raw, "lifts", "лифт"),
        _areas(raw, "outline"),
        _marked(raw, "places"),
        _areas(raw, "apartments"),
    )


def split_label(text: str, aliases: Mapping[str, str]) -> list[tuple[str, int, int]] | None:
    """«ЭОМЭОМ_СПЗ» -> [(«ЭО», 0, 3), («СПЗ», 3, 10)]: наехавшие подписи читаются по порядку.
    Не подпись ниши — None. Длинные подписи — раньше коротких."""
    names = sorted(aliases, key=lambda a: (-len(a), a))
    out: list[tuple[str, int, int]] = []
    i = 0
    while i < len(text):
        name = next((a for a in names if text.startswith(a, i)), None)
        if name is None:
            return None
        out.append((aliases[name], i, i + len(name)))
        i += len(name)
    return out or None


def _part(w: WordPt, code: str, a: float, b: float) -> WordPt:
    """Часть слова от доли a до доли b его длины; вертикальная подпись читается снизу вверх."""
    if w.y1 - w.y0 > w.x1 - w.x0:
        h = w.y1 - w.y0
        return WordPt(code, w.x0, w.y1 - h * b, w.x1, w.y1 - h * a)
    d = w.x1 - w.x0
    return WordPt(code, w.x0 + d * a, w.y0, w.x0 + d * b, w.y1)


def simple_parts(g: BaseGeometry) -> list[Polygon]:
    """Многоугольники без дыр: кольцо вокруг комнаты режется, иначе заливка закроет саму комнату."""
    out: list[Polygon] = []
    for part in shapely.get_parts(g):
        if not isinstance(part, Polygon) or part.area < 1.0:
            continue
        if not part.interiors:
            out.append(part)
            continue
        x = Polygon(part.interiors[0]).representative_point().x
        x0, y0, x1, y1 = part.bounds
        for half in (box(x0, y0, x, y1), box(x, y0, x1, y1)):
            out += simple_parts(part.intersection(half))
    return out


def _short_of_door(
    d: Door, inner: BaseGeometry, walls: BaseGeometry, homes: BaseGeometry
) -> list[BaseGeometry]:
    """Разметка не дошла до входной двери: граница пересекает проход у полотна по пустому месту,
    стены там нет, а место у двери не входит ни в одну квартиру homes. У внутренней двери оно —
    в своей квартире, и граница за ним настоящая. Возвращает проход до границы включительно."""
    (ax, ay), (bx, by) = d.a, d.b
    n = d.normal()
    out: list[BaseGeometry] = []
    for sgn in (1.0, -1.0):

        def way(lo: float, hi: float, s: float = sgn) -> Polygon:
            u, v = (n[0] * lo * s, n[1] * lo * s), (n[0] * hi * s, n[1] * hi * s)
            return Polygon(
                [
                    (ax + u[0], ay + u[1]),
                    (bx + u[0], by + u[1]),
                    (bx + v[0], by + v[1]),
                    (ax + v[0], ay + v[1]),
                ]
            )

        across = inner.intersection(way(DOOR_CLEAR_MM, DOOR_REACH_MM))
        if across.is_empty:
            continue
        along = [
            ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / d.width for x, y in _points_of(across)
        ]
        far = max(((x - ax) * n[0] + (y - ay) * n[1]) * sgn for x, y in _points_of(across))
        passage = way(DOOR_FREE_MM, far)
        near = min(((x - ax) * n[0] + (y - ay) * n[1]) * sgn for x, y in _points_of(across))
        pocket = way(DOOR_FREE_MM, max(near, DOOR_CLEAR_MM))
        if pocket.intersection(homes).area > OWN_SHARE * pocket.area:
            continue
        if (
            max(along) - min(along) >= ACROSS_SHARE * d.width
            and passage.intersection(walls).area <= FREE_SHARE * passage.area
        ):
            out.append(way(0.0, far + 1.0))
    return out


def _points_of(g: BaseGeometry) -> list[Pt]:
    return [(float(x), float(y)) for x, y in shapely.get_coordinates(g)]


def _borders(plan: PlanInput, given: Given) -> list[WallFill]:
    """Границы квартир как заливки стен: у дверных полотен листа граница разрывается, наружный
    контур — нет."""
    if not (given.walls or given.facade):
        return []

    def union(rings: Sequence[Sequence[Pt]]) -> BaseGeometry:
        to = plan.frame.dxf_to_local
        return shapely.union_all(
            [shapely.make_valid(Polygon([to(x, y) for x, y in r])) for r in rings]
        )

    doors = dxfin.load_doors(plan.view_doc, plan.params, (plan.fx0, plan.fy0))
    inner, walls = union(given.walls), shapely.union_all(sheet_walls(plan))
    homes = union(given.apartments)
    ways: list[BaseGeometry] = []
    for d in doors:
        ways.append(LineString([d.a, d.b]).buffer(DOOR_CLEAR_MM, cap_style="flat"))
        if not homes.is_empty:  # без контуров квартир входную дверь от внутренней не отличить
            ways += _short_of_door(d, inner, walls, homes)
    whole = inner.difference(shapely.union_all(ways)).union(union(given.facade))
    return [wall_fill(plan, list(q.exterior.coords)[:-1]) for q in simple_parts(whole)]


def _unlisted(text: str, codes: tuple[str, ...]) -> str:
    """Подпись шахты без систем реестра: «ЭО/СС» исчезает, «ОВ/СС» остаётся как «ОВ»."""
    if text in SYSTEMS:
        return ""
    parts = split_shaft_text(text, codes)
    if not parts or not set(parts) & set(SYSTEMS):
        return text
    return "/".join(p for p in parts if p not in SYSTEMS)


def with_given(plan: PlanInput, given: Given, aliases: Mapping[str, str]) -> PlanInput:
    """Лист, на котором стояки подписаны шифрами модели — из реестра, а нет его — с подписей АР, — и
    границы квартир закрыты."""
    x0, y0, x1, y1 = plan.zone
    cold = set(given.cold)
    codes = tuple(sorted(plan.params.texts("shaft_codes"), key=lambda c: (-len(c), c)))
    out: list[WordPt] = []
    for w in plan.page.words:
        inside = x0 <= (w.x0 + w.x1) / 2 <= x1 and y0 <= (w.y0 + w.y1) / 2 <= y1
        if w.text in cold:  # и строка экспликации: иначе лоджии находят комнату по площади
            continue
        parts = split_label(w.text, aliases) if inside else None
        if parts is None:
            text = _unlisted(w.text, codes) if given.risers and inside else w.text
            if text:
                out.append(w if text == w.text else dataclasses.replace(w, text=text))
            continue
        if not given.risers:
            n = len(w.text)
            out += [_part(w, code, a / n, b / n) for code, a, b in parts]
    for system, (x, y) in (*given.risers, *given.marks):
        px, py = plan.frame.dxf_to_pt(x, y)
        out.append(WordPt(system, px - WORD_PT, py - WORD_PT, px + WORD_PT, py + WORD_PT))
    fills = [*plan.page.wall_fills, *_borders(plan, given)]
    page = dataclasses.replace(plan.page, words=out, wall_fills=fills)
    return dataclasses.replace(plan, page=page)


def local(plan: PlanInput, pts: Sequence[Pt]) -> list[Pt]:
    """Точки DXF вида — в координаты модели листа."""
    return [plan.frame.dxf_to_local(x, y) for x, y in pts]


TERRACE = "terrace"  # вид помещения модели: наружная площадка, не комната


def _outdoors(pm: PlanModel, given: Given, frame: Frame) -> set[int]:
    """Помещения модели за наружным контуром: крыша, терраса соседей, земля под консолью."""
    if not given.outline:
        return set()
    m, step = pm.model, pm.model.gr.step
    rings = [Polygon([frame.dxf_to_local(x, y) for x, y in r]) for r in given.outline]
    hull = shapely.union_all(rings).buffer(OUTLINE_MM)
    shapely.prepare(hull)
    out: set[int] = set()
    for c in m.comps.values():
        if c.kind not in ("room", "unlabeled", "tiny"):
            continue
        ys, xs = np.nonzero(m.lab == c.id)
        k = max(1, len(xs) // OUTDOOR_SAMPLES)
        within = shapely.contains_xy(hull, (xs[::k] + 0.5) * step, (ys[::k] + 0.5) * step)
        if float(within.mean()) < OUTDOOR_SHARE:
            out.add(c.id)
    return out


def _single_marks(pm: PlanModel, given: Given, plan: PlanInput) -> None:
    """Одна марка у двух помещений (номер санузла напечатан и на террасе): верна та, что стоит по
    разметке, у другого помещения марки нет."""
    m = pm.model
    at: dict[str, set[int]] = {}
    for c in m.comps.values():
        for r in c.room_labels:
            at.setdefault(r.room_id, set()).add(c.id)
    for room_id, (x, y) in given.places:
        ids = at.get(room_id, set())
        iy, ix = m.gr.ij(*plan.frame.dxf_to_local(x, y))
        home = int(m.lab[iy, ix]) if m.gr.inside(iy, ix) else 0
        if len(ids) < 2 or home not in ids:
            continue
        for cid in ids - {home}:
            c = m.comps[cid]
            c.room_labels[:] = [r for r in c.room_labels if r.room_id != room_id]
            if not c.room_labels:
                c.kind = "unlabeled"


def _marks_back(pm: PlanModel, given: Given, plan: PlanInput, out: set[int]) -> None:
    """Марка комнаты бывает напечатана на фасаде или за ним, и комнатой становится улица. Такая
    марка возвращается в здание: в помещение, где она стоит по разметке, а нет её там — в ближайшее
    своей квартиры или без марок, но не в чужое. Марки лоджий и террас остаются на месте."""
    m, step = pm.model, pm.model.gr.step
    places = {k: plan.frame.dxf_to_local(*q) for k, q in given.places}
    rooms_ = [c for c in m.comps.values() if c.kind in ("room", "unlabeled") and c.id not in out]
    for cid in sorted(out):
        for r in m.comps[cid].room_labels:
            if r.room_id in given.cold:
                continue
            key = (r.section, r.apt_index)
            own = [
                c.id for c in rooms_ if all((q.section, q.apt_index) == key for q in c.room_labels)
            ]
            ys, xs = np.nonzero(lookup_mask(m.lab, own))
            if not len(xs):
                continue
            x, y = places.get(r.room_id, r.word.c)
            d = np.hypot((xs + 0.5) * step - x, (ys + 0.5) * step - y)
            k = int(np.argmin(d))
            if float(d[k]) <= MARK_REACH_MM:
                home = m.comps[int(m.lab[ys[k], xs[k]])]
                home.room_labels.append(r)
                home.kind = "room"


@dataclass(frozen=True)
class Isolated:
    links: int = 0  # разорванные связи между комнатами разных квартир
    outdoor: int = 0  # помещений, признанных наружными площадками
    lost: tuple[str, ...] = ()  # марки комнат, которых в своих квартирах не стало


def _lost_marks(pm: PlanModel, given: Given) -> tuple[str, ...]:
    """Марки комнат квартир с плана, которые после сборки не в помещениях своей квартиры."""
    m = pm.model
    home = {(a.section, a.k): a.idx for a in m.apts.values()}
    kept = {
        r.room_id
        for c in m.comps.values()
        for r in c.room_labels
        if c.apt is not None and home.get((r.section, r.apt_index)) == c.apt
    }
    known = {r.room_id for r in pm.lab.rooms if r.apt_index is not None}
    return tuple(sorted(known - kept - set(given.cold)))


def isolate_terraces(pm: PlanModel, given: Given, plan: PlanInput) -> Isolated:
    """Общая терраса или лоджия квартиры не соединяет. При закрытых границах квартир помещение с
    марками двух квартир или с дверями в комнаты двух квартир — наружная площадка: её марки и двери
    в сборке квартир не участвуют. Двери между комнатами разных квартир не бывает: такая связь
    (люк шахты, терраса с чужой маркой) рвётся."""
    if not given.shapes:
        return Isolated()
    if pm.lab.fallback:
        raise _bad("на листе нет марок «квартира/комната»: границы и места комнат не применить")
    m = pm.model
    cold = set(given.cold)
    _single_marks(pm, given, plan)

    def owners(comp: int) -> set[tuple[str, int]]:
        return {
            (r.section, r.apt_index)
            for r in m.comps[comp].room_labels
            if r.apt_index is not None and r.room_id not in cold
        }

    def strangers(a: int | None, b: int | None) -> bool:
        if a is None or b is None or a not in m.comps or b not in m.comps:
            return False
        p, q = owners(a), owners(b)
        return len(p) == 1 and len(q) == 1 and p != q

    keep = [lk for lk in m.door_links if not strangers(lk.a, lk.b)]
    cut = len(m.door_links) - len(keep)
    m.door_links = keep
    out: set[int] = _outdoors(pm, given, plan.frame)
    _marks_back(pm, given, plan, out)
    for c in m.comps.values():
        if c.kind not in ("room", "unlabeled") or c.id in out:
            continue
        own = owners(c.id)
        if len(own) > 1 or (c.room_labels and not own and c.kind == "room"):
            out.add(c.id)  # марки двух квартир или только лоджии: ей марку дают и по площади
        elif not own:
            ends = [(lk.a, lk.b) for lk in m.door_links if c.id in (lk.a, lk.b)]
            near = {
                q for pair in ends for q in pair if q is not None and q != c.id and q in m.comps
            }
            if len({o for q in near for o in owners(q)}) > 1:
                out.add(c.id)
    if not out and not cut:
        return Isolated(lost=_lost_marks(pm, given))
    for cid in out:
        m.comps[cid].kind = TERRACE
        m.comps[cid].room_labels.clear()
    for c in m.comps.values():
        c.apt = None
    rooms.build_apartments(m, pm.lab, plan.params)
    return Isolated(cut, len(out), _lost_marks(pm, given))
