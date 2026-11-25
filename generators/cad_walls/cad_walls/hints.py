"""Замечания проверяющего к виду (`--hints`, схема `quantor.cad_walls_hints.v1`).

Подсказка — только область поиска и вердикт «стена ложная»; геометрию и числа строит и считает
движок. Рамка `bbox_mm` — в системе координат DXF вида (мм, X вправо, Y вверх, как полигоны
walls.json); рамкой геометрия не режется: конструкция, заливка или блок двери берутся целиком, по
доле площади внутри рамки (центру блока).

- `false_wall`: конструкции, у которых не меньше `FALSE_WALL_SHARE` площади внутри рамки или id в
  `construction_ids`, исключаются из результата (в том числе каркасные перегородки).
- `missing_wall`: внутри рамки (+ `BOX_MARGIN_MM`) повторный проход тех же правил классов и
  номиналов с ослабленными порогами `WALL_RELAXED` над заливками рамки и над заливками слоя
  `QA_МОНОЛИТ_НЕ_СТЕНА_ПРОВЕРИТЬ`. Берутся только конструкции, не перекрывающие уже найденные.
- `missing_door`: внутри рамки (+ `BOX_MARGIN_MM`) тот же `build_openings` с ослабленными порогами
  `DOOR_RELAXED`; берутся двери с центром в рамке, которых не было (или были без разрыва).
- Другие типы — `unsupported`.

Пороги, которых в `cad_walls` нет (пара линий -> стена в PDF), живут в движке: сюда не переносятся.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import shapely
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls.constructions import (
    Construction,
    assign_ids,
    build_constructions,
    construction_sort_key,
)
from cad_walls.dxfin import QA_MONOLITH_LAYER, Door, DxfInput
from cad_walls.errors import Issue, WallsError
from cad_walls.fill import Fill
from cad_walls.openings import Opening, build_openings
from cad_walls.params import JsonValue, Params

HINTS_SCHEMA = "quantor.cad_walls_hints.v1"
TYPE_FALSE_WALL = "false_wall"
TYPE_MISSING_WALL = "missing_wall"
TYPE_MISSING_DOOR = "missing_door"
SUPPORTED_TYPES = (TYPE_FALSE_WALL, TYPE_MISSING_WALL, TYPE_MISSING_DOOR)

STATUS_APPLIED = "applied"
STATUS_NO_CANDIDATE = "no_candidate"
STATUS_UNSUPPORTED = "unsupported"

# Запас вокруг рамки при поиске, мм
BOX_MARGIN_MM = 200.0
# Доля площади конструкции в рамке, с которой false_wall её исключает
FALSE_WALL_SHARE = 0.6
# Доля площади заливки в рамке с запасом, с которой она участвует в повторном поиске стен
FILL_IN_BOX_SHARE = 0.5
# Кандидат, перекрывающий уже найденное больше этой доли своей площади, — не новая стена
OVERLAP_MAX_SHARE = 0.2
# Допуск совпадения центров проёмов при сопоставлении ослабленного прохода с обычным, мм
OPENING_SAME_TOL_MM = 300.0

# Ослабленные пороги поиска стен (было -> стало) — только для заливок внутри рамки.
WALL_RELAXED: dict[str, float] = {
    "min_construction_area_mm2": 10.0,  # было 100: обрывок штриховки
    "tolerance_masonry_mm": 20.0,  # было 12: допуск совпадения толщины кладки с номиналом
    "off_legend_tolerance_mm": 10.0,  # было 5: номинал вне легенды по измерению
    "off_legend_min_aspect": 2.0,  # было 3: длина стены в толщинах
    "off_legend_width_share": 0.6,  # было 0.8: устойчивость ширины вдоль оси
}
# Ослабленные пороги поиска дверей (было -> стало).
DOOR_RELAXED: dict[str, float] = {
    "door_gap_tol_mm": 600.0,  # было 300: запас к bbox двери при поиске торцов
    "min_gap_mm": 150.0,  # было 300: короче — разрыв чертежа
    "door_jamb_gap_ratio": 3.0,  # было 2: разрыв шире блока по откосу
    "split_angle_deg": 45.0,  # было 30: допуск соосности проёма
    "gap_strip_block_share": 0.25,  # было 0.1: чужая конструкция в полосе разрыва
    "door_void_contact_tol_mm": 30.0,  # было 10: прижатие контура проёма к стенам
    "door_void_reach_mm": 1000.0,  # было 600: подтверждение разрыва контуром блока
}


@dataclass(frozen=True)
class Hint:
    id: str
    type: str
    bbox: tuple[float, float, float, float]
    construction_ids: tuple[str, ...]
    comment: str


@dataclass
class HintResult:
    hint: Hint
    status: str = STATUS_NO_CANDIDATE
    added_ids: list[str] = field(default_factory=list)
    removed_ids: list[str] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "id": self.hint.id,
            "type": self.hint.type,
            "status": self.status,
            "added_ids": self.added_ids,
            "removed_ids": self.removed_ids,
            "reason": self.reason,
        }


class RelaxedParams(Params):
    """Параметры с подменой части значений; хеш и версия — базовых (walls.json их не меняет)."""

    def __init__(self, base: Params, overrides: dict[str, float]) -> None:
        super().__init__({}, base.sha256, base.version)
        self._base = base
        self._overrides = overrides

    def _v(self, name: str) -> JsonValue:
        if name in self._overrides:
            return self._overrides[name]
        return self._base._v(name)


def _bad(message: str) -> WallsError:
    return WallsError("hints_invalid", f"--hints: {message}")


def _bbox(raw: object, where: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, list) or len(raw) != 4:
        raise _bad(f"{where}: bbox_mm — четыре числа [x0, y0, x1, y1]")
    values: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise _bad(f"{where}: bbox_mm — четыре конечных числа")
        values.append(float(v))
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise _bad(f"{where}: bbox_mm — ожидается x1 > x0 и y1 > y0")
    return x0, y0, x1, y1


def _hint(raw: object, index: int) -> Hint:
    where = f"hints[{index}]"
    if not isinstance(raw, dict):
        raise _bad(f"{where}: ожидался объект")
    hid, htype = raw.get("id"), raw.get("type")
    if not isinstance(hid, str) or not hid:
        raise _bad(f"{where}: нет строки id")
    if not isinstance(htype, str) or not htype:
        raise _bad(f"{where}: нет строки type")
    ids_raw = raw.get("construction_ids", [])
    if not isinstance(ids_raw, list) or not all(isinstance(x, str) for x in ids_raw):
        raise _bad(f"{where}: construction_ids — список строк")
    comment = raw.get("comment", "")
    if not isinstance(comment, str):
        raise _bad(f"{where}: comment — строка")
    return Hint(
        id=hid,
        type=htype,
        bbox=_bbox(raw.get("bbox_mm"), where),
        construction_ids=tuple(str(x) for x in ids_raw),
        comment=comment,
    )


def load_hints(path: Path) -> list[Hint]:
    """Читает файл подсказок; нечитаемый или неверный файл — ошибка входа `hints_invalid`."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _bad(f"файл не читается: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != HINTS_SCHEMA:
        raise _bad(f"ожидался объект со schema {HINTS_SCHEMA}")
    items = raw.get("hints")
    if not isinstance(items, list):
        raise _bad("нет списка hints")
    hints = [_hint(item, i) for i, item in enumerate(items)]
    ids = [h.id for h in hints]
    if len(set(ids)) != len(ids):
        raise _bad("id подсказок должны быть уникальны")
    return hints


def _share(geom: BaseGeometry, rect: tuple[float, float, float, float]) -> float:
    """Доля площади геометрии внутри рамки."""
    if geom.is_empty or geom.area <= 0:
        return 0.0
    return float(geom.intersection(box(*rect)).area / geom.area)


def _grown(rect: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    m = BOX_MARGIN_MM
    return rect[0] - m, rect[1] - m, rect[2] + m, rect[3] + m


def _inside(pt: tuple[float, float], rect: tuple[float, float, float, float]) -> bool:
    return rect[0] <= pt[0] <= rect[2] and rect[1] <= pt[1] <= rect[3]


@dataclass
class WallOutcome:
    """Конструкции после подсказок о стенах и итог по каждой подсказке."""

    cons: list[Construction]
    frames: list[Construction]
    added: list[Construction]
    removed_ids: set[str]


def apply_wall_hints(
    hints: list[Hint],
    results: dict[str, HintResult],
    cons: list[Construction],
    frames: list[Construction],
    fill: Fill,
    dxf: DxfInput,
    params: Params,
    legend_masonry: tuple[float, ...],
) -> WallOutcome:
    """`false_wall` затем `missing_wall`; id прежних конструкций не меняются."""
    original = list(cons)
    keep_cons, keep_frames = list(cons), list(frames)
    removed: set[str] = set()
    for hint in hints:
        if hint.type != TYPE_FALSE_WALL:
            continue
        res = results[hint.id]
        names = set(hint.construction_ids)
        hit = [
            c.id
            for c in (*keep_cons, *keep_frames)
            if c.id in names or _share(c.polygon, hint.bbox) >= FALSE_WALL_SHARE
        ]
        if not hit:
            res.reason = (
                f"в рамке нет конструкций с долей площади не меньше {FALSE_WALL_SHARE:.0%} "
                "и id из construction_ids"
            )
            continue
        removed.update(hit)
        keep_cons = [c for c in keep_cons if c.id not in removed]
        keep_frames = [c for c in keep_frames if c.id not in removed]
        res.status, res.removed_ids = STATUS_APPLIED, sorted(hit)
    added: list[Construction] = []
    base_union = shapely.union_all([c.polygon for c in original]) if original else Polygon()
    all_fill = [p for polys in fill.polygons.values() for p in polys]
    fill_union = shapely.union_all(all_fill) if all_fill else Polygon()
    layers = {
        "masonry": dxf.masonry_layers,
        "monolith": (
            {**dxf.monolith_layers, QA_MONOLITH_LAYER: dxf.qa_monolith}
            if not dxf.qa_monolith.is_empty
            else dxf.monolith_layers
        ),
    }
    relaxed = RelaxedParams(params, WALL_RELAXED)
    for hint in hints:
        if hint.type != TYPE_MISSING_WALL:
            continue
        res = results[hint.id]
        found, reason = _find_missing_walls(
            hint, fill, fill_union, base_union, added, dxf, layers, relaxed, legend_masonry
        )
        if not found:
            res.reason = reason
            continue
        assign_ids(
            found,
            frozenset({c.id for c in original} | {c.id for c in added} | removed),
        )
        added.extend(found)
        res.status, res.added_ids = STATUS_APPLIED, [c.id for c in found]
    final = sorted([*keep_cons, *added], key=construction_sort_key)
    return WallOutcome(final, keep_frames, added, removed)


def _find_missing_walls(
    hint: Hint,
    fill: Fill,
    fill_union: BaseGeometry,
    base_union: BaseGeometry,
    added: list[Construction],
    dxf: DxfInput,
    layers: dict[str, dict[str, BaseGeometry]],
    relaxed: Params,
    legend_masonry: tuple[float, ...],
) -> tuple[list[Construction], str]:
    zone = _grown(hint.bbox)
    polygons: dict[str, list[Polygon]] = {
        fam: [p for p in polys if _share(p, zone) >= FILL_IN_BOX_SHARE]
        for fam, polys in fill.polygons.items()
    }
    qa = [
        g
        for g in shapely.get_parts(dxf.qa_monolith)
        if isinstance(g, Polygon)
        and _share(g, zone) >= FILL_IN_BOX_SHARE
        and (fill_union.is_empty or fill_union.intersection(g).area <= OVERLAP_MAX_SHARE * g.area)
    ]
    polygons["monolith"] = [*polygons["monolith"], *qa]
    if not any(polygons.values()):
        return [], (
            "в рамке нет заливок кладки и монолита и заливок слоя "
            f"{QA_MONOLITH_LAYER}: стена не получена из DXF движка (пороги пары линий - в движке)"
        )
    local: list[Issue] = []
    built = build_constructions(
        Fill(polygons),
        layers,
        relaxed,
        local,
        legend_masonry,
    )
    prior = shapely.union_all([base_union, *[c.polygon for c in added]])
    fresh = [
        c for c in built if c.polygon.intersection(prior).area <= OVERLAP_MAX_SHARE * c.polygon.area
    ]
    if fresh:
        return fresh, ""
    return [], (
        "ослабленные пороги не дали новых конструкций: заливки в рамке "
        f"({sum(len(v) for v in polygons.values())}) уже учтены обычным проходом"
    )


def _same_opening(a: Opening, b: Opening) -> bool:
    if a.handle is not None or b.handle is not None:
        return a.handle == b.handle
    return math.dist(a.center, b.center) <= OPENING_SAME_TOL_MM


def apply_door_hints(
    hints: list[Hint],
    results: dict[str, HintResult],
    cons: list[Construction],
    doors: list[Door],
    openings: list[Opening],
    params: Params,
) -> list[Opening]:
    """`missing_door`: ослабленный `build_openings`; берутся новые двери с центром в рамке."""
    todo = [h for h in hints if h.type == TYPE_MISSING_DOOR]
    if not todo:
        return openings
    relaxed = build_openings(cons, doors, RelaxedParams(params, DOOR_RELAXED))
    out = list(openings)
    for hint in todo:
        res = results[hint.id]
        zone = _grown(hint.bbox)
        in_zone = [d for d in doors if _inside(d.center, zone)]
        added: list[Opening] = []
        removed: list[Opening] = []
        for cand in relaxed:
            if cand.kind != "door" or cand.status == "no_data" or not _inside(cand.center, zone):
                continue
            same = [o for o in out if o.kind == "door" and _same_opening(o, cand)]
            if any(o.status != "no_data" for o in same):
                continue  # обычный проход дверь уже нашёл
            removed.extend(same)
            added.append(cand)
        if not added:
            res.reason = (
                "в рамке нет блока двери движка (INSERT на слоях дверей): "
                "дверь без блока из примитивов не строится"
                if not in_zone
                else f"блоков двери в рамке: {len(in_zone)}, разрыв стены не найден и при "
                "ослабленных порогах"
            )
            continue
        taken = {o.id for o in out if o not in removed}
        for cand in added:
            while cand.id in taken:
                cand.id = f"{cand.id}-h"
            taken.add(cand.id)
        out = [o for o in out if o not in removed] + added
        res.status = STATUS_APPLIED
        res.added_ids = [o.id for o in added]
        res.removed_ids = [o.id for o in removed]
    out.sort(key=lambda o: (o.kind, o.center[1], o.center[0], o.id))
    return out


def new_results(hints: list[Hint]) -> dict[str, HintResult]:
    """Итоги по подсказкам: неподдерживаемый тип сразу `unsupported`."""
    out: dict[str, HintResult] = {}
    for h in hints:
        res = HintResult(h)
        if h.type not in SUPPORTED_TYPES:
            res.status = STATUS_UNSUPPORTED
            res.reason = f"тип {h.type!r} не поддерживается (есть: {', '.join(SUPPORTED_TYPES)})"
        out[h.id] = res
    return out
