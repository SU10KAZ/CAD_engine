"""Чтение DXF вида: штриховки кладки и монолита по слоям и блоки дверей.

Штриховка читается вместе с контурами-отверстиями по чётно-нечётному правилу вложенности:
флаги external/outermost в выходе движка и в чужих DXF расставлены непоследовательно, а
вложенность однозначна. Дуги границы спрямляются с допуском из params.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import ezdxf.bbox
import ezdxf.path
import shapely
from ezdxf.entities.hatch import Hatch
from ezdxf.entities.insert import Insert
from ezdxf.entities.lwpolyline import LWPolyline
from ezdxf.filemanagement import readfile
from ezdxf.lldxf.const import DXFError
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.errors import WallsError
from cad_walls.params import Params

MIN_RING_AREA_MM2 = 1.0
# Слой пролётов окон плана АР (движок 2026.11.13+): замкнутая LWPOLYLINE «длина пролёта x толщина
# стены-хозяина», XDATA AR_PLAN_PASS: window_bay, bay_id=…, length_mm=…
WINDOW_LAYERS = ("04_ОКНА",)
WINDOW_APPID = "AR_PLAN_PASS"
WINDOW_ROLE = "window_bay"
WINDOW_BAY_ID_PREFIX = "bay_id="
WINDOW_LENGTH_PREFIX = "length_mm="
# Блок двери движка (INSERT на слое дверей): части блока помечены XDATA AR_PLAN_PASS с ролью.
# Контур проёма — замкнутая LWPOLYLINE «ширина проёма x глубина» между откосами; когда движок
# нашёл проём не целиком — отдельные грани откосов (незамкнутые LWPOLYLINE).
DOOR_ROLE_VOID = "opening_void_boundary_not_material"
DOOR_ROLE_JAMB = "opening_jamb_face_partial_geometry"

# Слой движка: заливки цвета монолита, признанные не стеной (замкнутые LWPOLYLINE: контур и
# отверстия).
# В обычный расчёт не идёт; кандидатом служит только по подсказке `missing_wall` (hints.py).
QA_MONOLITH_LAYER = "QA_МОНОЛИТ_НЕ_СТЕНА_ПРОВЕРИТЬ"

Seg = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class Door:
    """Блок двери: центр и размеры bbox (включает дугу открывания)."""

    block_name: str
    handle: str
    center: tuple[float, float]
    width: float
    height: float
    # контур проёма из блока двери движка (между откосами, глубина — стена или коробка); нет — None
    void: Polygon | None = None
    # грани откосов из блока двери, когда контура проёма нет (движок нашёл не оба откоса)
    jambs: tuple[Seg, ...] = ()

    @property
    def max_side(self) -> float:
        return max(self.width, self.height)


@dataclass(frozen=True)
class WindowBay:
    """Пролёт окна со слоя окон: прямоугольник проёма, его номер и длина пролёта из XDATA."""

    bay_id: str
    handle: str
    length_mm: float | None
    rect: Polygon


@dataclass
class DxfInput:
    """Содержимое DXF: геометрия по слоям (объединение штриховок слоя) и двери."""

    dxf_sha256: str
    masonry_layers: dict[str, BaseGeometry] = field(default_factory=dict)
    monolith_layers: dict[str, BaseGeometry] = field(default_factory=dict)
    doors: list[Door] = field(default_factory=list)
    windows: list[WindowBay] = field(default_factory=list)
    # Исходные штрихи штриховки кладки (слой движка AUX_КЛАДКА_ШТРИХОВКА): начало и конец штриха.
    hatch_strokes: list[Seg] = field(default_factory=list)
    # заливки слоя QA_МОНОЛИТ_НЕ_СТЕНА_ПРОВЕРИТЬ: в расчёт не входят, только кандидаты подсказок
    qa_monolith: BaseGeometry = field(default_factory=Polygon)
    # кладка по классу ИИ (`layers_masonry_ai`, движок 2026.11.30), входит и в masonry_layers
    masonry_ai: BaseGeometry = field(default_factory=Polygon)
    # заливки слоёв утеплителя движка (`layers_insulation` без слоёв ИИ): отдельно от кладки
    insulation: BaseGeometry = field(default_factory=Polygon)
    # заливки слоёв утеплителя по классу ИИ (`layers_insulation_ai`): отдельно от `insulation`
    insulation_ai: BaseGeometry = field(default_factory=Polygon)
    # стены из подсказки правщика (`layers_masonry_hint`), входят и в masonry_layers
    masonry_hint: BaseGeometry = field(default_factory=Polygon)
    # заливки слоя остекления (`layers_glazing`): не конструкции, только контур плиты и glazing[]
    glazing: BaseGeometry = field(default_factory=Polygon)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ring(points: list[tuple[float, float]]) -> Polygon | None:
    if len(points) < 3:
        return None
    poly = Polygon(points)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area < MIN_RING_AREA_MM2:
        return None
    if poly.geom_type != "Polygon":
        poly = max(shapely.get_parts(poly), key=lambda g: g.area)
    return poly if isinstance(poly, Polygon) else None


def even_odd(rings: list[Polygon]) -> BaseGeometry:
    """Заливка по чётно-нечётному правилу: чётная вложенность — материал, нечётная — дыра."""
    if not rings:
        return Polygon()
    rings = sorted(rings, key=lambda r: (-r.area, r.bounds))
    probes = [r.representative_point() for r in rings]
    depth = [sum(1 for j in range(i) if rings[j].contains(probes[i])) for i in range(len(rings))]
    result: BaseGeometry = Polygon()
    for level in range(max(depth) + 1):
        group = [r for r, d in zip(rings, depth, strict=True) if d == level]
        merged = shapely.union_all(group)
        result = result.union(merged) if level % 2 == 0 else result.difference(merged)
    return result


def _hatch_geometry(hatch: Hatch, arc_tol: float) -> BaseGeometry:
    ocs = hatch.ocs()
    elevation = float(hatch.dxf.elevation.z)
    rings: list[Polygon] = []
    for boundary in hatch.paths:
        path = ezdxf.path.from_hatch_boundary_path(boundary, ocs=ocs, elevation=elevation)
        for sub in path.sub_paths():
            pts = [(float(v.x), float(v.y)) for v in sub.flattening(arc_tol)]
            ring = _ring(pts)
            if ring is not None:
                rings.append(ring)
    return even_odd(rings)


def _door_frame(entity: Insert) -> tuple[Polygon | None, tuple[Seg, ...]]:
    """Контур проёма и грани откосов из частей блока двери (роль — в XDATA части)."""
    void: Polygon | None = None
    jambs: list[Seg] = []
    for part in entity.virtual_entities():
        if not isinstance(part, LWPolyline) or not part.has_xdata(WINDOW_APPID):
            continue
        roles = {
            str(t.value)
            for t in part.get_xdata(WINDOW_APPID)
            if t.code == 1000 and isinstance(t.value, str)
        }
        pts = [(float(x), float(y)) for x, y in part.get_points("xy")]
        if DOOR_ROLE_VOID in roles and void is None:
            void = _ring(pts)
        elif DOOR_ROLE_JAMB in roles:
            jambs.extend((a, b) for a, b in pairwise(pts) if a != b)
    return void, tuple(jambs)


def _door(entity: Insert) -> Door | None:
    box = ezdxf.bbox.extents([entity])
    if not box.has_data:
        return None
    ext = box.extmax - box.extmin
    mid = (box.extmin + box.extmax) / 2
    void, jambs = _door_frame(entity)
    return Door(
        block_name=str(entity.dxf.name),
        handle=str(entity.dxf.handle),
        center=(float(mid.x), float(mid.y)),
        width=float(ext.x),
        height=float(ext.y),
        void=void,
        jambs=jambs,
    )


def _window_bay(entity: LWPolyline) -> WindowBay | None:
    """Пролёт окна: нужны роль window_bay и bay_id в XDATA и непустой прямоугольник."""
    if not entity.has_xdata(WINDOW_APPID):
        return None
    tags = [
        str(t.value)
        for t in entity.get_xdata(WINDOW_APPID)
        if t.code == 1000 and isinstance(t.value, str)
    ]
    if not tags or tags[0] != WINDOW_ROLE:
        return None
    bay_id = next(
        (t[len(WINDOW_BAY_ID_PREFIX) :] for t in tags if t.startswith(WINDOW_BAY_ID_PREFIX)), ""
    )
    if not bay_id:
        return None
    length: float | None = None
    for t in tags:
        if t.startswith(WINDOW_LENGTH_PREFIX):
            try:
                length = float(t[len(WINDOW_LENGTH_PREFIX) :])
            except ValueError:
                length = None
    ring = _ring([(float(x), float(y)) for x, y in entity.get_points("xy")])
    if ring is None:
        return None
    return WindowBay(bay_id=bay_id, handle=str(entity.dxf.handle), length_mm=length, rect=ring)


def read_dxf(path: Path, params: Params) -> DxfInput:
    """Читает DXF; нечитаемый файл — ошибка входа."""
    try:
        doc = readfile(str(path))
    except (OSError, DXFError) as exc:
        raise WallsError("dxf_unreadable", f"DXF не читается: {exc}") from exc
    if int(doc.header.get("$INSUNITS", 4)) not in (0, 4):
        raise WallsError("dxf_units", "единицы DXF не миллиметры ($INSUNITS)")
    masonry = set(params.texts("layers_masonry"))
    monolith = set(params.texts("layers_monolith"))
    doors_layers = set(params.texts("layers_doors"))
    stroke_layers = set(params.texts("layers_masonry_hatch_strokes"))
    ai_layers = set(params.texts("layers_masonry_ai"))
    hint_layers = set(params.texts("layers_masonry_hint"))
    insulation_layers = set(params.texts("layers_insulation")) - masonry - monolith
    insulation_ai_layers = set(params.texts("layers_insulation_ai")) & insulation_layers
    glazing_layers = set(params.texts("layers_glazing")) - masonry - monolith
    arc_tol = params.num("arc_tolerance_mm")
    out = DxfInput(dxf_sha256=file_sha256(path))
    parts: dict[str, dict[str, list[BaseGeometry]]] = {"masonry": {}, "monolith": {}}
    insulation_parts: list[BaseGeometry] = []
    insulation_ai_parts: list[BaseGeometry] = []
    glazing_parts: list[BaseGeometry] = []
    qa_rings: list[Polygon] = []
    for entity in doc.modelspace():
        layer = str(entity.dxf.layer)
        if layer == QA_MONOLITH_LAYER:
            if isinstance(entity, LWPolyline) and entity.closed:
                ring = _ring([(float(x), float(y)) for x, y in entity.get_points("xy")])
                if ring is not None:
                    qa_rings.append(ring)
            continue
        if isinstance(entity, Hatch) and layer in insulation_layers:
            geom = _hatch_geometry(entity, arc_tol)
            if not geom.is_empty:
                if layer in insulation_ai_layers:
                    insulation_ai_parts.append(geom)
                else:
                    insulation_parts.append(geom)
        elif isinstance(entity, Hatch) and layer in glazing_layers:
            geom = _hatch_geometry(entity, arc_tol)
            if not geom.is_empty:
                glazing_parts.append(geom)
        elif isinstance(entity, Hatch) and (layer in masonry or layer in monolith):
            geom = _hatch_geometry(entity, arc_tol)
            if not geom.is_empty:
                bucket = parts["masonry" if layer in masonry else "monolith"]
                bucket.setdefault(layer, []).append(geom)
        elif isinstance(entity, Insert) and layer in doors_layers:
            door = _door(entity)
            if door is not None:
                out.doors.append(door)
        elif isinstance(entity, LWPolyline) and layer in WINDOW_LAYERS:
            bay = _window_bay(entity)
            if bay is not None:
                out.windows.append(bay)
        elif isinstance(entity, LWPolyline) and layer in stroke_layers:
            points = [(float(q[0]), float(q[1])) for q in entity.get_points("xy")]
            if len(points) >= 2 and points[0] != points[-1]:
                out.hatch_strokes.append((points[0], points[-1]))
    for layer in sorted(parts["masonry"]):
        out.masonry_layers[layer] = shapely.union_all(parts["masonry"][layer])
    for layer in sorted(parts["monolith"]):
        out.monolith_layers[layer] = shapely.union_all(parts["monolith"][layer])
    ai_parts = [g for layer, g in out.masonry_layers.items() if layer in ai_layers]
    if ai_parts:
        out.masonry_ai = shapely.union_all(ai_parts)
    hint_parts = [g for layer, g in out.masonry_layers.items() if layer in hint_layers]
    if hint_parts:
        out.masonry_hint = shapely.union_all(hint_parts)
    if insulation_parts:
        out.insulation = shapely.union_all(insulation_parts)
    if insulation_ai_parts:
        out.insulation_ai = shapely.union_all(insulation_ai_parts)
    if glazing_parts:
        out.glazing = shapely.union_all(glazing_parts)
    if qa_rings:
        out.qa_monolith = even_odd(qa_rings)
    out.doors.sort(key=lambda d: (d.handle, d.block_name))
    out.windows.sort(key=lambda w: (w.bay_id, w.handle))
    return out
