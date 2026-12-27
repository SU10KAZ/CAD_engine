"""Уровни плиты листа (v1.15): знаки отметок плана -> участки плиты со своей отметкой.

На кровлях, кровлях стилобата и первых этажах на одном листе несколько уровней: основная кровля со
скатами к воронкам, ниши и выходы на кровлю на других отметках, помещения первого этажа на разных
отметках по рельефу. Отметки стоят знаками на плане (отдельный фрагмент текста «+2,350»,
«+182,265»). Скрипт ничего не измеряет: он раскладывает отметки документации по участкам плиты.

1. Знаки отметок — фрагменты текста страницы по `plan_mark_regex` внутри вида. Абсолютная отметка
   (в пределах `abs_mark_window_mm` от нуля штампа «0,000=180,450») переводится в относительную.
   Пара «+1,650 / 182,100» в одной точке — одна отметка. Положение — центр фрагмента в системе
   отображаемой страницы, в мм DXF — по кадру вида (`--frame`), как у осей в Quantor.
2. Участки двух видов.
   - Скат кровли (`facet`): на плане кровли и выхода на кровлю поверхность кровли выгружена белой
     заливкой PDF (элемент кровли Revit под штриховкой; в DXF вида её нет — там только стены).
     Заливка, нарисованная позже, закрывает раньше нарисованную (как на листе). Подложки надписей
     (заливка, которую почти целиком занимает текст) и фон больше `facet_max_view_share` вида
     скатами не считаются.
   - Участок между стенами (`face`): плита (контур минус отверстия) за вычетом стен, перемычек и
     скатов; стены разделяют уровни (помещения первого этажа).
   Знак внутри участка (или рядом, не дальше `level_construction_reach_mm`) относится к участку.
3. Скат — одна поверхность: её отметки — нижняя группа отметок ската (нижняя и верхняя точки
   уклона). Знаки заметно выше (`level_cluster_gap_mm`) — не поверхность: рядом с конструкцией —
   верх конструкции (`construction_tops`), иначе `above` (фундамент под оборудование, парапет).
4. Участок между стенами: знак выше нижней группы рядом с конструкцией — верх конструкции. Остальные
   отметки с разрывом не больше `level_cluster_gap_mm` — один уровень; несколько групп — участок
   делится по ячейкам Вороного знаков, ограниченным `level_mark_reach_mm`, остальное — группе с
   большинством знаков.
5. Участок без знаков — основной уровень листа: отметка заголовка, иначе уровень наибольшего
   участка со знаками (`base_source`). Участки расширяются под стены на `level_wall_margin_mm` и
   вместе покрывают плиту и скаты целиком; одинаковые уровни сливаются.

Отметка участка `mark_mm` — нижняя отметка его поверхности (как на чертеже: чистый пол или верх
кровли), `max_mm` — верхняя (уклон), `slab_top_mm` — `mark_mm` за вычетом конструкции пола или
кровельного пирога (допущение).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pymupdf
import shapely
from shapely import STRtree
from shapely.errors import GEOSException
from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_walls.constructions import Construction
from cad_walls.params import Params
from cad_walls.slab import SlabData, thinned

MITRE = "mitre"
# Сетка запасного пути наложения (мм): операции GEOS над почти совпадающими границами плиты, стен и
# участков падают с TopologyException («unable to assign free hole to a shell», АР1.1 стр. 58 ЖК
# Знаки, DXF движка 2026.11.16); на сетке наложение устойчиво. Миллиметр меньше любого допуска.
OVERLAY_GRID_MM = 1.0
SOURCE_MARKS = "marks"
SOURCE_BASE = "base"
USE_SURFACE = "surface"
USE_CONSTRUCTION = "construction"
USE_ABOVE = "above"
USE_OUTSIDE = "outside"
UNIT_FACET = "facet"
UNIT_FACE = "face"
# Две записи одной отметки (относительная и абсолютная) ближе этого — одна отметка, пт.
DUPLICATE_PT = 12.0
MAX_MARKS = 2000
# Белая заливка: все составляющие цвета не ниже этого.
WHITE = 0.97
# Подложка надписи: один фрагмент текста закрывает не меньше этой доли рамки заливки.
TEXT_MASK_SHARE = 0.5
# Точек на кривую Безье при спрямлении контура заливки.
BEZIER_STEPS = 8


@dataclass(frozen=True)
class Frame:
    """Кадр вида: x_mm = (x_pt - ox) * k, y_mm = (oy - y_pt) * k (система отображаемой страницы)."""

    ox: float
    oy: float
    k: float

    def to_mm(self, x_pt: float, y_pt: float) -> tuple[float, float]:
        return (x_pt - self.ox) * self.k, (self.oy - y_pt) * self.k


@dataclass(frozen=True)
class PlanMark:
    """Знак отметки плана: относительная отметка, мм; положение в пт отображаемой страницы."""

    text: str
    value_mm: int
    absolute: bool
    x_pt: float
    y_pt: float


@dataclass(frozen=True)
class _Placed:
    mark: PlanMark
    x: float
    y: float


@dataclass
class _Zone:
    geom: BaseGeometry
    low: int | None
    high: int | None
    source: str
    marks: int


def abs_zero_mm(text: str, p: Params) -> int | None:
    """Абсолютная отметка нуля по штампу «0,000=180,450»; нет — None."""
    m = re.search(p.text("abs_zero_regex"), text)
    if m is None:
        return None
    return int(m.group(1)) * 1000 + int(m.group(2).ljust(3, "0"))


def parse_mark(text: str, zero_mm: int | None, p: Params) -> tuple[int, bool] | None:
    """Знак отметки -> (относительная отметка мм, была ли абсолютной); не знак — None."""
    m = re.fullmatch(p.text("plan_mark_regex"), text.strip())
    if m is None:
        return None
    value = int(m.group(2)) * 1000 + int(m.group(3))
    negative = m.group(1) in ("-", "−", "–")
    if not negative and zero_mm is not None and abs(value - zero_mm) <= p.num("abs_mark_window_mm"):
        return value - zero_mm, True
    return (-value if negative else value), False


def _display(page: pymupdf.Page, x: float, y: float) -> tuple[float, float]:
    """Точка неповёрнутой страницы -> система отображаемой страницы (с учётом /Rotate)."""
    if not page.rotation:
        return x, y
    pt = pymupdf.Point(x, y) * page.rotation_matrix
    return pt.x, pt.y


def _in_zone(x: float, y: float, zone: tuple[float, float, float, float] | None) -> bool:
    return zone is None or (zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3])


def read_marks(
    page: pymupdf.Page, p: Params, view_zone: tuple[float, float, float, float] | None
) -> tuple[list[PlanMark], int | None]:
    """Знаки отметок страницы внутри вида и абсолютный нуль штампа."""
    zero = abs_zero_mm(str(page.get_text("text")), p)
    found: list[PlanMark] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = str(span.get("text", "")).strip()
                parsed = parse_mark(text, zero, p)
                if parsed is None:
                    continue
                x0, y0, x1, y1 = (float(v) for v in span["bbox"])
                x, y = _display(page, (x0 + x1) / 2, (y0 + y1) / 2)
                if _in_zone(x, y, view_zone):
                    found.append(PlanMark(text, parsed[0], parsed[1], x, y))
    out: list[PlanMark] = []
    for m in sorted(found, key=lambda m: (m.absolute, m.y_pt, m.x_pt)):
        if any(
            o.value_mm == m.value_mm
            and math.hypot(o.x_pt - m.x_pt, o.y_pt - m.y_pt) <= DUPLICATE_PT
            for o in out
        ):
            continue
        out.append(m)
    return out[:MAX_MARKS], zero


def _bezier(
    a: pymupdf.Point, b: pymupdf.Point, c: pymupdf.Point, d: pymupdf.Point
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(1, BEZIER_STEPS + 1):
        t = i / BEZIER_STEPS
        u = 1 - t
        out.append(
            (
                u**3 * a.x + 3 * u * u * t * b.x + 3 * u * t * t * c.x + t**3 * d.x,
                u**3 * a.y + 3 * u * u * t * b.y + 3 * u * t * t * c.y + t**3 * d.y,
            )
        )
    return out


def _path_rings(items: Sequence[Sequence[object]]) -> list[list[tuple[float, float]]]:
    """Кольца пути PDF (в пт неповёрнутой страницы): разрыв между элементами — новое кольцо."""
    rings: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []

    def start(x: float, y: float) -> None:
        nonlocal cur
        if cur and math.hypot(cur[-1][0] - x, cur[-1][1] - y) > 1e-3:
            rings.append(cur)
            cur = []
        if not cur:
            cur.append((x, y))

    def close() -> None:
        nonlocal cur
        if cur:
            rings.append(cur)
            cur = []

    for item in items:
        op, args = item[0], [a for a in item[1:] if isinstance(a, pymupdf.Point)]
        if op == "l" and len(args) == 2:
            start(args[0].x, args[0].y)
            cur.append((args[1].x, args[1].y))
        elif op == "c" and len(args) == 4:
            start(args[0].x, args[0].y)
            cur.extend(_bezier(args[0], args[1], args[2], args[3]))
        elif op == "re" and isinstance(item[1], pymupdf.Rect):
            r = item[1]
            close()
            rings.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
        elif op == "qu" and isinstance(item[1], pymupdf.Quad):
            q = item[1]
            close()
            rings.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
    if cur:
        rings.append(cur)
    return [r for r in rings if len(r) >= 3]


def _even_odd(rings: Sequence[Sequence[tuple[float, float]]]) -> BaseGeometry:
    geom: BaseGeometry = Polygon()
    for ring in rings:
        poly = shapely.make_valid(Polygon(ring))
        geom = geom.symmetric_difference(poly)
    return geom


def _min_width(geom: BaseGeometry) -> float:
    """Меньшая сторона описанного прямоугольника наименьшей площади."""
    rect = geom.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return 0.0
    xy = list(rect.exterior.coords)
    return min(math.dist(xy[i], xy[i + 1]) for i in range(len(xy) - 1))


def read_facets(
    page: pymupdf.Page, view_zone: tuple[float, float, float, float] | None, p: Params
) -> list[BaseGeometry]:
    """Скаты кровли: видимые части белых заливок вида, в пт отображаемой страницы.

    Порядок рисования сохраняется: заливка, нарисованная позже, вычитается из ранних.
    """
    if view_zone is not None:
        view_area = (view_zone[2] - view_zone[0]) * (view_zone[3] - view_zone[1])
    else:
        view_area = float(page.rect.width * page.rect.height)
    max_area = p.num("facet_max_view_share") * view_area
    min_area = p.num("facet_min_area_pt2")
    min_width = p.num("facet_min_width_pt")
    # Фрагменты текста, а не блоки: блок PyMuPDF склеивает далёкие подписи («19 … 19» через лист).
    text_boxes = [
        box(*_display(page, *span["bbox"][:2]), *_display(page, *span["bbox"][2:])).envelope
        for block in page.get_text("dict").get("blocks", [])
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if str(span.get("text", "")).strip()
    ]
    text_tree = STRtree(text_boxes)
    raw: list[BaseGeometry] = []
    for d in page.get_drawings():
        fill = d.get("fill")
        if not fill or min(fill) < WHITE or "f" not in str(d.get("type", "")):
            continue
        rect = d["rect"]
        if rect.width * rect.height < min_area or rect.width * rect.height > max_area:
            continue
        rings = [[_display(page, x, y) for x, y in r] for r in _path_rings(d["items"])]
        geom = _even_odd(rings)
        if geom.is_empty:
            continue
        c = geom.representative_point()
        if not _in_zone(c.x, c.y, view_zone):
            continue
        if _min_width(geom) < min_width:
            continue  # полоса заполнения стены или парапета, а не скат
        env = geom.envelope
        covered = max(
            (text_boxes[int(i)].intersection(env).area for i in text_tree.query(env)), default=0.0
        )
        if env.area > 0 and covered / env.area >= TEXT_MASK_SHARE:
            continue  # подложка надписи
        raw.append(geom)
    visible: list[BaseGeometry] = []
    for i, geom in enumerate(raw):
        later = [g for g in raw[i + 1 :] if g.intersects(geom)]
        part = _diff(geom, _union_all(later)) if later else geom
        if not part.is_empty and part.area >= min_area:
            visible.append(part)
    return visible


def _parts(geom: BaseGeometry) -> list[Polygon]:
    return [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty]


def _polygonal(geom: BaseGeometry) -> BaseGeometry:
    """Только площадные части геометрии: линии и точки (следы `make_valid`) отбрасываются."""
    found: list[Polygon] = []
    stack: list[BaseGeometry] = [geom]
    while stack:
        g = stack.pop()
        if isinstance(g, Polygon):
            if not g.is_empty:
                found.append(g)
        elif hasattr(g, "geoms"):
            stack.extend(g.geoms)
    return MultiPolygon(found) if found else Polygon()


def _on_grid(geom: BaseGeometry) -> BaseGeometry:
    """Геометрия, исправленная и привязанная к сетке `OVERLAY_GRID_MM` (только площадные части)."""
    fixed = _polygonal(shapely.make_valid(geom))
    return _polygonal(shapely.set_precision(fixed, OVERLAY_GRID_MM))


def _overlay(op: Callable[..., BaseGeometry], a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    """Наложение двух геометрий; сбой GEOS — повтор по исправленным входам на сетке."""
    try:
        return op(a, b)
    except GEOSException:
        return op(_on_grid(a), _on_grid(b), grid_size=OVERLAY_GRID_MM)


def _diff(a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    return _overlay(shapely.difference, a, b)


def _inter(a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    return _overlay(shapely.intersection, a, b)


def _union(a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    return _overlay(shapely.union, a, b)


def _union_all(geoms: Sequence[BaseGeometry]) -> BaseGeometry:
    """Объединение набора; сбой GEOS — повтор по исправленным входам на сетке."""
    try:
        return shapely.union_all(list(geoms))
    except GEOSException:
        return shapely.union_all([_on_grid(g) for g in geoms], grid_size=OVERLAY_GRID_MM)


def _clusters(values: Sequence[int], gap: float) -> list[list[int]]:
    """Группы отметок по возрастанию: соседние не дальше `gap` — одна поверхность."""
    out: list[list[int]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= gap:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def _split_face(
    face: BaseGeometry, marks: Sequence[_Placed], groups: list[list[int]], p: Params
) -> list[_Zone]:
    """Участок с несколькими уровнями: ячейки Вороного знаков в пределах досягаемости."""
    reach = p.num("level_mark_reach_mm")
    group_of = {v: i for i, g in enumerate(groups) for v in g}
    counts = [sum(1 for m in marks if group_of[m.mark.value_mm] == i) for i in range(len(groups))]
    dominant = max(range(len(groups)), key=lambda i: (counts[i], -groups[i][0]))
    points = MultiPoint([(m.x, m.y) for m in marks])
    cells = _parts(shapely.voronoi_polygons(points, extend_to=face.envelope.buffer(reach)))
    taken: list[list[BaseGeometry]] = [[] for _ in groups]
    for m in marks:
        here = Point(m.x, m.y)
        cell = next((c for c in cells if c.covers(here)), None)
        if cell is None:
            continue
        piece = _inter(_inter(cell, face), here.buffer(reach))
        taken[group_of[m.mark.value_mm]].append(piece)
    zones: list[_Zone] = []
    others: list[BaseGeometry] = []
    for i, group in enumerate(groups):
        if i == dominant or not taken[i]:
            continue
        geom = _union_all(taken[i])
        others.append(geom)
        zones.append(_Zone(geom, group[0], group[-1], SOURCE_MARKS, counts[i]))
    rest = _diff(face, _union_all(others)) if others else face
    g = groups[dominant]
    zones.append(_Zone(rest, g[0], g[-1], SOURCE_MARKS, counts[dominant]))
    return zones


def _ring(coords: Sequence[Sequence[float]]) -> list[list[int]]:
    pts = [[round(float(c[0])), round(float(c[1]))] for c in coords]
    return pts[:-1] if len(pts) > 1 and pts[0] == pts[-1] else pts


def missing(message: str, status: str = "missing") -> dict[str, object]:
    return {
        "status": status,
        "message": message,
        "abs_zero_mm": None,
        "base_mm": None,
        "base_source": None,
        "facets": 0,
        "marks": [],
        "zones": [],
        "construction_tops": [],
    }


def _facets_mm(facets_pt: Sequence[BaseGeometry], frame: Frame) -> list[BaseGeometry]:
    out: list[BaseGeometry] = []
    for g in facets_pt:
        moved = shapely.transform(g, lambda xy: (xy - (frame.ox, frame.oy)) * (frame.k, -frame.k))
        if not moved.is_empty:
            out.append(shapely.make_valid(moved))
    return out


def build_levels(
    slab: SlabData,
    cons: Sequence[Construction],
    lintels: Sequence[Polygon],
    marks: Sequence[PlanMark],
    facets_pt: Sequence[BaseGeometry],
    zero_mm: int | None,
    frame: Frame | None,
    title_mm: int | None,
    finish_mm: int,
    p: Params,
) -> dict[str, object]:
    """Блок `levels` walls.json (см. описание модуля)."""
    if frame is None:
        out = missing("кадр вида не передан: знаки отметок не привязаны к плите", "title_only")
        out["base_mm"], out["base_source"] = title_mm, "title" if title_mm is not None else None
        return out
    facets = _facets_mm(facets_pt, frame)
    facet_union = _union_all(facets) if facets else Polygon()
    if slab.shell is not None:
        holes = [*slab.holes, *slab.lintel_holes]
        footprint = slab.footprint
        slab_area = _diff(footprint, _union_all(holes)) if holes else footprint
    else:
        slab_area = Polygon()
    area = _union(slab_area, facet_union)
    if area.is_empty:
        return missing("нет ни контура плиты, ни скатов кровли: уровни не определены")
    walls = _union_all([c.polygon for c in cons] + list(lintels))
    min_area = p.num("level_face_min_area_mm2")
    faces = [f for f in _parts(_diff(_diff(slab_area, walls), facet_union)) if f.area >= min_area]
    units: list[tuple[str, BaseGeometry]] = [(UNIT_FACET, f) for f in facets]
    units += [(UNIT_FACE, f) for f in faces]
    unit_tree = STRtree([u[1] for u in units])
    con_tree = STRtree([c.polygon for c in cons])
    reach_c = p.num("level_construction_reach_mm")
    gap = p.num("level_cluster_gap_mm")

    placed = [_Placed(m, *frame.to_mm(m.x_pt, m.y_pt)) for m in marks]
    by_unit: dict[int, list[int]] = {}
    use: dict[int, str] = {}
    for idx, m in enumerate(placed):
        here = Point(m.x, m.y)
        hit = sorted(int(i) for i in unit_tree.query(here, predicate="covered_by"))
        if not hit and units:
            near = int(unit_tree.nearest(here))
            if units[near][1].distance(here) <= reach_c:
                hit = [near]
        if not hit:
            use[idx] = USE_OUTSIDE
            continue
        by_unit.setdefault(hit[0], []).append(idx)
        use[idx] = USE_SURFACE

    def near_construction(idx: int) -> str | None:
        if not cons:
            return None
        here = Point(placed[idx].x, placed[idx].y)
        ci = int(con_tree.nearest(here))
        return cons[ci].id if cons[ci].polygon.distance(here) <= reach_c else None

    tops: dict[str, list[int]] = {}
    zones: list[_Zone] = []
    marked: set[int] = set()
    for ui, idxs in by_unit.items():
        kind, geom = units[ui]
        values = [placed[i].mark.value_mm for i in idxs]
        low_group = _clusters(values, gap)[0]
        surface: list[int] = []
        for i in idxs:
            v = placed[i].mark.value_mm
            if v - low_group[-1] <= gap:
                surface.append(i)
                continue
            cid = near_construction(i)
            if cid is not None:
                tops.setdefault(cid, []).append(v)
                use[i] = USE_CONSTRUCTION
            elif kind == UNIT_FACET:
                use[i] = USE_ABOVE
            else:
                surface.append(i)
        if not surface:
            continue
        marked.add(ui)
        sv = [placed[i].mark.value_mm for i in surface]
        groups = _clusters(sv, gap)
        if kind == UNIT_FACET or len(groups) == 1:
            zones.append(_Zone(geom, min(sv), max(sv), SOURCE_MARKS, len(surface)))
        else:
            zones.extend(_split_face(geom, [placed[i] for i in surface], groups, p))

    base: int | None
    base_source: str | None
    if title_mm is not None:
        base, base_source = title_mm, "title"
    elif zones:
        dominant = max(zones, key=lambda z: z.geom.area)
        base, base_source = dominant.low, "marks"
    else:
        base, base_source = None, None
    for ui, (_kind, geom) in enumerate(units):
        if ui not in marked:
            zones.append(_Zone(geom, base, base, SOURCE_BASE, 0))

    margin = p.num("level_wall_margin_mm")
    order = sorted(zones, key=lambda z: (z.low is None, -(z.low or 0)))
    covered: BaseGeometry = Polygon()
    tiles: list[_Zone] = []
    for z in order:
        reach = thinned(z.geom, p).buffer(margin, join_style=MITRE)
        piece = _diff(_inter(reach, area), covered)
        if piece.is_empty:
            continue
        covered = _union(covered, piece)
        tiles.append(_Zone(piece, z.low, z.high, z.source, z.marks))
    rest = _diff(area, covered)
    if not rest.is_empty and rest.area >= min_area:
        tiles.append(_Zone(rest, base, base, SOURCE_BASE, 0))

    merged: dict[tuple[int | None, int | None, str], _Zone] = {}
    for t in tiles:
        key = (t.low, t.high, t.source)
        prev = merged.get(key)
        merged[key] = (
            t
            if prev is None
            else _Zone(_union(prev.geom, t.geom), t.low, t.high, t.source, prev.marks + t.marks)
        )
    tol = p.num("level_simplify_mm")
    rows: list[dict[str, object]] = []
    for z in sorted(merged.values(), key=lambda z: -z.geom.area):
        for poly in _parts(z.geom.simplify(tol, preserve_topology=True)):
            if poly.area < min_area:
                continue
            rows.append(
                {
                    "shell": _ring(poly.exterior.coords),
                    "holes": [_ring(r.coords) for r in poly.interiors],
                    "mark_mm": z.low,
                    "max_mm": z.high,
                    "slab_top_mm": None if z.low is None else z.low - finish_mm,
                    "source": z.source,
                    "marks": z.marks,
                    "area_mm2": round(poly.area),
                }
            )
    rows = rows[: p.count("level_max_zones")]
    status = "found" if any(r["source"] == SOURCE_MARKS for r in rows) else "title_only"
    message = None if status == "found" else "знаков отметок на плите нет: уровень по заголовку"
    return {
        "status": status,
        "message": message,
        "abs_zero_mm": zero_mm,
        "base_mm": base,
        "base_source": base_source,
        "facets": len(facets),
        "marks": [
            {
                "text": m.mark.text,
                "value_mm": m.mark.value_mm,
                "absolute": m.mark.absolute,
                "x": round(m.x),
                "y": round(m.y),
                "use": use[i],
            }
            for i, m in enumerate(placed)
        ],
        "zones": rows,
        "construction_tops": [
            {"id": cid, "top_mm": max(values), "marks": len(values)}
            for cid, values in sorted(tops.items())
        ],
    }
