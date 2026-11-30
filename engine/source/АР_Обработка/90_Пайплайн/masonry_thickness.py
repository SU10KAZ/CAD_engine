"""Masonry candidates split by local wall thickness (morphological opening, millimetres).

Merged masonry polygons rarely have one width, so the thickness is taken locally:
open(P, r) = P.buffer(-r).buffer(r) with mitre joins keeps right angles. Everything that survives
an opening with radius r is at least 2*r wide.

    80            P - open(P, 45)               width < 90 mm
    100           open(P, 45) - open(P, 75)     90..150 mm
    200           open(P, 75) - open(P, 125)    150..250 mm
    undetermined  open(P, 125)                  >= 250 mm

The result is a candidate for review, not a measurement. Axis length is area / nominal thickness
(not computed for the undetermined class).
"""
from __future__ import annotations
import math
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

# All thresholds live here.
OPEN_RADII_MM = (45.0, 75.0, 125.0)
SLIVER_MIN_AREA_MM2 = 5000.0      # 0.005 m2
SLIVER_MIN_WIDTH_MM = 20.0
NEIGHBOUR_TOLERANCE_MM = 1e-3
NEIGHBOUR_FALLBACK_DISTANCE_MM = 1.0
AREA_TOLERANCE = 0.005            # 0.5 %

CLASSES = ('80', '100', '200', 'undetermined')
NOMINAL_THICKNESS_MM = {'80': 80, '100': 100, '200': 200}
# class -> (title, rgb, DXF layer, ACI)
CLASS_STYLES = {
    '80': ('Кладка и перегородки 80 мм: кандидат', (235, 190, 0), '01_КЛАДКА_80', 2),
    '100': ('Кладка и перегородки 100 мм: кандидат', (35, 150, 65), '01_КЛАДКА_100', 3),
    '200': ('Кладка 200 мм: кандидат', (30, 90, 200), '01_КЛАДКА_200', 5),
    'undetermined': ('Кладка: толщина не определена (250 мм и более)', (120, 120, 120),
                     '01_КЛАДКА_ТОЛЩИНА_НЕ_ОПРЕДЕЛЕНА', 8),
}
HATCH_STROKES_STYLE = ('Кладка: исходные штрихи', (35, 150, 65), 'AUX_КЛАДКА_ШТРИХОВКА', 3)
# Masonry that the operator's hatch class alone let in (the ordinary thresholds refused it): its part outside the other masonry.
AI_CLASS_STYLE = ('Кладка по классу подписи штриховки (подсказка): кандидат', (190, 60, 170), '01_КЛАДКА_ПО_КЛАССУ_ИИ', 6)
# Walls the operator's missing_wall hint built from parallel source lines (no hatch, nominal 80/100/200 +-12 mm): their part outside the
# other masonry goes to its own layer, never to the thickness layers (the thickness of such a strip is not confirmed by a legend).
HINT_WALL_STYLE = ('Кладка по подсказке правщика (пары линий без штриховки): кандидат', (230, 120, 40), '01_КЛАДКА_ПО_ПОДСКАЗКЕ', 30)
# Glazing the operator's hatch class `glazing` took: its own layer, never masonry; the consumer takes it into the slab contour.
GLAZING_CLASS_STYLE = ('Остекление по классу подписи штриховки (подсказка): кандидат', (0, 170, 200), '04_ОСТЕКЛЕНИЕ_ПО_КЛАССУ_ИИ', 4)
# Insulation the operator's hatch class `insulation` took (the engine's own insulation stays on 05_УТЕПЛИТЕЛЬ): its own layer, so the
# consumer can tell a hatch signature named by the operator class from the engine's own recognition (a masonry hatch may be named so).
INSULATION_CLASS_STYLE = ('Утеплитель по классу подписи штриховки (подсказка): кандидат', (200, 150, 20), '05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ', 42)
AI_CLASS_MIN_AREA_MM2 = 100.0     # smaller leftovers of the difference are not written
AI_CLASS_JOIN_PT = .01            # the other masonry is grown by this much before the difference: a seam is not an own part

# Material layers of the DXF stay as they are; helper geometry gets the AUX_ prefix.
AUX_LAYER_RENAMES = {
    '01_КОНТУРЫ_СТЕН': 'AUX_КОНТУРЫ_СТЕН',
    '07_C112_КАРКАСНАЯ_ЗОНА_50': 'AUX_C112_КАРКАСНАЯ_ЗОНА_50',
    '07_C112_ОБШИВКИ_ГКЛВ': 'AUX_C112_ОБШИВКИ_ГКЛВ',
    '06_ШТУКАТУРКА_20_СУЩЕСТВУЮЩАЯ': 'AUX_ШТУКАТУРКА_20_СУЩЕСТВУЮЩАЯ',
    '08_ЛАМЕЛИ_ТЕХНИШ': 'AUX_ЛАМЕЛИ_ТЕХНИШ',
    '04_ОБЛИЦОВКА_ФАСАДА': 'AUX_ОБЛИЦОВКА_ФАСАДА',
    '04_ПРОФИЛИ_ФАСАДА': 'AUX_ПРОФИЛИ_ФАСАДА',
    '04_ПОДСИСТЕМА_КАНДИДАТЫ': 'AUX_ПОДСИСТЕМА_ФАСАДА_КАНДИДАТЫ',
    '04_ПОДСИСТЕМА_ОБЛИЦОВКИ_КАНДИДАТЫ': 'AUX_ПОДСИСТЕМА_ФАСАДА_КАНДИДАТЫ',
}


def cad_layer_name(layer):
    return AUX_LAYER_RENAMES.get(layer, layer)


def _parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    return [part for part in getattr(geometry, 'geoms', []) if part.geom_type == 'Polygon' and part.area > 1e-9]


def opening(geometry, radius):
    """Morphological opening; mitre joins keep right angles of walls."""
    eroded = geometry.buffer(-radius, join_style='mitre')
    if eroded.is_empty:
        return eroded
    return eroded.buffer(radius, join_style='mitre')


def _areal(geometry):
    """Keep the areal part only: an intersection of two polygons may be a GeometryCollection with lines."""
    if geometry.geom_type in ('Polygon', 'MultiPolygon'):
        return geometry
    parts = _parts(geometry)
    return unary_union(parts) if parts else Polygon()


def _is_sliver(piece):
    return piece.area < SLIVER_MIN_AREA_MM2 or opening(piece, SLIVER_MIN_WIDTH_MM / 2).is_empty


def _shared_length(sliver, other):
    return other.boundary.intersection(sliver.buffer(NEIGHBOUR_TOLERANCE_MM)).length


def _attach_slivers(pieces):
    """pieces: list of [class, polygon]. Slivers join the class of the neighbour with the longest shared border."""
    flags = [_is_sliver(polygon) for _, polygon in pieces]
    resolved = [not flag for flag in flags]
    if all(flags) or not any(flags):
        return pieces
    tree = STRtree([polygon for _, polygon in pieces])
    pending = sorted((i for i, flag in enumerate(flags) if flag), key=lambda i: -pieces[i][1].area)
    while pending:
        progress, rest = False, []
        for i in pending:
            sliver = pieces[i][1]
            near = [int(j) for j in tree.query(sliver, predicate='dwithin', distance=NEIGHBOUR_TOLERANCE_MM)
                    if int(j) != i and resolved[int(j)]]
            best, best_length = None, 0.0
            for j in near:
                length = _shared_length(sliver, pieces[j][1])
                if length > best_length:
                    best, best_length = j, length
            if best is None:
                rest.append(i)
                continue
            pieces[i][0] = pieces[best][0]
            resolved[i] = True
            progress = True
        if not progress:
            for i in rest:
                sliver = pieces[i][1]
                candidates = [(sliver.distance(pieces[j][1]), j) for j in range(len(pieces)) if resolved[j]]
                if candidates:
                    distance, j = min(candidates)
                    if distance <= NEIGHBOUR_FALLBACK_DISTANCE_MM:
                        pieces[i][0] = pieces[j][0]
            break
        pending = rest
    return pieces


def split_polygon(polygon):
    """One masonry polygon -> {class: [Polygon]} with the classes exactly partitioning the polygon."""
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    first, second, third = OPEN_RADII_MM
    o1 = opening(polygon, first)
    o2 = _areal(opening(polygon, second).intersection(o1))
    o3 = _areal(opening(polygon, third).intersection(o2))
    geometry = {'80': polygon.difference(o1), '100': o1.difference(o2),
                '200': o2.difference(o3), 'undetermined': o3}
    pieces = [[name, part] for name in CLASSES for part in _parts(geometry[name])]
    pieces = _attach_slivers(pieces)
    result = {name: [] for name in CLASSES}
    for name in CLASSES:
        merged = unary_union([part for owner, part in pieces if owner == name])
        result[name] = _parts(merged)
    return result


def split_masonry(polygons):
    """polygons in millimetres -> (by_class, source_area_mm2)."""
    by_class = {name: [] for name in CLASSES}
    source_area = 0.0
    for polygon in polygons:
        if polygon.is_empty:
            continue
        source_area += polygon.area
        for name, parts in split_polygon(polygon).items():
            by_class[name].extend(parts)
    return by_class, source_area


def thickness_report(by_class, source_area_mm2):
    """Block for Контроль_CAD.json: a candidate, not a measurement."""
    classes = {}
    total = 0.0
    for name in CLASSES:
        area = sum(part.area for part in by_class[name])
        total += area
        nominal = NOMINAL_THICKNESS_MM.get(name)
        classes[name] = {
            'polygons': len(by_class[name]),
            'area_m2': round(area / 1e6, 4),
            'nominal_thickness_mm': nominal,
            'axis_length_m': round(area / nominal / 1000.0, 3) if nominal else None,
            'layer': CLASS_STYLES[name][2]}
    deviation = abs(total - source_area_mm2) / source_area_mm2 if source_area_mm2 > 0 else (0.0 if total == 0 else math.inf)
    ok = deviation <= AREA_TOLERANCE
    return {
        'status': 'candidate; not a measurement',
        'method': 'morphological opening of merged masonry polygons, mitre joins',
        'open_radii_mm': list(OPEN_RADII_MM),
        'sliver_min_area_mm2': SLIVER_MIN_AREA_MM2,
        'sliver_min_width_mm': SLIVER_MIN_WIDTH_MM,
        'classes': classes,
        'area_check': {
            'status': 'passed' if ok else 'failed',
            'source_area_m2': round(source_area_mm2 / 1e6, 4),
            'classes_area_m2': round(total / 1e6, 4),
            'deviation': round(deviation, 6) if math.isfinite(deviation) else None,
            'tolerance': AREA_TOLERANCE}}
