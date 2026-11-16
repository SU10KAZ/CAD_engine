"""Operator style profile from clicked samples on a sheet (ADR-0049, steps 3, 4, 6, 7).

Input  cad_engine.style_samples.v1: normalized clicks (displayed page, top-left origin) with a class.
Output cad_engine.style_profile.v1 (passes material_profiles.validate_operator_profile) and
cad_engine.style_preview.v1: what the profile finds on the whole sheet, rejected samples, warnings, field sources.

Vector data only (page.get_drawings()): no model, no OCR, no raster, no scale detection. Areas in m2 exist only when
the input carries mm_per_pt.

    python style_samples.py --pdf sheet.pdf --samples samples.json --out out_dir [--base-profile style_profile.json]

Exit codes: 0 profile written; 1 bad input; 2 no sample produced a signature (only preview.json is written).
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import sys
from pathlib import Path
import pymupdf as fitz
import material_profiles as mp

SAMPLES_SCHEMA = 'cad_engine.style_samples.v1'
PREVIEW_SCHEMA = 'cad_engine.style_preview.v1'
CLASSES = ('monolith', 'shaft', 'masonry', 'door', 'insulation', 'dimension_tick')
UNSUPPORTED_CLASSES = ('insulation', 'dimension_tick')

# Search radius around a click, PDF points (about 2 mm on paper): a human click is not pixel-exact, but the
# radius must stay smaller than the gap between neighbouring hatch lines and door arcs.
SAMPLE_RADIUS_PT = 6.0
# Gray means max-min of colour components below this (same limit as the audit of ADR-0049).
GRAY_SPREAD_MAX = .012
# White underlays (>= this) are not a monolith/shaft candidate and are skipped when looking for the topmost fill.
WHITE_MIN = .98
# Engine tolerance of gray matching (pipeline.isgray); the same value is used for the preview.
GRAY_TOLERANCE = .018
# Hatch segment: a short straight line; a hatch is >= MASONRY_MIN_LINES parallel ones with the same colour and pen.
MASONRY_MAX_SEGMENT_PT = 60.0
MASONRY_MIN_LINES = 3
PARALLEL_TOLERANCE_DEG = 3.0
# Door pen limit = largest sample pen + margin (pt): sample pens are exact, the margin covers neighbouring leaves of
# the same sheet drawn with the same pen after rounding of the export.
DOOR_PEN_MARGIN_PT = .05
# Above this pen the sheet is not drawn with fine door leaves: stitching flags are not derived, a warning is raised.
DOOR_PEN_STITCH_LIMIT_PT = .4
# Arc made of loose segments: short segments with total turning at least this many degrees.
ARC_SEGMENT_MAX_PT = 15.0
ARC_MIN_SEGMENTS = 5
ARC_MIN_TURN_DEG = 30.0
BEZIER_STEPS = 8
# Background fill: bounding box over this share of the page is not counted in unclassified_fill_share.
BACKGROUND_PAGE_SHARE = .5

METHOD = {
    'sample_radius_pt': SAMPLE_RADIUS_PT, 'gray_spread_max': GRAY_SPREAD_MAX, 'white_min': WHITE_MIN,
    'gray_tolerance': GRAY_TOLERANCE, 'masonry_max_segment_pt': MASONRY_MAX_SEGMENT_PT,
    'masonry_min_lines': MASONRY_MIN_LINES, 'parallel_tolerance_deg': PARALLEL_TOLERANCE_DEG,
    'door_pen_margin_pt': DOOR_PEN_MARGIN_PT,
    'door_pen_rule': 'max(sample pens) + door_pen_margin_pt, rounded to 3 digits',
    'door_pen_stitch_limit_pt': DOOR_PEN_STITCH_LIMIT_PT, 'door_black_strokes_only': True,
    'fill_pick': 'topmost non-white fill containing the click (paint order, nonzero or even-odd as drawn)',
    'area_method': 'abs(signed shoelace sum of the path subpaths) per fill, Bezier flattened in 8 steps; no union of overlaps',
    'unclassified_fill_share': 'area share of gray fills (not white, not background) outside monolith and shaft grays',
    'door_preview': 'strokes with curves and pen <= door_pen_max_width: candidates, not doors',
}


class Reject(Exception):
    def __init__(self, reason, detail=None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def validate_samples(data, page_count=None):
    """Check a style_samples object; ValueError with a Russian message."""
    if not isinstance(data, dict):
        raise ValueError('Образцы: нужен объект.')
    allowed = {'schema', 'page_index', 'profile_id', 'profile_version', 'title', 'mm_per_pt', 'samples'}
    extra = set(data) - allowed
    if extra:
        raise ValueError(f'Образцы: лишние поля: {", ".join(sorted(extra))}.')
    if data.get('schema') != SAMPLES_SCHEMA:
        raise ValueError(f'Образцы: schema должна быть {SAMPLES_SCHEMA}.')
    index = data.get('page_index')
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError('Образцы: page_index — целое число от 0.')
    if page_count is not None and index >= page_count:
        raise ValueError(f'Образцы: страницы {index} нет в PDF (страниц: {page_count}).')
    ident = data.get('profile_id')
    if not isinstance(ident, str) or not mp._OPERATOR_ID.fullmatch(ident):
        raise ValueError('Образцы: profile_id — строка 1..64 из символов A-Z, a-z, 0-9, точки, подчёркивания и дефиса.')
    version = data.get('profile_version')
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('Образцы: profile_version — целое число от 1.')
    if data.get('title') is not None and not isinstance(data['title'], str):
        raise ValueError('Образцы: title должен быть строкой.')
    scale = data.get('mm_per_pt')
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                              or not math.isfinite(scale) or scale <= 0):
        raise ValueError('Образцы: mm_per_pt — положительное число.')
    samples = data.get('samples')
    if not isinstance(samples, list) or not samples:
        raise ValueError('Образцы: samples — непустой список.')
    for number, sample in enumerate(samples):
        where = f'Образцы: образец {number}'
        if not isinstance(sample, dict) or not {'class', 'x', 'y'} <= set(sample) <= {'class', 'x', 'y', 'negative'}:
            raise ValueError(f'{where}: нужен объект с полями class, x, y и необязательным negative.')
        if sample['class'] not in CLASSES:
            raise ValueError(f'{where}: неизвестный класс {sample["class"]!r}.')
        for axis in ('x', 'y'):
            value = sample[axis]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f'{where}: {axis} — число от 0 до 1.')
        if not isinstance(sample.get('negative', False), bool):
            raise ValueError(f'{where}: negative должен быть булевым.')


def _gray_of(color):
    """Mean gray of a colour tuple, or None when it is not gray."""
    if not color:
        return None
    if max(color) - min(color) >= GRAY_SPREAD_MAX:
        return None
    return sum(color) / len(color)


def _dedupe(values):
    result = []
    for value in sorted(values):
        if not mp.is_gray_in((value,), result, GRAY_TOLERANCE):
            result.append(round(value, 3))
    return result


def _flatten_curve(p1, p2, p3, p4):
    points = []
    for step in range(1, BEZIER_STEPS + 1):
        t = step / BEZIER_STEPS
        u = 1 - t
        points.append((u**3 * p1.x + 3 * u * u * t * p2.x + 3 * u * t * t * p3.x + t**3 * p4.x,
                       u**3 * p1.y + 3 * u * u * t * p2.y + 3 * u * t * t * p3.y + t**3 * p4.y))
    return points


def _subpaths(items):
    """Subpaths (lists of (x, y), source space) of a drawing's items."""
    result = []
    current = []
    last = None
    for item in items:
        kind = item[0]
        if kind in ('re', 'qu'):
            if current:
                result.append(current)
                current = []
            last = None
            if kind == 're':
                r = item[1]
                result.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
            else:
                q = item[1]
                result.append([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)])
            continue
        start = item[1]
        if last is None or abs(last[0] - start.x) > 1e-6 or abs(last[1] - start.y) > 1e-6:
            if current:
                result.append(current)
            current = [(start.x, start.y)]
        if kind == 'l':
            current.append((item[2].x, item[2].y))
            last = (item[2].x, item[2].y)
        elif kind == 'c':
            current.extend(_flatten_curve(item[1], item[2], item[3], item[4]))
            last = (item[4].x, item[4].y)
    if current:
        result.append(current)
    return result


def _shoelace(points):
    count = len(points)
    return sum(points[i][0] * points[(i + 1) % count][1] - points[(i + 1) % count][0] * points[i][1]
               for i in range(count)) / 2


def _path_area(subpaths):
    return abs(sum(_shoelace(sub) for sub in subpaths if len(sub) >= 3))


def _contains(subpaths, x, y, even_odd):
    crossings = 0
    winding = 0
    for sub in subpaths:
        if len(sub) < 3:
            continue
        for i in range(len(sub)):
            (x0, y0), (x1, y1) = sub[i], sub[(i + 1) % len(sub)]
            if (y0 <= y) != (y1 <= y):
                at = x0 + (y - y0) / (y1 - y0) * (x1 - x0)
                if at > x:
                    crossings += 1
                    winding += 1 if y1 > y0 else -1
    return crossings % 2 == 1 if even_odd else winding != 0


def _distance_to_segment(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / length2))
    return math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))


def _angle(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180


def _parallel(a, b):
    diff = abs(a - b)
    return min(diff, 180 - diff) <= PARALLEL_TOLERANCE_DEG


def _is_black(color):
    return color is not None and max(color) < GRAY_TOLERANCE


class Sheet:
    """Drawings of one page in source space plus the single displayed-to-source conversion."""

    def __init__(self, page):
        self.width = page.rect.width
        self.height = page.rect.height
        self.to_source = ~page.rotation_matrix
        self.drawings = []
        for number, d in enumerate(page.get_drawings()):
            self.drawings.append({'id': number, 'type': d['type'], 'fill': d.get('fill'), 'color': d.get('color'),
                                  'width': d.get('width') or 0, 'items': d['items'], 'rect': d['rect'],
                                  'even_odd': bool(d.get('even_odd')), 'subpaths': None})

    def source_point(self, x, y):
        """Normalized displayed coordinates (top-left origin) to source (unrotated) PDF points; the only conversion."""
        point = fitz.Point(x * self.width, y * self.height) * self.to_source
        return point.x, point.y

    def subpaths(self, drawing):
        if drawing['subpaths'] is None:
            drawing['subpaths'] = _subpaths(drawing['items'])
        return drawing['subpaths']

    def fills(self):
        return [d for d in self.drawings if d['type'] in ('f', 'fs') and d['fill'] is not None]

    def strokes(self):
        return [d for d in self.drawings if d['type'] in ('s', 'fs') and d['color'] is not None]


def _sample_fill(sheet, x, y):
    topmost = None
    for d in sheet.fills():
        r = d['rect']
        if not (r.x0 - 1e-6 <= x <= r.x1 + 1e-6 and r.y0 - 1e-6 <= y <= r.y1 + 1e-6):
            continue
        if min(d['fill']) >= WHITE_MIN:
            continue
        if _contains(sheet.subpaths(d), x, y, d['even_odd']):
            topmost = d
    if topmost is None:
        raise Reject('no_fill_at_point')
    gray = _gray_of(topmost['fill'])
    if gray is None:
        raise Reject('color_fill_unsupported', {'fill': [round(c, 3) for c in topmost['fill']]})
    return {'gray': round(gray, 3), 'source_path': topmost['id']}


def _sample_hatch(sheet, x, y):
    groups = {}
    for d in sheet.strokes():
        for item in d['items']:
            if item[0] != 'l':
                continue
            a, b = (item[1].x, item[1].y), (item[2].x, item[2].y)
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if not 0 < length <= MASONRY_MAX_SEGMENT_PT:
                continue
            if _distance_to_segment(x, y, a, b) <= SAMPLE_RADIUS_PT:
                key = (tuple(round(c, 3) for c in d['color']), round(d['width'], 3))
                groups.setdefault(key, []).append(_angle(a, b))
    best = None
    for key, angles in groups.items():
        for angle in angles:
            same = sum(1 for other in angles if _parallel(angle, other))
            if same >= MASONRY_MIN_LINES and (best is None or same > best[0]):
                best = (same, key)
    if best is None:
        raise Reject('no_hatch_at_point')
    color, width = best[1]
    gray = _gray_of(color)
    if gray is None:
        raise Reject('color_hatch_unsupported', {'color': list(color)})
    return {'gray': round(gray, 3), 'pen': width, 'lines': best[0]}


def _turning(points):
    total = 0.0
    for i in range(1, len(points) - 1):
        a = math.atan2(points[i][1] - points[i - 1][1], points[i][0] - points[i - 1][0])
        b = math.atan2(points[i + 1][1] - points[i][1], points[i + 1][0] - points[i][0])
        total += abs((b - a + math.pi) % (2 * math.pi) - math.pi)
    return math.degrees(total)


def _sample_door(sheet, x, y):
    best = None
    for d in sheet.strokes():
        if not _is_black(d['color']):
            continue
        curves = [item for item in d['items'] if item[0] == 'c']
        if curves:
            distance = math.inf
            for item in curves:
                chain = [(item[1].x, item[1].y)] + _flatten_curve(*item[1:5])
                distance = min(distance, min(_distance_to_segment(x, y, chain[i], chain[i + 1])
                                             for i in range(len(chain) - 1)))
            kind = 'curve'
        else:
            lines = [item for item in d['items'] if item[0] == 'l']
            short = [item for item in lines if math.hypot(item[2].x - item[1].x, item[2].y - item[1].y) <= ARC_SEGMENT_MAX_PT]
            if len(short) < ARC_MIN_SEGMENTS or len(short) != len(lines):
                continue
            chain = [(short[0][1].x, short[0][1].y)] + [(item[2].x, item[2].y) for item in short]
            if _turning(chain) < ARC_MIN_TURN_DEG:
                continue
            distance = min(_distance_to_segment(x, y, (i[1].x, i[1].y), (i[2].x, i[2].y)) for i in short)
            kind = 'segments'
        if distance <= SAMPLE_RADIUS_PT and (best is None or distance < best[0]):
            best = (distance, kind, d)
    if best is None:
        raise Reject('no_arc_at_point')
    return {'pen': round(best[2]['width'], 3), 'arc': best[1], 'source_path': best[2]['id']}


EXTRACTORS = {'monolith': _sample_fill, 'shaft': _sample_fill, 'masonry': _sample_hatch, 'door': _sample_door}


def _warning(code, message, **extra):
    return {'code': code, 'message': message, **extra}


def _preview_fills(sheet, grays, exclude, scale):
    count = 0
    area = 0.0
    for d in sheet.fills():
        if not mp.is_gray_in(d['fill'], grays, GRAY_TOLERANCE):
            continue
        if exclude and mp.is_gray_in(d['fill'], exclude, GRAY_TOLERANCE):
            continue
        count += 1
        area += _path_area(sheet.subpaths(d))
    return {'fills': count, 'area_pt2': round(area, 3),
            'area_m2': None if scale is None else round(area * scale * scale / 1e6, 4)}


def _unclassified_share(sheet, profile):
    page_area = sheet.width * sheet.height
    total = 0.0
    other = 0.0
    classified = list(profile['monolith_fill_gray']) + list(profile['shaft_fill_gray'])
    for d in sheet.fills():
        gray = _gray_of(d['fill'])
        if gray is None or gray >= WHITE_MIN:
            continue
        r = d['rect']
        if (r.x1 - r.x0) * (r.y1 - r.y0) > BACKGROUND_PAGE_SHARE * page_area:
            continue
        area = _path_area(sheet.subpaths(d))
        total += area
        if not mp.is_gray_in(d['fill'], classified, GRAY_TOLERANCE):
            other += area
    return None if total == 0 else round(other / total, 4)


def _preview(sheet, profile, scale):
    monolith = profile['monolith_fill_gray']
    shaft = profile['shaft_fill_gray']
    hatch = profile['masonry_hatch_gray']
    pen = profile['door_pen_max_width']
    classes = {
        'monolith': {'grays': monolith, **_preview_fills(sheet, monolith, None, scale)},
        'shaft': {'grays': shaft, **_preview_fills(sheet, shaft, monolith, scale)},
        'masonry': {'grays': hatch, 'hatch_segments': sum(
            1 for d in sheet.strokes() if mp.is_gray_in(d['color'], hatch, GRAY_TOLERANCE)
            for item in d['items'] if item[0] == 'l')},
        'door': {'pen_max_width': pen, 'candidates_not_doors': sum(
            1 for d in sheet.strokes()
            if _is_black(d['color']) and d['width'] <= pen and any(item[0] == 'c' for item in d['items'])),
            'note': 'candidate strokes with curves, not doors: the engine counts doors'},
    }
    return classes, _unclassified_share(sheet, profile)


def analyze(page, samples, base_profile=None):
    """(style_profile or None, preview) for one page; samples already validated."""
    sheet = Sheet(page)
    scale = samples.get('mm_per_pt')
    if base_profile is not None:
        base_body = mp.validate_operator_profile(base_profile)
        base_label = f'base:{base_profile["id"]}'
    else:
        base_body = mp.default_profile()
        base_label = f'base:{base_body["id"]}'
    accepted = {name: [] for name in EXTRACTORS}
    negatives = {name: [] for name in EXTRACTORS}
    rejected, unsupported, warnings = [], [], []
    for number, sample in enumerate(samples['samples']):
        record = {'index': number, **sample}
        name = sample['class']
        if name in UNSUPPORTED_CLASSES:
            unsupported.append({**record, 'reason': 'engine_has_no_field_v1'})
            continue
        x, y = sheet.source_point(sample['x'], sample['y'])
        try:
            signature = EXTRACTORS[name](sheet, x, y)
        except Reject as error:
            rejected.append({'sample': record, 'reason': error.reason,
                             **({'detail': error.detail} if error.detail else {})})
            continue
        (negatives if sample.get('negative') else accepted)[name].append(signature)

    gray_fields = (('monolith', 'monolith_fill_gray'), ('shaft', 'shaft_fill_gray'), ('masonry', 'masonry_hatch_gray'))
    fields = {}
    for name, field in gray_fields:
        if accepted[name]:
            fields[field] = _dedupe([s['gray'] for s in accepted[name]])
    if accepted['door']:
        pens = [s['pen'] for s in accepted['door']]
        fields['door_pen_max_width'] = round(max(pens) + DOOR_PEN_MARGIN_PT, 3)
        if max(pens) > DOOR_PEN_STITCH_LIMIT_PT or any(s['arc'] == 'segments' for s in accepted['door']):
            warnings.append(_warning(
                'door_stitch_unknown',
                'Перо больше 0,4 или дуга собрана из отрезков: door_stitch_segments и door_grid_tolerance '
                'оставлены как в основе, проверьте двери на листе.'))

    for name, field in gray_fields:
        for sig in negatives[name]:
            if mp.is_gray_in((sig['gray'],), fields.get(field, []), GRAY_TOLERANCE):
                warnings.append(_warning('conflict', f'Отрицательный образец класса {name} совпал по серому с положительным.',
                                         klass=name, gray=sig['gray']))
    if 'door_pen_max_width' in fields:
        for sig in negatives['door']:
            if sig['pen'] <= fields['door_pen_max_width']:
                warnings.append(_warning('conflict', 'Перо отрицательного образца двери не больше предела пера дверей.',
                                         klass='door', pen=sig['pen']))
    overlap = [g for g in fields.get('monolith_fill_gray', [])
               if mp.is_gray_in((g,), fields.get('shaft_fill_gray', []), GRAY_TOLERANCE)]
    if overlap:
        warnings.append(_warning('conflict', 'Серый монолита совпал с серым шахт.', klass='monolith/shaft', gray=overlap))

    preview = {'schema': PREVIEW_SCHEMA, 'page_index': samples['page_index'], 'mm_per_pt': scale, 'method': METHOD,
               'samples': {'accepted': {k: len(v) for k, v in accepted.items()},
                           'negative': {k: len(v) for k, v in negatives.items()}},
               'rejected_samples': rejected, 'unsupported_samples': unsupported, 'warnings': warnings,
               'classes': None, 'field_sources': None, 'unclassified_fill_share': None}
    if not fields:
        return None, preview

    body = {field: copy.deepcopy(base_body[field]) for field in mp.OPERATOR_FIELDS}
    body.update(fields)
    if samples.get('title') is not None:
        body['title'] = samples['title']
    style = {'schema': mp.STYLE_SCHEMA, 'id': samples['profile_id'], 'version': samples['profile_version'],
             'profile': body}
    internal = mp.validate_operator_profile(style)
    preview['field_sources'] = {field: 'samples' if field in fields else base_label for field in mp.OPERATOR_FIELDS}
    preview['classes'], preview['unclassified_fill_share'] = _preview(sheet, internal, scale)
    return style, preview


def run(pdf, samples, base_profile=None):
    with fitz.open(pdf) as document:
        validate_samples(samples, document.page_count)
        return analyze(document[samples['page_index']], samples, base_profile)


def _dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                    encoding='utf-8', newline='\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pdf', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--base-profile')
    args = parser.parse_args(argv)
    try:
        samples = json.loads(Path(args.samples).read_text(encoding='utf-8'))
        base = json.loads(Path(args.base_profile).read_text(encoding='utf-8')) if args.base_profile else None
        style, preview = run(args.pdf, samples, base)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Ошибка: {error}', file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _dump(out / 'preview.json', preview)
    if style is None:
        print('Ни один образец не дал подписи: профиль не записан, причины в preview.json.', file=sys.stderr)
        return 2
    _dump(out / 'style_profile.json', style)
    return 0


if __name__ == '__main__':
    sys.exit(main())
