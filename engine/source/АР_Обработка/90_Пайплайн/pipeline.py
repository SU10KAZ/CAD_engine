"""Local, restartable PDF -> sheet register -> candidate CAD layers.

This first release deliberately cannot approve quantities. All semantic layers
are candidates. Source hashes, path IDs and dimension associations are retained.
"""
from __future__ import annotations

import argparse
import collections
from collections import deque
import csv
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / '_work' / '.deps'))
import pymupdf as fitz
import ezdxf
from ezdxf.path import Path as CadPath, to_hatches
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Polygon, box as geometry_box

VERSION = '0.2.2-pilot'
SOURCE_NAME = 'input.pdf'
SOURCE_UNC = ''
REGISTER = ROOT / '01_Реестр' / 'Реестр.json'
LAYER_RULE_VERSION = 'candidate-geometric-rules-1'
LAYERS = {
    'walls': ('01_СТЕНЫ_КАНДИДАТЫ', 7),
    'columns': ('02_МОНОЛИТ_КАНДИДАТЫ', 6),
    'doors': ('03_ДВЕРИ_КАНДИДАТЫ', 1),
    'windows': ('04_ОКНА_КАНДИДАТЫ', 4),
    'equipment': ('06_ОБОРУДОВАНИЕ_КАНДИДАТЫ', 5),
    'hatches': ('10_ШТРИХОВКИ', 8),
    'text': ('11_ТЕКСТ_И_МАРКИ', 2),
    'dimensions': ('13_РАЗМЕРЫ_КАНДИДАТЫ', 3),
    'axes': ('14_ОСИ_КАНДИДАТЫ', 6),
    'masks': ('20_БЕЛЫЕ_МАСКИ', 7),
    'auxiliary': ('90_ВСПОМОГАТЕЛЬНОЕ', 8),
    'unknown': ('99_ТРЕБУЕТ_РАЗБОРА', 30),
}


def atomic_text(path,text,attempts=50):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text,encoding='utf-8')
    for attempt in range(attempts):
        try:temp.replace(path);return
        except PermissionError:
            if attempt+1==attempts:raise
            time.sleep(.05)


def write_json(path, data):
    atomic_text(path,json.dumps(data,ensure_ascii=False,indent=2))


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def source():
    return ROOT / '00_Исходники' / SOURCE_NAME


def clean(text):
    return re.sub(r'\s+', ' ', text).strip()


def title_of(record):
    return next((clean(b['text']) for b in record['blocks'] if 'План ' in b['text']), f"Страница {record['pdf_page']}")


def classify_sheet(page_number, title):
    if page_number <= 48:
        return 'text'
    low = title.lower()
    if 'план' in low:
        if 'кровл' in low:
            return 'roof_plan'
        if 'тех.' in low or 'технич' in low:
            return 'technical_plan'
        return 'floor_plan'
    if 'фасад' in low and 'разрез' in low:
        return 'mixed_reference'
    if 'фасад' in low:
        return 'elevation'
    if 'разрез' in low:
        return 'section'
    return 'notes'


def group_of(page_number, title):
    if 'автостоянк' in title.lower():
        return '01_Подземная_автостоянка'
    if 'стилобат' in title.lower() or 'Секции 1-6' in title:
        return '02_Стилобат_Секции_1-6'
    if 'Корпус 14' in title:
        return '03_Корпус_14'
    match = re.search(r'Корпус\s+(\d+)', title)
    if match:
        return {'8': '04_Корпус_08_Секции_1-2', '9': '05_Корпус_09_Секция_3',
                '6': '06_Корпус_06_Секции_4-5'}.get(match.group(1), f'Корпус_{match.group(1)}')
    if re.search(r'Секци[ия]\s*6\b', title) or 'Секции 6' in title:
        return '07_Секция_6'
    if '1-2' in title:
        return '04_Корпус_08_Секции_1-2'
    return '00_Общее'


def levels_of(title):
    match = re.search(r'План\s+(?:типовых\s+)?(?:этажей\s+)?(-?\d+(?:\s*,\s*\d+)*)\s*(?:этажа|этажей|на отм)', title, re.I)
    if match:
        return [int(n) for n in re.findall(r'-?\d+', match.group(1))]
    if 'антресоли' in title:
        return [1]
    return []


def sheet_number(page, record):
    spans = [span for block in page.get_text('dict')['blocks'] for line in block.get('lines', []) for span in line['spans']]
    for span in spans:
        if span['text'].strip() != 'Лист':
            continue
        label = fitz.Rect(span['bbox']) * page.rotation_matrix
        if label.x0 < .83 * page.rect.width or label.y0 < .8 * page.rect.height:
            continue
        choices = []
        for candidate in spans:
            text = candidate['text'].strip()
            if re.fullmatch(r'\d{1,3}(?:[.,]\d{1,3})?', text):
                rect = fitz.Rect(candidate['bbox']) * page.rotation_matrix
                dx = abs((rect.x0 + rect.x1 - label.x0 - label.x1) / 2)
                dy = rect.y0 - label.y1
                if dx < 24 and -2 <= dy <= 32:
                    choices.append((dx * 3 + abs(dy - 7), text))
        if choices:
            return min(choices)[1]
    match = re.search(r'0,000\s*=\s*180,450\s*(\d{1,3})\b', record['text'])
    return match.group(1) if match else None


def prepare(input_path):
    input_path = Path(input_path).resolve()
    inventory = json.loads((ROOT / '01_Реестр' / 'inventory_raw.json').read_text(encoding='utf-8'))
    for name in ['00_Исходники', '02_Планы', '03_Опорные_листы', '04_Контроль', '05_Расчеты']:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    expected_hash = digest(input_path)
    if not source().exists():
        shutil.copy2(input_path, source())
    if digest(source()) != expected_hash:
        raise RuntimeError('Source copy differs from supplied input; refusing to mix revisions')
    doc = fitz.open(source())
    if len(inventory) != len(doc):
        raise RuntimeError('Inventory page count mismatch')
    write_json(ROOT / '00_Исходники' / 'Происхождение.json', {
        'requested_source': SOURCE_UNC, 'actual_read_source': str(input_path),
        'source_sha256': expected_hash, 'bytes': source().stat().st_size, 'pages': len(doc),
        'network_copy_identity': 'not_verified_network_path_unavailable',
        'pipeline_version': VERSION, 'pymupdf_version': fitz.VersionBind,
    })
    previous = {r['pdf_page']: r for r in json.loads(REGISTER.read_text(encoding='utf-8'))} if REGISTER.exists() else {}
    records = []
    for raw in inventory:
        number = raw['pdf_page']
        title = title_of(raw) if number >= 49 else f'Текстовая часть, страница {number}'
        kind = classify_sheet(number, title)
        record = dict(pdf_page=number, printed_sheet=None, title=title, kind=kind,
                      selected=kind.endswith('_plan'), group=group_of(number, title),
                      floors=levels_of(title), source_sha256=expected_hash,
                      status='not_processed', paths={})
        if number >= 49:
            page = doc[number - 1]
            record['printed_sheet'] = sheet_number(page, raw)
            record['scale_labels'] = sorted(set(map(int, re.findall(r'1\s*:\s*(\d{2,4})', raw['text']))))
            if record['selected']:
                floor_label = 'Этажи_' + '-'.join(str(n).replace('-', 'минус') for n in record['floors']) if record['floors'] else {'technical_plan': 'Техпространство', 'roof_plan': 'Кровля'}.get(kind, 'План')
                folder = ROOT / '02_Планы' / record['group'] / f"Лист_{record['printed_sheet'] or 'н-д'}_PDF_{number:03}_{floor_label}"
            else:
                folder = ROOT / '03_Опорные_листы' / f"PDF_{number:03}_{kind}"
            old_relative = previous.get(number, {}).get('paths', {}).get('folder')
            if old_relative:
                old_folder = (ROOT / old_relative).resolve()
                if old_folder != folder.resolve() and old_folder.exists() and not folder.exists():
                    if not old_folder.is_relative_to(ROOT.resolve()) or not folder.resolve().is_relative_to(ROOT.resolve()):
                        raise RuntimeError('Folder migration escaped project root')
                    old_folder.rename(folder)
            folder.mkdir(parents=True, exist_ok=True)
            pdf = folder / 'Лист.pdf'
            if not pdf.exists():
                single = fitz.open()
                single.insert_pdf(doc, from_page=number - 1, to_page=number - 1)
                single.set_metadata({'title': title, 'subject': f'PDF page {number}; source SHA256 {expected_hash}'})
                single.save(pdf, garbage=3, deflate=True)
                single.close()
            record['paths'] = {'folder': str(folder.relative_to(ROOT)), 'pdf': str(pdf.relative_to(ROOT)),
                               'thumbnail': f'01_Реестр/Миниатюры/p{number:03}.png'}
            (folder / 'Название.txt').write_text(f"{title}\n\nСтраница PDF: {number}\nЛист по штампу: {record['printed_sheet'] or 'не распознан'}\nТип: {kind}\nЭтажи: {record['floors']}\n", encoding='utf-8')
            write_json(folder / 'Лист.json', record)
            record['status'] = 'sheet_selected' if record['selected'] else 'reference'
        records.append(record)
    text_pdf = ROOT / '03_Опорные_листы' / 'Текстовая_часть_001-048.pdf'
    if not text_pdf.exists():
        text_doc = fitz.open()
        text_doc.insert_pdf(doc, from_page=0, to_page=47)
        text_doc.save(text_pdf, garbage=3, deflate=True)
        text_doc.close()
    write_json(REGISTER, records)
    render_catalog(records)
    print(json.dumps({'pages': len(records), 'selected_plan_sheets': sum(r['selected'] for r in records),
                      'reference_graphics': sum(r['kind'] not in ('text',) and not r['selected'] for r in records),
                      'sha256': expected_hash}, ensure_ascii=False), flush=True)


def displayed_rect(page, rect):
    return fitz.Rect(rect) * page.rotation_matrix


def overlaps(a, b):
    """Inclusive bounds intersection also handles zero-width PDF line boxes."""
    return a.x0 <= b.x1 and a.x1 >= b.x0 and a.y0 <= b.y1 and a.y1 >= b.y0


def isgray(color, value, tolerance=.018):
    return color is not None and max(abs(x - value) for x in color) < tolerance


def detect_regions(page, drawings, split=False):
    w, h = page.rect.width, page.rect.height
    boxes = []
    for d in drawings:
        if not (.44 <= (d.get('width') or 0) <= .90 and isgray(d.get('color'), 0)):
            continue
        r = displayed_rect(page, d['rect'])
        if r.x0 < .025 * w or r.x1 > .975 * w or r.y0 < .018 * h or r.y1 > .87 * h:
            continue
        if r.width > .86 * w or r.height > .85 * h:
            continue
        boxes.append(r)
    if len(boxes) < 8:
        raise RuntimeError('Too few structural stroke candidates to locate a plan safely')
    grid = 8.0
    occupied = set()
    for r in boxes:
        for ix in range(math.floor((r.x0 - 9) / grid), math.ceil((r.x1 + 9) / grid) + 1):
            for iy in range(math.floor((r.y0 - 9) / grid), math.ceil((r.y1 + 9) / grid) + 1):
                occupied.add((ix, iy))
    clusters = []
    while occupied:
        first = occupied.pop()
        queue = deque([first])
        x0 = x1 = first[0]
        y0 = y1 = first[1]
        while queue:
            x, y = queue.popleft()
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = (x + dx, y + dy)
                if neighbor in occupied:
                    occupied.remove(neighbor)
                    queue.append(neighbor)
        rect = fitz.Rect(x0 * grid, y0 * grid, (x1 + 1) * grid, (y1 + 1) * grid)
        if max(rect.width, rect.height) >= 45:
            clusters.append(rect)
    clusters.sort(key=lambda r: r.get_area(), reverse=True)
    if not clusters:
        raise RuntimeError('No principal structural component')
    largest = clusters[0]
    eligible = [r for r in clusters if r.get_area() >= largest.get_area() * .16 and max(r.width, r.height) >= max(largest.width, largest.height) * .3]
    # A detached facade can be a very narrow component. Do not discard it just
    # because its bounding-box area is small compared with the main floor.
    if not split:
        for r in clusters:
            if r in eligible or max(r.width, r.height) < max(largest.width, largest.height) * .25:
                continue
            gap_x = max(0, largest.x0 - r.x1, r.x0 - largest.x1)
            gap_y = max(0, largest.y0 - r.y1, r.y0 - largest.y1)
            if math.hypot(gap_x, gap_y) < max(48, max(largest.width, largest.height) * .12):
                eligible.append(r)
    if split:
        eligible = sorted(eligible[:2], key=lambda r: r.x0)
        if len(eligible) != 2:
            raise RuntimeError('Expected two distinct floor views; manual region review required')
    else:
        union = fitz.Rect(eligible[0])
        for r in eligible[1:]:
            union |= r
        eligible = [union]
    result = []
    for r in eligible:
        members = [box for box in boxes if overlaps(r, box)]
        core = fitz.Rect(min(b.x0 for b in members), min(b.y0 for b in members),
                         max(b.x1 for b in members), max(b.y1 for b in members))
        margin = 64
        crop = fitz.Rect(max(0, r.x0 - margin), max(0, r.y0 - margin), min(w, r.x1 + margin), min(h, r.y1 + margin))
        result.append({'crop': list(crop), 'core': list(core), 'method': 'structural_stroke_components', 'approved': False})
    return result


def native_spans(page, crop):
    out = []
    rot = page.rotation_matrix
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            direction = fitz.Point(*line['dir']) * rot - fitz.Point(0, 0) * rot
            for span in line['spans']:
                rect = displayed_rect(page, span['bbox'])
                if crop.intersects(rect):
                    origin = fitz.Point(*span['origin']) * rot
                    out.append(dict(text=span['text'], bbox=list(rect), origin=list(origin), size=span['size'],
                                    angle=math.degrees(math.atan2(-direction.y, direction.x))))
    return out


def line_segments(page, drawings, crop):
    horizontal, vertical = [], []
    for i, d in enumerate(drawings):
        if not isgray(d.get('color'), 0) or (d.get('width') or 0) > .35:
            continue
        if not overlaps(crop, displayed_rect(page, d['rect'])):
            continue
        for item in d['items']:
            if item[0] != 'l':
                continue
            a, b = item[1] * page.rotation_matrix, item[2] * page.rotation_matrix
            if abs(a.y - b.y) < .03 and abs(a.x - b.x) > 4:
                horizontal.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2, i))
            if abs(a.x - b.x) < .03 and abs(a.y - b.y) > 4:
                vertical.append((min(a.y, b.y), max(a.y, b.y), (a.x + b.x) / 2, i))
    return horizontal, vertical


def calibrate(page, drawings, crop, spans, scale_labels):
    horizontal, vertical = line_segments(page, drawings, crop)
    ticks=[]
    for source_id,d in enumerate(drawings):
        if not isgray(d.get('color'),0) or not .44<=(d.get('width') or 0)<=.8:
            continue
        for item in d['items']:
            if item[0]!='l':
                continue
            a,b=item[1]*page.rotation_matrix,item[2]*page.rotation_matrix
            dx,dy=b.x-a.x,b.y-a.y
            if 1.0<abs(dx)<8 and 1.0<abs(dy)<8 and .75<abs(dx/dy)<1.33:
                ticks.append((a,b,source_id))
    def trim_to_ticks(segment,axis):
        lo,hi,offset,source_id=segment
        crossings=[]
        for a,b,tick_id in ticks:
            fraction=(offset-a.y)/(b.y-a.y) if axis=='x' else (offset-a.x)/(b.x-a.x)
            if 0<=fraction<=1:
                position=a.x+fraction*(b.x-a.x) if axis=='x' else a.y+fraction*(b.y-a.y)
                if abs(position-lo)<=9 or abs(position-hi)<=9:
                    crossings.append((position,tick_id))
        left=min(crossings,key=lambda q:abs(q[0]-lo),default=None)
        right=min(crossings,key=lambda q:abs(q[0]-hi),default=None)
        if left and right and left[0]<right[0] and left[1]!=right[1] and abs(left[0]-lo)<=9 and abs(right[0]-hi)<=9:
            return left[0],right[0],offset,source_id,[left[1],right[1]]
        return lo,hi,offset,source_id,[]
    horizontal=[trim_to_ticks(segment,'x') for segment in horizontal]
    vertical=[trim_to_ticks(segment,'y') for segment in vertical]
    candidates = []
    common = [20, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 1000]
    if len(scale_labels) == 1:
        common = scale_labels
    for span_index, span in enumerate(spans):
        label = span['text'].strip().replace('\u00a0', ' ')
        if not re.fullmatch(r'\d[\d ]{2,7}', label):
            continue
        value = int(label.replace(' ', ''))
        if not 500 <= value <= 200000:
            continue
        rect = fitz.Rect(span['bbox'])
        is_vertical = abs(math.sin(math.radians(span['angle']))) > .7
        axis = 'y' if is_vertical else 'x'
        center, normal = ((rect.y0 + rect.y1) / 2, (rect.x0 + rect.x1) / 2) if is_vertical else ((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        matches = []
        for lo, hi, offset, source_id, tick_ids in (vertical if is_vertical else horizontal):
            length = hi - lo
            gap = abs(offset - normal)
            if gap > 20 or not lo + .1 * length - 2 <= center <= hi - .1 * length + 2:
                continue
            denominator = value / length * 72 / 25.4
            nearest = min(common, key=lambda s: abs(s - denominator) / s)
            relative = abs(nearest - denominator) / nearest
            if relative > .025:
                continue
            score = gap + 10 * abs(center - (lo + hi) / 2) / length + relative * 100
            matches.append((score, dict(label_mm=value, length_pt=length, scale=value / length,
                                        denominator_hint=nearest, axis=axis, source_pdf_path=source_id,
                                        dimension_tick_paths=tick_ids,
                                        measured_between='dimension_ticks' if tick_ids else 'line_endpoints',
                                        endpoints_pt=[[lo, offset], [hi, offset]] if axis == 'x' else [[offset, lo], [offset, hi]],
                                        label_bbox=list(rect), span_index=span_index)))
        if matches:
            candidates.append(min(matches, key=lambda m: m[0]))
    votes = collections.Counter(c['denominator_hint'] for _, c in candidates)
    if not votes:
        if len(scale_labels) == 1:
            return dict(status='printed_scale_only', mm_per_pdf_point=scale_labels[0] * 25.4 / 72,
                        scale_denominator=scale_labels[0], method='printed_scale_unverified', controls=[],
                        release_allowed=False, problems=['Масштаб взят из подписи, независимыми размерами не подтвержден.'])
        return dict(status='unknown', mm_per_pdf_point=None, method='no_dimension_consensus', controls=[],
                    release_allowed=False, problems=['Масштаб не определен. Координаты CAD оставлены в пунктах PDF.'])
    denominator = votes.most_common(1)[0][0]
    chosen, seen = [], set()
    for _, c in sorted(candidates, key=lambda pair: pair[0]):
        key = tuple(round(v, 2) for p in c['endpoints_pt'] for v in p)
        if c['denominator_hint'] == denominator and key not in seen:
            chosen.append(c)
            seen.add(key)
    chosen.sort(key=lambda c: (c['axis'], c['label_mm'], c['endpoints_pt']))
    # Held-out controls do not contribute to the fitted scale.
    fit = chosen[::2]
    heldout = chosen[1::2]
    scale = statistics.median(c['scale'] for c in fit)
    for c in chosen:
        c['role'] = 'fit' if c in fit else 'held_out'
        c['measured_mm'] = c['length_pt'] * scale
        c['residual_mm'] = c['measured_mm'] - c['label_mm']
        c['within_tolerance'] = abs(c['residual_mm']) <= max(8, .0015 * c['label_mm'])
    passed = len(heldout) >= 3 and len({c['axis'] for c in chosen}) == 2 and all(c['within_tolerance'] for c in heldout)
    return dict(status='dimension_checks_passed' if passed else 'needs_review',
                mm_per_pdf_point=scale, scale_denominator=scale * 72 / 25.4,
                method='native_dimensions_with_held_out_controls', printed_scale_labels=scale_labels,
                controls=chosen, release_allowed=False,
                problems=[] if passed else ['Недостаточно независимых размеров по двум осям или есть отклонения.'])


def path_parts(page, drawing, scale, origin):
    # One read per path: the property goes back to the PDF object on every access.
    rotation = page.rotation_matrix
    def point(p):
        q = p * rotation
        return ((q.x - origin[0]) * scale, (origin[1] - q.y) * scale, 0)
    result, current = [], None
    def connect(p):
        nonlocal current
        if current is None or not current.end.isclose(p, abs_tol=1e-6):
            if current is not None and len(current):
                result.append(current)
            current = CadPath(p)
    for item in drawing['items']:
        if item[0] == 'l':
            a, b = point(item[1]), point(item[2])
            connect(a)
            current.line_to(b)
        elif item[0] == 'c':
            a, b, c, end = map(point, item[1:])
            connect(a)
            current.curve4_to(end, b, c)
        elif item[0] in ('re', 'qu'):
            if item[0] == 're':
                rect = item[1]
                pts = [rect.tl, rect.tr, rect.br, rect.bl, rect.tl]
                if item[2] < 0:
                    pts.reverse()
            else:
                q = item[1]
                pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
            points = list(map(point, pts))
            connect(points[0])
            for p in points[1:]:
                current.line_to(p)
        else:
            raise ValueError(f'Unsupported PDF operator {item[0]}')
    if current is not None and len(current):
        if drawing.get('closePath'):
            current.close()
        result.append(current)
    return result


def door_seeds(page, drawings, crop, scale):
    out = []
    for i, d in enumerate(drawings):
        r = displayed_rect(page, d['rect'])
        if not crop.contains(r) or not isgray(d.get('color'), 0) or (d.get('width') or 0) > .4:
            continue
        short, long = sorted([r.width * scale, r.height * scale])
        if not (450 < short < 1800 and long / short < 1.08 and 3 <= len(d['items']) <= 10):
            continue
        diagonal = 0
        for item in d['items']:
            if item[0] == 'l':
                a, b = item[1] * page.rotation_matrix, item[2] * page.rotation_matrix
                diagonal += abs(a.x - b.x) > .1 and abs(a.y - b.y) > .1
        if diagonal >= 3 or (len(d['items']) <= 3 and any(it[0] == 'c' for it in d['items'])):
            expanded = fitz.Rect(r.x0 - 1.5, r.y0 - 1.5, r.x1 + 1.5, r.y1 + 1.5)
            if not any(expanded.intersects(q['bbox']) for q in out):
                out.append({'source_path': i, 'bbox': list(expanded)})
    return out


def category(page, d, r, core, doors, control_ids, source_id, scale):
    color = d.get('color') or d.get('fill')
    if d['type'] in ('f', 'fs') and isgray(d.get('fill'), 1):
        return 'masks'
    if source_id in control_ids:
        return 'dimensions'
    if not overlaps(core, r):
        return 'auxiliary'
    if d['type'] in ('f', 'fs'):
        if isgray(d.get('fill'), .753) or isgray(d.get('fill'), .188):
            return 'columns'
        if isgray(d.get('fill'), 0) and r.get_area() * scale * scale > 10000:
            return 'walls'
        return 'unknown'
    if isgray(color, .408) or isgray(color, .306):
        return 'hatches'
    if isgray(color, .667) or isgray(color, .824):
        return 'equipment'
    if isgray(color, 0):
        width = d.get('width') or 0
        if width >= .44:
            return 'walls'
        key = (math.floor((r.x0 + r.x1) / 100), math.floor((r.y0 + r.y1) / 100))
        if any(door.contains(r) for door in doors.get(key, [])):
            return 'doors'
        if max(r.width, r.height) * scale < 65 and not any(it[0] == 'c' for it in d['items']):
            return 'hatches'
        if d.get('dashes') and d['dashes'] not in ('[] 0', '[ ] 0') and max(r.width, r.height) * scale > 1500:
            return 'axes'
        band = 180 / scale
        near_vertical = min(abs((r.x0 + r.x1) / 2 - core.x0), abs((r.x0 + r.x1) / 2 - core.x1)) < band
        near_horizontal = min(abs((r.y0 + r.y1) / 2 - core.y0), abs((r.y0 + r.y1) / 2 - core.y1)) < band
        if (near_vertical or near_horizontal) and max(r.width, r.height) * scale < 2500:
            return 'windows'
    return 'unknown'


def export_view(page, drawings, record, region, view_index):
    folder = ROOT / record['paths']['folder'] / f'Вид_{view_index:02}'
    folder.mkdir(exist_ok=True)
    report_file = folder / 'Проверка.json'
    dxf_file = folder / 'План_слои.dxf'
    if report_file.exists() and dxf_file.exists():
        old = json.loads(report_file.read_text(encoding='utf-8'))
        if (old.get('pipeline_version') == VERSION and old.get('source_sha256') == record['source_sha256']
                and old.get('crop_pdf_display_pt') == list(region['crop']) and old.get('dxf_sha256') == digest(dxf_file)):
            return old
    crop, core = fitz.Rect(region['crop']), fitz.Rect(region['core'])
    spans = native_spans(page, crop)
    calibration = calibrate(page, drawings, crop, spans, record['scale_labels'])
    scale = calibration['mm_per_pdf_point'] or 1.0
    origin = (crop.x0, crop.y1)
    clip_geometry = geometry_box(0, 0, crop.width * scale, crop.height * scale)
    doors = door_seeds(page, drawings, crop, scale) if calibration['mm_per_pdf_point'] else []
    door_index = collections.defaultdict(list)
    for door in doors:
        rect = fitz.Rect(door['bbox'])
        for ix in range(math.floor(rect.x0 / 50), math.floor(rect.x1 / 50) + 1):
            for iy in range(math.floor(rect.y0 / 50), math.floor(rect.y1 / 50) + 1):
                door_index[ix, iy].append(rect)
    control_ids = {c['source_pdf_path'] for c in calibration['controls']}
    numeric_span_ids = {c['span_index'] for c in calibration['controls']}
    doc = ezdxf.new('R2018')
    doc.header['$INSUNITS'] = 4 if calibration['mm_per_pdf_point'] else 0
    doc.header['$MEASUREMENT'] = 1
    doc.header['$LWDISPLAY'] = False
    doc.header['$INSBASE'] = (0, 0, 0)
    doc.styles.new('SOURCE_ARIAL', dxfattribs={'font': 'arial.ttf'})
    for name, color in LAYERS.values():
        doc.layers.new(name, dxfattribs={'color': color, 'lineweight': 0})
    msp = doc.modelspace()
    provenance, errors, counts = [], [], collections.Counter()
    partial_path_ids = []
    drawn_paths = []
    for source_id, d in enumerate(drawings):
        rect = displayed_rect(page, d['rect'])
        # MuPDF Rect.intersects is false for zero-height/width line rectangles.
        rect_test = fitz.Rect(rect.x0 - .001, rect.y0 - .001, rect.x1 + .001, rect.y1 + .001)
        if not crop.intersects(rect_test):
            continue
        crossing = not crop.contains(rect_test)
        if crossing:
            partial_path_ids.append(source_id)
        kind = category(page, d, rect, core, door_index, control_ids, source_id, scale)
        handles = []
        try:
            paths = path_parts(page, d, scale, origin)
            attr = {'layer': LAYERS[kind][0], 'lineweight': 0}
            if d['type'] in ('f', 'fs'):
                for entity in to_hatches(paths, edge_path=False, distance=.2 if scale != 1 else .003, segments=3, dxfattribs=attr):
                    if not crossing:
                        msp.add_entity(entity)
                        handles.append(entity.dxf.handle)
                    else:
                        rings = [[(v[0], v[1]) for v in p.vertices] for p in entity.paths if len(p.vertices) >= 3]
                        if not rings:
                            continue
                        rings.sort(key=lambda ring: abs(Polygon(ring).area), reverse=True)
                        shell = Polygon(rings[0], rings[1:])
                        if not shell.is_valid:
                            raise ValueError('Invalid boundary-crossing fill; requires source review')
                        clipped = shell.intersection(clip_geometry)
                        polygons = [clipped] if clipped.geom_type == 'Polygon' else [g for g in getattr(clipped, 'geoms', []) if g.geom_type == 'Polygon']
                        for polygon in polygons:
                            if polygon.is_empty:
                                continue
                            hatch = msp.add_hatch(dxfattribs=attr)
                            hatch.paths.add_polyline_path(list(polygon.exterior.coords)[:-1], is_closed=True, flags=1)
                            for ring in polygon.interiors:
                                hatch.paths.add_polyline_path(list(ring.coords)[:-1], is_closed=True, flags=0)
                            handles.append(hatch.dxf.handle)
            if d['type'] in ('s', 'fs'):
                for path in paths:
                    vertices = [(v.x, v.y) for v in path.flattening(distance=.2 if scale != 1 else .003, segments=3)]
                    if len(vertices) < 2:
                        continue
                    pieces = [vertices]
                    if crossing:
                        clipped = LineString(vertices).intersection(clip_geometry)
                        pieces = [list(clipped.coords)] if clipped.geom_type == 'LineString' else [list(g.coords) for g in getattr(clipped, 'geoms', []) if g.geom_type == 'LineString']
                    for points in pieces:
                        if len(points) == 2:
                            entity = msp.add_line(points[0], points[1], dxfattribs=attr)
                        elif len(points) > 2:
                            closed = math.dist(points[0], points[-1]) < 1e-6
                            if closed:
                                points = points[:-1]
                            entity = msp.add_lwpolyline(points, close=closed, dxfattribs=attr)
                        else:
                            continue
                        handles.append(entity.dxf.handle)
            counts[kind] += len(handles)
            provenance.append({'pdf_path': source_id, 'candidate_class': kind, 'handles': handles, 'bbox_pdf_display': list(rect)})
            if handles:
                drawn_paths.append((source_id, kind))
        except Exception as exc:
            errors.append({'pdf_path': source_id, 'error': str(exc)})
    for span_index, span in enumerate(spans):
        if not span['text'].strip():
            continue
        x, y = span['origin']
        msp.add_text(span['text'], dxfattribs={'layer': LAYERS['dimensions' if span_index in numeric_span_ids else 'text'][0],
                     'height': span['size'] * scale * .75, 'style': 'SOURCE_ARIAL', 'rotation': span['angle'],
                     'insert': ((x - origin[0]) * scale, (origin[1] - y) * scale)})
    metadata = doc.ezdxf_metadata()
    metadata['SOURCE_SHA256'] = record['source_sha256']
    metadata['PDF_PAGE'] = str(record['pdf_page'])
    metadata['RELEASE_STATUS'] = 'DRAFT_NOT_FOR_QUANTITY_TAKEOFF'
    audit = doc.audit()
    doc.saveas(dxf_file)
    with gzip.open(folder / 'Связь_с_PDF.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump({'source_sha256': record['source_sha256'], 'pdf_page': record['pdf_page'],
                   'view': view_index, 'pdf_display_origin_pt': list(origin), 'mm_per_pdf_point': calibration['mm_per_pdf_point'],
                   'paths': provenance}, stream, ensure_ascii=False, separators=(',', ':'))
    factor = min(2.0, 1600 / max(crop.width, crop.height))
    # get_pixmap clip is expressed in the rotated page coordinate system.
    pix = page.get_pixmap(matrix=fitz.Matrix(factor, factor), clip=crop, alpha=False)
    pix.save(folder / 'План_исходный.png')
    im = Image.frombytes('RGB', (pix.width, pix.height), pix.samples).convert('RGBA')
    overlay = Image.new('RGBA', im.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(overlay)
    colors = {'walls': (230, 30, 30, 150), 'columns': (160, 20, 200, 170),
              'doors': (0, 150, 40, 200), 'windows': (0, 140, 200, 190), 'equipment': (30, 60, 220, 100)}
    for source_id, kind in drawn_paths:
        if kind not in colors:
            continue
        for part in path_parts(page, drawings[source_id], 1.0, (0, 0)):
            coords = [((p.x - crop.x0) * factor, (-p.y - crop.y0) * factor) for p in part.flattening(distance=.25, segments=3)]
            if len(coords) > 1:
                pen.line(coords, fill=colors[kind], width=2)
    Image.alpha_composite(im, overlay).convert('RGB').save(folder / 'Слои_кандидаты.png')
    control_image = im.copy()
    pen = ImageDraw.Draw(control_image)
    for c in calibration['controls']:
        coords = [((x - crop.x0) * factor, (y - crop.y0) * factor) for x, y in c['endpoints_pt']]
        pen.line(coords, fill=(0, 160, 40, 255) if c['within_tolerance'] else (230, 30, 30, 255), width=3)
    control_image.convert('RGB').save(folder / 'Контроль_масштаба.png')
    issues = list(calibration['problems'])
    if partial_path_ids:
        issues.append(f'По границе области обрезаны {len(partial_path_ids)} исходных путей; требуется проверка полноты области.')
    if errors:
        issues.append(f'Ошибки переноса вектора: {len(errors)}')
    issues.extend(['Семантические слои предварительные; независимая проверка объектов не завершена.',
                   'Стены не собраны в расчетные поверхности; ведомости строительных объемов не выпущены.'])
    report = dict(pipeline_version=VERSION, rule_version=LAYER_RULE_VERSION, source_sha256=record['source_sha256'],
                  pdf_page=record['pdf_page'], view=view_index, status='draft_requires_review',
                  quantity_release_allowed=False, units='mm' if calibration['mm_per_pdf_point'] else 'PDF_pt',
                  crop_pdf_display_pt=list(crop), core_pdf_display_pt=list(core),
                  geometry_region_approved=False, calibration=calibration,
                  source_paths_total_on_sheet=len(drawings), transferred_pdf_paths=len(provenance),
                  boundary_crossing_pdf_paths=partial_path_ids, conversion_errors=errors,
                  candidate_entities_by_class=dict(counts), door_candidates=len(doors),
                  text_entities=len(spans), dxf_entities=len(msp), dxf_audit_errors=len(audit.errors),
                  dxf_audit_fixes=len(audit.fixes), dxf_sha256=digest(dxf_file),
                  raster_images_on_sheet=len(page.get_images()), raster_geometry_reconstructed=False,
                  issues=issues, paths={'folder': str(folder.relative_to(ROOT)), 'dxf': str(dxf_file.relative_to(ROOT)),
                                      'source_preview': str((folder / 'План_исходный.png').relative_to(ROOT)),
                                      'layer_preview': str((folder / 'Слои_кандидаты.png').relative_to(ROOT))})
    write_json(report_file, report)
    return report


def process(pages=None):
    pilot = json.loads((ROOT / '90_Пайплайн' / 'Пилот.json').read_text(encoding='utf-8'))
    if pages is None:
        pages = [pilot['active_pdf_page']]
    if not pilot['batch_enabled'] and any(n != pilot['active_pdf_page'] for n in pages):
        raise RuntimeError('Batch processing is paused by the user. Only the active pilot page may be processed.')
    records = json.loads(REGISTER.read_text(encoding='utf-8'))
    doc = fitz.open(source())
    selected = [r for r in records if r['selected'] and (not pages or r['pdf_page'] in pages)]
    for step, record in enumerate(selected, 1):
        started = time.monotonic()
        try:
            page = doc[record['pdf_page'] - 1]
            drawings = page.get_drawings()
            regions = ([{'crop':pilot['crop_pdf_display_pt'], 'core':pilot['core_pdf_display_pt'],
                         'method':'full_source_visual_review_for_pilot','approved':True}]
                       if record['pdf_page']==pilot['active_pdf_page'] else
                       detect_regions(page, drawings, split='антресоли' in record['title'].lower()))
            record['regions'] = regions
            record['views'] = [export_view(page, drawings, record, region, n) for n, region in enumerate(regions, 1)]
            record['status'] = 'draft_requires_review'
            record['quantity_release_allowed'] = False
            # Height inconsistencies between title block and view captions are
            # recorded; the pipeline never resolves them by guessing.
            native = page.get_text('dict')
            captions = []
            for block in native['blocks']:
                for line in block.get('lines', []):
                    text = clean(''.join(s['text'] for s in line['spans']))
                    rect = displayed_rect(page, line['bbox'])
                    if 'План' in text and rect.y0 < page.rect.height * .2:
                        captions.append(text)
            record['view_captions'] = captions
            title_elevations = set(re.findall(r'[+]\s*\d+[,.]\d{3}', record['title']))
            caption_elevations = set(re.findall(r'[+]\s*\d+[,.]\d{3}', ' '.join(captions)))
            normalize = lambda seq: {s.replace(' ', '').replace(',', '.') for s in seq}
            record['source_title_caption_conflict'] = bool(title_elevations and caption_elevations and normalize(title_elevations) != normalize(caption_elevations))
            write_json(ROOT / record['paths']['folder'] / 'Лист.json', record)
        except Exception as exc:
            record['status'] = 'processing_failed'
            record['processing_error'] = str(exc)
        write_json(REGISTER, records)
        print(json.dumps({'step': step, 'of': len(selected), 'pdf_page': record['pdf_page'],
                          'status': record['status'], 'seconds': round(time.monotonic() - started, 2),
                          'views': len(record.get('views', [])), 'error': record.get('processing_error')}, ensure_ascii=False), flush=True)
    render_catalog(records)


def render_catalog(records):
    selected = [r for r in records if r['selected']]
    pilot_path=ROOT/'90_Пайплайн'/'Пилот.json'
    pilot=json.loads(pilot_path.read_text(encoding='utf-8')) if pilot_path.exists() else {'batch_enabled':True}
    if not pilot['batch_enabled']:
        selected=[r for r in selected if r['pdf_page']==pilot['active_pdf_page']]
    csv_path = ROOT / '01_Реестр' / 'Реестр_листов.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['pdf_page', 'printed_sheet', 'title', 'kind', 'selected', 'group', 'floors', 'status', 'pdf_path']
        writer = csv.DictWriter(stream, fields, delimiter=';')
        writer.writeheader()
        for r in records:
            writer.writerow({**{key: r.get(key, '') for key in fields[:-1]}, 'pdf_path': r['paths'].get('pdf', '')})
    cards = []
    for r in selected:
        preview = r['paths']['thumbnail'].replace('\\', '/')
        pdf = r['paths']['pdf'].replace('\\', '/')
        links = [f'<a href="{html.escape(pdf)}">Лист PDF</a>']
        if not pilot['batch_enabled'] and r['pdf_page']==pilot['active_pdf_page']:
            links.extend(['<a href="09_Очередность_и_примыкания/Очередность_и_примыкания.html">Очередность строительства и отделка до коробки</a>',
                          '<a href="09_Очередность_и_примыкания/Проверка_плана.html">Текущий пилот: весь план и слои</a>',
                          '<a href="08_PDF_проход_v2/Проверка_плана.html">PDF-движок v2: слои и отделка</a>',
                          '<a href="07_Полный_проход_пилота/Проверка_плана.html">Предыдущий проход пилота</a>',
                          '<a href="06_Справочник_элементов/Справочник.html">Справочник всех типов элементов</a>',
                          '<a href="Пилот_Лист_9/Проверка_дверей.html">Проверка дверей по одной</a>',
                          '<a href="Пилот_Лист_9/Проверка_окон.html">Проверка оконных профилей</a>',
                          '<a href="Пилот_Лист_9/План_пилот.dwg">Пилот DWG</a>',
                          '<a href="Пилот_Лист_9/План_пилот.dxf">Пилот DXF</a>',
                          '<a href="Пилот_Лист_9/Двери_полотна_дуги.dwg">Только полотна и дуги DWG</a>'])
            links.append('<a href="Пилот_Лист_9/Окна_профили.dwg">Оконные профили DWG</a>')
        for view in r.get('views', []):
            if not pilot['batch_enabled']:
                continue
            for label, key in [('DXF', 'dxf'), ('DWG', 'dwg'), ('Слои', 'layer_preview')]:
                if key in view['paths']:
                    path = view['paths'][key].replace('\\', '/')
                    links.append(f'<a href="{html.escape(path)}">{label}, вид {view["view"]}</a>')
        cards.append(f'<article data-group="{html.escape(r["group"])}"><img loading="lazy" src="{preview}" alt="Лист {r["pdf_page"]}"><div><small>PDF {r["pdf_page"]} · лист {r["printed_sheet"] or "не распознан"}</small><h2>{html.escape(r["title"])}</h2><p>{html.escape(r["group"])}</p><p class="status">{html.escape(r["status"])}</p><nav>{" · ".join(links)}</nav></div></article>')
    groups = ''.join(f'<option>{html.escape(g)}</option>' for g in sorted({r['group'] for r in selected}))
    rendered = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>АР: каталог планов</title><style>body{font:16px Arial,sans-serif;margin:0;background:#f0f3f6;color:#182331}header{background:#182e43;color:white;padding:28px 4vw}main{padding:20px 4vw}h1{margin:0 0 12px;font-size:30px}h2{font-size:17px;line-height:1.4;margin:8px 0}p{line-height:1.5}input,select{padding:11px;font:inherit;margin:0 8px 18px 0;max-width:95%}#cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:18px}article{background:white;border-radius:10px;overflow:hidden;box-shadow:0 2px 9px #16233412}article img{width:100%;height:250px;object-fit:contain;background:white}article>div{padding:15px}nav{line-height:1.9}a{color:#0756ac}small{color:#526174}.status{color:#8e4c00;background:#fff2d9;padding:7px;border-radius:4px}[hidden]{display:none!important}</style><header><h1>АР: каталог планов</h1><p>147 страниц исходника · 79 листов с планами · 20 опорных графических листов</p><p>Предварительные CAD-слои. Строительные объемы к выпуску не допущены.</p></header><main><input id="search" type="search" placeholder="Найти этаж, корпус или лист"><select id="group"><option value="">Все корпуса</option>GROUPS</select><p><a href="01_Реестр/Реестр_листов.csv">Реестр CSV</a> · <a href="01_Реестр/Реестр.json">Данные и статусы JSON</a> · <a href="03_Опорные_листы/">Опорные листы</a></p><div id="cards">CARDS</div></main><script>const s=document.getElementById('search'),g=document.getElementById('group');function filter(){for(const a of document.querySelectorAll('article'))a.hidden=!(a.textContent.toLowerCase().includes(s.value.toLowerCase())&&(!g.value||a.dataset.group===g.value));}s.addEventListener('input',filter);g.addEventListener('change',filter);</script></html>'''
    from image_viewer import write_report
    write_report(ROOT/'Каталог.html',rendered.replace('GROUPS', groups).replace('CARDS', '\n'.join(cards)))
    if not pilot['batch_enabled']:
        path=ROOT/'Каталог.html'
        text=path.read_text(encoding='utf-8').replace('АР: каталог планов','АР: один пилотный план')
        text=text.replace('147 страниц исходника · 79 листов с планами · 20 опорных графических листов',
                          'Пакетная обработка остановлена. Рабочий план: PDF 57, лист 9, корпус 8, 2-й этаж. Реестр полного комплекта сохранен.')
        path.write_text(text,encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('input', type=Path)
    run = sub.add_parser('process')
    run.add_argument('--pages', nargs='*', type=int)
    construction=sub.add_parser('construction-pilot',help='PDF pilot with construction dependencies and finish-to-frame checks')
    construction.add_argument('--reuse-base',action='store_true')
    construction.add_argument('--images-only',action='store_true')
    sub.add_parser('catalog')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.input)
    elif args.command == 'process':
        process(args.pages)
    elif args.command == 'construction-pilot':
        from construction_pass import main as construction_main
        construction_main(args.reuse_base,args.images_only)
    else:
        render_catalog(json.loads(REGISTER.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
