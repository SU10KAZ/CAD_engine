"""Fresh file-bound PDF facts and direct native-operation interval proofs.

No recognized plan geometry, CAD, workspace artifacts, or project-specific paths
are accepted here. Queries certify existing printed ink; they never create ink.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pipeline as p
from pdf_graphics_state import clip_strokes


class SourceBindingError(ValueError):
    """The native source or ownership binding cannot be established."""


def file_source_sha256(page):
    name = getattr(page.parent, 'name', None)
    if not name or not Path(name).is_file() or Path(name).suffix.lower() != '.pdf':
        raise SourceBindingError('A file-bound native PDF page is required')
    return p.digest(Path(name))


def coordinate_precision_mm(page_rect, scale):
    extent = max(abs(float(v)) for v in page_rect)
    if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0 or not math.isfinite(extent) or extent <= 0:
        raise SourceBindingError('Positive source calibration and page extent are required')
    precision = 2 * math.sqrt(2) * 2 ** (math.floor(math.log2(extent)) - 23) * scale
    if not 0 < precision <= .1:
        raise SourceBindingError('Source contact precision is outside the verified domain')
    return precision


def _straight_native_operations(page, drawing):
    def display(point):
        q = point * page.rotation_matrix
        return [q.x, q.y]

    for item_index, item in enumerate(drawing['items']):
        edges = []
        if item[0] == 'l':
            edges = [(display(item[1]), display(item[2]))]
        elif item[0] == 're':
            rect = item[1]
            points = list(map(display, (rect.tl, rect.tr, rect.br, rect.bl, rect.tl)))
            edges = list(zip(points, points[1:]))
        elif item[0] == 'qu':
            quad = item[1]
            points = list(map(display, (quad.ul, quad.ur, quad.lr, quad.ll, quad.ul)))
            edges = list(zip(points, points[1:]))
        elif item[0] == 'c':
            a, c1, c2, b = map(display, item[1:])
            vector = np.asarray(b) - a
            length = float(np.linalg.norm(vector))
            if length:
                unit = vector / length
                bound = 16 * math.ulp(max(1., *(abs(v) for q in (a, c1, c2, b) for v in q)))
                normal = max(abs((q[0] - a[0]) * unit[1] - (q[1] - a[1]) * unit[0]) for q in (c1, c2))
                ts = [float((np.asarray(q) - a) @ unit / length) for q in (c1, c2)]
                if normal <= bound and 0 <= ts[0] <= ts[1] <= 1:
                    edges = [(a, b)]
        # A curved edge or an unproved implicit closure is never replaced by a chord.
        for edge_index, (a, b) in enumerate(edges):
            yield item_index, edge_index, a, b


def prove_pdf_intervals(page, drawings, evidence, scale):
    parts = [part for case in evidence['accepted'] for part in case['parts']]
    native = {}
    for source_id in {part['source_path'] for part in parts}:
        if type(source_id) is not int or not 0 <= source_id < len(drawings):
            raise SourceBindingError('Invalid native source path reference')
        operations = []
        for item, edge, a, b in _straight_native_operations(page, drawings[source_id]):
            rows = clip_strokes(page, source_id, [{'part': 0, 'points': [a, b], 'closed': False}], mm_scale=scale)
            for row in rows:
                for c, d in zip(row['points'], row['points'][1:]):
                    operations.append((item, edge, c, d, row.get('source_clip_evidence')))
        native[source_id] = operations

    proofs = []
    for row in parts:
        for a, b in zip(row['points'], row['points'][1:]):
            support = []
            for item, edge, c, d, clip in native[row['source_path']]:
                vector = np.asarray(d) - c
                length2 = float(vector @ vector)
                if not length2:
                    continue
                bound = 16 * math.ulp(max(1., *(abs(v) for q in (a, b, c, d) for v in q)))
                unit = vector / math.sqrt(length2)
                normal = max(abs((q[0] - c[0]) * unit[1] - (q[1] - c[1]) * unit[0]) for q in (a, b))
                ts = sorted(float((np.asarray(q) - c) @ vector / length2) for q in (a, b))
                t_bound = bound / math.sqrt(length2)
                if normal <= bound and ts[0] >= -t_bound and ts[1] <= 1 + t_bound:
                    support.append({'source_item': item, 'source_edge': edge,
                                    'native_interval_t': ts,
                                    'max_arithmetic_normal_residual_pdf_pt': normal,
                                    'arithmetic_bound_pdf_pt': bound, 'clip_evidence': clip})
            if not support:
                raise SourceBindingError('Profile evidence has an unsupported original PDF interval')
            digest = hashlib.sha256(json.dumps([a, b], separators=(',', ':')).encode()).hexdigest()
            proofs.append({'source_path': row['source_path'], 'part': row['part'],
                           'physical_edge_sha256': digest, 'operator_interval_proofs': support})
    return proofs
