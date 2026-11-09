"""Strict opposed native multi-part profiles, without endpoint alignment assumptions.
Physical output stays native linework. Infill/material/operability remain unknown.
"""
import math, json, hashlib
import numpy as np
from collections import defaultdict
from shapely.geometry import LineString, Point, Polygon, MultiPoint
from shapely.strtree import STRtree

def detect_rail_contacts(rows, sections, scale, precision, excluded=()):
    forbidden = set(map(tuple, excluded))
    tree = STRtree([s['ink'] for s in sections])
    groups = defaultdict(list)
    audit = {'long_native_segments': 0, 'one_or_no_profile_contacts': 0, 'same_profile_both_ends': 0, 'source_reserved': 0}
    for row in rows:
        for segment, (a, b) in enumerate(zip(row['points'], row['points'][1:])):
            length = math.dist(a, b) * scale
            if not 500 <= length <= 50000:
                continue
            audit['long_native_segments'] += 1
            if (row['source_path'], row['part']) in forbidden:
                audit['source_reserved'] += 1
                continue
            u = np.array(b, dtype=float) - a
            u /= np.linalg.norm(u)
            if u[0] < -1e-08 or (abs(u[0]) <= 1e-08 and u[1] < 0):
                a, b = (b, a)
                u = -u
            width = row.get('width_pdf_pt', 0) or 0
            line = LineString([a, b])
            ink = line.buffer(width / 2, cap_style=2, join_style=3) if width else line
            ends = []
            for pt in (a, b):
                endpoint = ink.intersection(Point(pt).buffer(width / 2 + precision / scale))
                choices = []
                for idx in tree.query(endpoint.buffer(precision / scale)):
                    idx = int(idx)
                    section = sections[idx]
                    if abs(float(section['normal_axis'] @ u)) > 0.025:
                        continue
                    residual = endpoint.distance(section['ink']) * scale
                    if residual <= precision:
                        choices.append((residual, idx))
                ends.append(choices)
            if not all(ends):
                audit['one_or_no_profile_contacts'] += 1
                continue
            if len(ends[0]) != 1 or len(ends[1]) != 1:
                audit['ambiguous_profile_contacts'] = audit.get('ambiguous_profile_contacts', 0) + 1
                continue
            first, last = (ends[0][0][1], ends[1][0][1])
            if first == last:
                audit['same_profile_both_ends'] += 1
                continue
            groups[first, last].append({'source_path': row['source_path'], 'part': row['part'], 'source_segment': segment, 'points': [a, b], 'max_contact_residual_mm': max((x[0][0] for x in ends)), 'width_pdf_pt': width})
    return (groups, audit)
