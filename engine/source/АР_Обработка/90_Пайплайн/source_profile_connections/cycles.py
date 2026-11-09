"""Native multi-part cycle certificates; no source/ROI/page rules, no snapping."""
import math, hashlib, json
import numpy as np
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union, polygonize
from shapely.strtree import STRtree

def graph_sections(rows, scale, excluded=()):
    forbidden = set(map(tuple, excluded))
    lines = [LineString(r['points']) for r in rows]
    tree = STRtree(lines)
    sections = []
    for poly in polygonize(unary_union(lines)):
        if poly.interiors or poly.area * scale ** 2 < 80:
            continue
        rect = poly.minimum_rotated_rectangle
        pts = list(rect.exterior.coords)
        dims = sorted(((math.dist(a, b) * scale, (b[0] - a[0], b[1] - a[1])) for a, b in zip(pts, pts[1:])))
        w, h = (dims[0][0], dims[-1][0])
        if not 20 <= w <= 120 or not 40 <= h <= 400 or h < 2 * w or (poly.area / rect.area > 0.95):
            continue
        vector = np.array(dims[-1][1])
        normal = vector / np.linalg.norm(vector)
        pts = list(poly.exterior.coords)
        if max((min(abs(float((np.array(b) - a) @ normal)), abs(float((np.array(b) - a) @ np.array([-normal[1], normal[0]])))) * scale for a, b in zip(pts, pts[1:]))) > 0.1:
            continue
        bound = poly.boundary
        eps = 16 * math.ulp(max(1.0, *(abs(v) for p in pts for v in p)))
        parts = []
        inks = []
        coverage_missing = 0.0
        candidates = [int(i) for i in tree.query(bound.buffer(eps))]
        for a, b in zip(pts, pts[1:]):
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)
            delta = b - a
            length = float(np.linalg.norm(delta))
            if length <= eps:
                continue
            u = delta / length
            cover = []
            for idx in candidates:
                row = rows[idx]
                for segment, (c, d) in enumerate(zip(row['points'], row['points'][1:])):
                    c = np.asarray(c, dtype=float)
                    d = np.asarray(d, dtype=float)
                    v = d - c
                    vl2 = float(v @ v)
                    if not vl2:
                        continue
                    normal_residual = max((abs(float((q - a) @ np.array([-u[1], u[0]]))) for q in (c, d)))
                    if normal_residual > eps:
                        continue
                    along = sorted((float((q - a) @ u) for q in (c, d)))
                    lo, hi = (max(0.0, along[0]), min(length, along[1]))
                    if hi - lo <= eps:
                        continue
                    ts = sorted((float((q - c) @ v / vl2) for q in (a + u * lo, a + u * hi)))
                    ts = [max(0.0, min(1.0, t)) for t in ts]
                    native_pts = [(c + v * t).tolist() for t in ts]
                    piece = LineString(native_pts)
                    if not piece.length:
                        continue
                    parts.append({'source_path': row['source_path'], 'part': row['part'], 'source_segment': segment, 'native_interval_t': ts, 'points': native_pts, 'width_pdf_pt': row.get('width_pdf_pt', 0)})
                    width = row.get('width_pdf_pt', 0) or 0
                    inks.append(piece.buffer(width / 2, cap_style=2, join_style=3) if width else piece)
                    cover.append((lo, hi))
            right = 0.0
            for lo, hi in sorted(cover):
                if lo > right + eps:
                    coverage_missing += lo - right
                right = max(right, hi)
            if right < length - eps:
                coverage_missing += length - right
        if not parts or coverage_missing > eps:
            continue
        keys = {(r['source_path'], r['part']) for r in parts}
        if keys & forbidden:
            continue
        identity = hashlib.sha256(json.dumps(sorted(keys)).encode() + poly.wkb).hexdigest()[:20]
        sections.append({'component_id': identity, 'polygon': poly, 'ink': unary_union(inks), 'normal_axis': normal, 'native_parts': parts, 'source_keys': keys, 'width_mm': w, 'depth_mm': h, 'native_boundary_missing_pdf_pt': coverage_missing, 'native_proof_arithmetic_bound_pdf_pt': eps, 'graph_topology_snapped': False})
    return sections
