"""Conservative separate family: two mirrored native profile cycles + one real link.
No second pane face, opaque fill, closing edge, fixed/operable or glass is invented.
"""
import math
import numpy as np
from shapely.geometry import LineString, Point, shape
from shapely.affinity import affine_transform
from shapely.ops import unary_union
from shapely.strtree import STRtree

def certify(groups, sections, rows, fills, hatches, scale, precision, source_curves=()):
    opaque = [(f['source_path'], shape(f['geometry'])) for f in fills if f.get('fill') and min(f['fill']) < 0.98]
    ht = [(r, LineString(r['points'])) for r in hatches]
    segments = []
    for row in rows:
        for a, b in zip(row['points'], row['points'][1:]):
            length = math.dist(a, b) * scale
            if 20 <= length <= 400:
                segments.append((row, LineString([a, b]), (np.array(b) - a) / (length / scale), length))
    otree = STRtree([g for _, g in opaque])
    htree = STRtree([g for _, g in ht])
    btree = STRtree([g for _, g, _, _ in segments])
    curves = [LineString(r['points']) for r in source_curves]
    ctree = STRtree(curves)
    accepted = []
    audits = []
    for (first, last), links in groups.items():
        unique = {}
        for q in links:
            key = tuple(map(tuple, q['points']))
            unique.setdefault(key, []).append(q)
        reasons = []
        evidence = {}
        a, b = (sections[first], sections[last])
        if len(unique) != 1:
            reasons.append('not_single_native_link_family')
        else:
            aliases = next(iter(unique.values()))
            points = aliases[0]['points']
            u = np.array(points[1], dtype=float) - points[0]
            u /= np.linalg.norm(u)
            R = np.eye(2) - 2 * np.outer(u, u)
            mid = (np.array(a['polygon'].minimum_rotated_rectangle.centroid.coords[0]) + np.array(b['polygon'].minimum_rotated_rectangle.centroid.coords[0])) / 2
            t = 2 * u * float(mid @ u)
            mirrored = affine_transform(a['polygon'], [R[0, 0], R[0, 1], R[1, 0], R[1, 1], *t])
            error = mirrored.hausdorff_distance(b['polygon']) * scale
            evidence['native_mirror_error_mm'] = error
            if error > precision:
                reasons.append('opposed_native_profiles_not_mirrored_at_source_precision')
            region = unary_union([a['polygon'], b['polygon']]).convex_hull.difference(unary_union([a['polygon'], b['polygon']]).buffer(precision / scale)).buffer(-precision / scale)
            opaque_hits = [opaque[int(i)][0] for i in otree.query(region) if region.intersection(opaque[int(i)][1]).area * scale ** 2 > max(1, region.area * scale ** 2 * 0.005)]
            hatch_hits = [(ht[int(i)][0]['source_path'], ht[int(i)][0]['part']) for i in htree.query(region) if region.intersection(ht[int(i)][1]).length * scale > 10]
            curve_hits = [int(i) for i in ctree.query(region) if region.intersection(curves[int(i)]).length * scale > precision]
            bars = []
            diags = []
            for idx in btree.query(region):
                row, line, su, length = segments[int(idx)]
                cross = region.intersection(line).length * scale
                alignment = abs(float(su @ u))
                if 0.1 < alignment < 0.99 and cross >= length * 0.8:
                    diags.append((row['source_path'], row['part']))
                if alignment < 0.025 and length >= 80 and (cross >= min(10, min(a['depth_mm'], b['depth_mm']) * 0.7)):
                    bars.append(float(np.array(line.centroid.coords[0]) @ u) * scale)
            stations = []
            for x in sorted(bars):
                if not stations or x - stations[-1] > 20:
                    stations.append(x)
            gaps = np.diff(stations)
            periodic = len(gaps) >= 4 and np.median(gaps) < 450 and (np.mean(abs(gaps - np.median(gaps)) <= 0.2 * np.median(gaps)) >= 0.8)
            evidence.update(opaque_fill_sources=opaque_hits, hatch_sources=sorted(set(hatch_hits)), black_diagonal_sources=sorted(set(diags)), source_curve_context_hits=len(curve_hits), bar_stations=stations)
            if opaque_hits or len(hatch_hits) >= 2 or len(set(diags)) >= 4:
                reasons.append('opaque_or_hatched_native_context')
            if curve_hits:
                reasons.append('native_swing_or_curve_context_requires_role_review')
            if periodic:
                reasons.append('periodic_native_screen_bars')
        record = {'profile_components': [a['component_id'], b['component_id']], 'profile_source_refs': [sorted(a['source_keys']), sorted(b['source_keys'])], 'link_source_refs': [[q['source_path'], q['part'], q['source_segment']] for q in links], 'passed_native_profile_connection_evidence': not reasons, 'reasons': reasons, 'evidence': evidence}
        audits.append(record)
        if not reasons:
            parts = []
            for profile in (a, b):
                parts.extend(profile['native_parts'])
            parts.extend(({**q, 'points': [list(p) for p in q['points']]} for q in aliases))
            accepted.append({**record, 'parts': parts, 'status': 'source_mirrored_profiles_single_native_link_infill_unknown', 'window_unit_confirmed': False, 'glass_material_confirmed': False, 'fixed_vs_operable_role': None, 'new_geometry_or_gap_filling': False, 'native_context_hull_exported': False})
    return {'accepted': accepted, 'audits': audits, 'engineering_acceptance': False, 'quantity_release_allowed': False}
