"""Source-only candidate layers for an explicitly registered upload review."""

import json
import math
import re

from shapely.geometry import LineString, MultiPoint, Point, box, shape
from shapely.ops import unary_union

from ground_floor_glazing import enrich as find_local_glazing
from native_interval_adapter import normalize_view
from source_architectural_review import detect, open_review_scope, reconcile


def load_feedback(path, digest, summary, page, view):
    from hashlib import sha256

    raw = path.read_bytes()
    feedback = json.loads(raw)
    if (sha256(raw).hexdigest() != digest
            or (feedback['source_sha256'], feedback['pdf_page'], feedback['view']) != (summary['source_sha256'], page, view)
            or feedback['engineer_acceptance'] or feedback['quantity_release_allowed']):
        raise ValueError('Upload review scope does not match its immutable source export')
    return feedback


def _owned_lines(rows, legacy, strokes, layer):
    if not rows:
        return []
    ledger = normalize_view(rows, legacy, strokes, supplemental_layer=layer)
    if ledger['legacy_conflicts']:
        raise ValueError('Existing source ink has ambiguous ownership in ' + layer)
    return _emitted_lines(ledger)


def _emitted_lines(ledger):
    return [{'points': atom['points'], 'owners': atom['owners'],
             'source_references': atom['references'], 'display_owner': atom['display_owner'],
             'native_ink_only': True, 'invented_closing_edges': False}
            for atom in ledger['supplemental']]


def _window_lines(data, strokes, legacy):
    if any(data.get(key) for key in ('window_profiles', 'ground_floor_glazing_profiles', 'stepped_glazing_profiles')):
        return []
    trial = find_local_glazing({**data, 'summary': dict(data['summary'])}, strokes)
    supported = {q['id'] for q in trial['ground_floor_glazing_assemblies']
                 if q['facade_context'] == 'facade_two_sided'
                 and max(q['support_distances_mm']) <= 1
                 and {tuple(side) for side in q['side_probes']} == {('inside',)*5, ('outside',)*5}}
    rows = []
    for row in trial['ground_floor_glazing_profiles']:
        owners = [owner for owner in row['owners'] if owner in supported]
        if owners:
            source_path, part = row['source_parts'][0]
            rows.append({**row, 'source_path': source_path, 'part': part, 'owners': owners})
    return _owned_lines(rows, legacy, strokes, 'local_facade_glazing_profiles')


def _facade_candidates(data, scale):
    if data.get('cladding') or data.get('facade_review_candidates'):
        return []
    insulation = unary_union([shape(q['geometry']) for q in data['insulation']])
    structure = unary_union([shape(q['geometry']) for k in ('masonry', 'monolith') for q in data[k]])
    result = []
    for row in data['cladding_reference']:
        region = shape(row['geometry'])
        if region.geom_type != 'Polygon' or not region.is_valid or region.interiors:
            continue
        rectangle = region.minimum_rotated_rectangle
        if rectangle.area == 0 or region.area / rectangle.area < .98:
            continue
        corners = list(rectangle.exterior.coords)
        length, a, b = max((math.dist(a,b),a,b) for a,b in zip(corners,corners[1:]))
        width = rectangle.area/length
        if not 3 <= width*scale <= 120 or length*scale < 150 or length/width < 3:
            continue
        ux,uy = (b[0]-a[0])/length,(b[1]-a[1])/length
        x,y = region.centroid.coords[0]
        samples = []
        for side in (-1,1):
            distance = side*(width/2+30/scale)
            samples.append([Point(x+along*ux-distance*uy,y+along*uy+distance*ux)
                            for along in ((i-4)*length/10 for i in range(9))])
        insulated = [sum(insulation.covers(point) for point in side) for side in samples]
        if max(insulated) < 8 or min(insulated) > 0:
            continue
        outer = samples[insulated.index(0)]
        if any(structure.covers(point) for point in outer):
            continue
        result.append({'source_path': row['source_path'], 'points': list(region.exterior.coords),
                       'geometry': row['geometry'], 'geometry_source': 'native_facade_fill_with_one_sided_insulation',
                       'category_status': 'requires_review', 'candidate_types': ['opaque_facade_infill','facade_cladding'],
                       'material': None, 'quantity_release_allowed': False})
    return result


def find_technical_niche_parts(strokes, spans, scale):
    """Find source-closed repeated rectangles near an explicit technical niche label."""
    tags = [box(*span['bbox']) for span in spans
            if re.fullmatch(r'техническ(?:ая|ие)\s+(?:ниш[аи]|лоджи[яи])',
                            ' '.join(span['text'].lower().split()))]
    if not tags:
        return []
    candidates = {0: [], 1: []}
    for row in strokes:
        if not row.get('closed'):
            continue
        points = [tuple(p) for p in row['points']]
        if len(points) == 5 and points[0] == points[-1]:
            points.pop()
        if len(points) != 4:
            continue
        xs = sorted({p[0] for p in points})
        ys = sorted({p[1] for p in points})
        if len(xs) != 2 or len(ys) != 2 or len(set(points)) != 4:
            continue
        if any(a[0] != b[0] and a[1] != b[1] for a,b in zip(points,points[1:]+points[:1])):
            continue
        extent = ((xs[1]-xs[0])*scale, (ys[1]-ys[0])*scale)
        axis = int(extent[1] > extent[0])
        if not 175 <= extent[axis] <= 225 or not 60 <= extent[1-axis] <= 100:
            continue
        center = ((xs[0]+xs[1])/2, (ys[0]+ys[1])/2)
        candidates[axis].append((center[axis],center[1-axis],points,row))
    result = []
    for axis, rows in candidates.items():
        columns = []
        for entry in sorted(rows, key=lambda q:q[:2]):
            if columns and (entry[0]-columns[-1][0][0])*scale <= 1:
                columns[-1].append(entry)
            else:
                columns.append([entry])
        for column in columns:
            for run in _station_runs(column, scale):
                envelope = box(*MultiPoint([p for _,_,pts,_ in run for p in pts]).bounds)
                if min(tag.distance(envelope) for tag in tags)*scale > 1200:
                    continue
                for _,_,pts,row in run:
                    result.append({'points':pts+pts[:1],'source_path':row['source_path'],
                                   'part':row['part'],'role':'technical_niche_source_pattern'})
    return result


def _station_runs(column, scale):
    by_station = {}
    for row in sorted(column, key=lambda q:q[1]):
        if by_station and (row[1]-next(reversed(by_station)))*scale <= 1:
            continue
        by_station[row[1]] = row
    runs = []
    for position, row in by_station.items():
        if runs and (position-runs[-1][-1][1])*scale <= 1500:
            runs[-1].append(row)
        else:
            runs.append([row])
    return [run for run in runs if sum(245 <= (b[1]-a[1])*scale <= 255
                                      for a,b in zip(run,run[1:])) >= 4]


def _compact_attached_wall_lines(data, inventory, strokes, feedback, covered, scale):
    """A true shared source wall face can independently support a compact detail."""
    from shared_native_review import ink_proof, missing_stats
    from short_native_review import Evidence
    from source_architectural_review import native_ink

    remaining = [(q['id'], box(*q['bbox_pdf_display_pt'])) for q in feedback['errors']
                 if q['status']=='open' and q['error_type']=='missing_wall' and q['id'] not in covered]
    host = unary_union([shape(q['geometry']) for key in ('monolith','masonry') for q in data[key]])
    outline = host.boundary
    evidence = Evidence(strokes,scale)
    rows, proofs = [], []
    for source in inventory:
        failures = set(source['eligibility_failures'])
        if (not failures or not failures <= {'insufficient_local_independent_hatches','no_independent_real_source_anchor'}
                or not source['local_independent_hatch_parts']):
            continue
        body = shape(source['geometry'])
        shared = body.boundary.intersection(outline)
        if shared.length*scale < 40 or body.intersection(host).area > 0:
            continue
        printed, refs = ink_proof(body.boundary,evidence)
        _, fraction, gap = missing_stats(body.boundary,unary_union([printed,shared.buffer(.75/scale)]),scale)
        if fraction < .98 or gap > 10:
            continue
        issues = [issue for issue,region in remaining if body.intersection(region).area > 0]
        if not issues:
            continue
        source_path, component = source['source_key']
        row = {'source_path':source_path,'native_component_index':component,
               'native_geometry':source['geometry'],'geometry':source['geometry'],
               'source_boundary_parts':sorted(refs),'source_hatch_parts':source['local_independent_hatch_parts'],
               'evidence_variant':'compact_exact_native_attachment'}
        ink = native_ink(row,strokes,scale)
        if not ink:
            continue
        rows.extend({**item,'owners':issues} for item in ink)
        proofs.append({'source_path':source_path,'native_component_index':component,'open_review_issue_ids':issues,
                       'exact_shared_host_face_mm':shared.length*scale,'boundary_support_fraction':fraction,
                       'maximum_unwitnessed_gap_mm':gap,'local_hatch_source_parts':source['local_independent_hatch_parts'],
                       'source_support_used_for_proof_only':True})
    return rows, proofs


def enrich(data, fills, strokes, spans, feedback):
    scale = data['summary']['mm_per_pdf_point']
    crop = box(*data['summary']['crop_pdf_display_pt'])
    found, diagnostics = detect(fills, strokes, scale, spans, crop=crop)
    scoped = open_review_scope(found, [q for q in feedback['errors'] if q['error_type']=='missing_wall'])
    review = reconcile(scoped, diagnostics, data, strokes, pdf_page=feedback['pdf_page'],
                       source_sha256=feedback['source_sha256'])
    legacy = {key: data.get(key, []) for key in ('window_profiles', 'ground_floor_glazing_profiles',
              'stepped_glazing_profiles', 'facade_subsystem_profiles', 'screens', 'display_shared',
              'wall_contours', 'door_lines', 'gate_lines')}
    windows = _window_lines(data, strokes, legacy)
    technical = _owned_lines(find_technical_niche_parts(strokes, spans, scale),
                             {**legacy, 'local_facade_glazing_profiles': windows}, strokes, 'technical_niche_review')
    wall_rows = [{**ink, 'owners': row['open_review_issue_ids']}
                 for row in review['architectural_source_candidates'] for ink in row['display_native_ink']]
    wall = _owned_lines(wall_rows, {**legacy, 'local_facade_glazing_profiles': windows,
                                   'technical_niche_review': technical}, strokes, 'source_wall_review')
    remaining_ink, attachment_proofs = _compact_attached_wall_lines(
        data, diagnostics['variants']['native_filled_body']['inventory'], strokes, feedback,
        {issue for row in wall for issue in row['owners']}, scale)
    compact_ledger = normalize_view(remaining_ink, {**legacy, 'local_facade_glazing_profiles': windows,
        'technical_niche_review': technical, 'source_wall_review': wall}, strokes, supplemental_layer='compact_wall_review')
    compact_wall = _emitted_lines(compact_ledger)
    # Any disputed interval already belongs to the old layers. Keep its
    # claims in the receipt and export only the independently new atoms.
    wall = wall + compact_wall
    review['architectural_source_candidate_diagnostics'].update(CAD_modified=bool(wall),
        compact_attached_wall_proofs=attachment_proofs,
        compact_legacy_claim_conflicts=compact_ledger['legacy_conflicts'])
    data.update(review, local_facade_glazing_profiles=windows, technical_niche_review=technical,
        source_wall_review=wall, compact_attached_wall_review=compact_wall)
    if not data.get('facade_review_candidates'):
        data['facade_review_candidates'] = _facade_candidates(data, scale)
    data['summary']['upload_source_review'] = {
        'window_native_parts': len(windows), 'technical_niche_native_parts': len(technical),
        'source_wall_native_parts': len(wall), 'facade_candidate_fills': len(data['facade_review_candidates']),
        'material_confirmed': False, 'quantity_release_allowed': False,
    }
    return data
