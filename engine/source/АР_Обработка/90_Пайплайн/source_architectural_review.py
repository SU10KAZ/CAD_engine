"""Unknown native architectural evidence, separate from the accepted material core.

Detection accepts only fresh PDF vectors and calibration. Reconciliation happens
after detection; previous material geometry is comparison input at that stage.
No inferred edge, material, nominal width, room barrier or CAD body is emitted.
"""
import copy
import hashlib
import json
from shapely import get_parts
from shapely.geometry import LineString, box, mapping, shape
from shapely.ops import unary_union
from short_native_review import detect as detect_short
from shared_native_review import detect as detect_shared
from source_native_joint_network import detect as detect_network,source_segment_provenance
from native_filled_body_review import detect as detect_filled_body
from native_certified_interval_adapter import normalize_candidate_ink,display_ink_for_owner
from native_body_context_intervals import collect_context_intervals
from native_physical_legacy_inventory import physical_legacy_inventory
from native_render_correspondence import annotate_render_correspondence

CANDIDATES = 'architectural_source_candidates'
REFERENCES = 'architectural_source_candidate_references'
DIAGNOSTICS = 'architectural_source_candidate_diagnostics'
FIELDS = (CANDIDATES, REFERENCES, DIAGNOSTICS)
VOLATILE_SUMMARY = {'engine_manifest_sha256', 'dataset_id', 'architecture_version', 'analysis_version'}


def digest_value(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def core_digest(data):
    core = {k: v for k, v in data.items() if k not in FIELDS}
    core['summary'] = {k: v for k, v in core['summary'].items() if k not in VOLATILE_SUMMARY}
    return digest_value(core)


def detect(fills, strokes, scale, spans=(), *, crop=None):
    """Run general source rules before consulting a previous result."""
    short, short_diag = detect_short(fills, strokes, scale)
    shared, shared_diag = detect_shared(fills, strokes, scale, spans)
    network, network_diag = detect_network(fills, strokes, scale, spans)
    # Source-bound view crop is required to enable the new native-body tier.
    # The old API/default retains all prior rules for existing callers.
    filled_body,filled_body_diag = detect_filled_body(fills,strokes,scale,spans,crop,include_provenance=False) if crop is not None else ([],{'enabled':False})
    native = {(row['source_path'], index): g
              for row in fills for index, g in enumerate(get_parts(shape(row['geometry'])))
              if g.geom_type == 'Polygon'}
    owners = {}
    # Shared proof is the stronger primary explanation when both variants find
    # the same native component. Every independent proof remains in provenance.
    for variant, proposals in [('short', short), ('shared', shared)]:
        for proposal in proposals:
            key = proposal['source_path'], proposal['native_component_index']
            g = native[key]
            row = copy.deepcopy(proposal)
            row['native_geometry'] = mapping(g)
            row['evidence_variant'] = variant
            row['detector_geometry'] = row.pop('geometry')
            row['detector_evidence'] = []
            if key in owners:
                previous = owners[key]
                row['detector_evidence'] = previous['detector_evidence'] + [{
                    'variant': previous['evidence_variant'],
                    'template_id': previous['template_id'],
                    'source_hatch_parts': previous['source_hatch_parts'],
                    'source_boundary_parts': previous['source_boundary_parts'],
                    'detector_geometry': previous['detector_geometry']}]
            owners[key] = row
    # The new rule supplements independently proven whole native components.
    # Existing primary source explanations are retained; never replace old ink.
    for proposal in network:
        key = proposal['source_path'], proposal['native_component_index']
        if key in owners:
            continue
        g = native[key]
        if shape(proposal['geometry']).symmetric_difference(g).area != 0:
            raise ValueError('Native network proposal changed source geometry')
        row = copy.deepcopy(proposal)
        row['native_geometry'] = mapping(g)
        row['evidence_variant'] = 'native_joint_network'
        row['detector_geometry'] = row.pop('geometry')
        row['detector_evidence'] = []
        owners[key] = row
    for proposal in filled_body:
        key = proposal['source_path'],proposal['native_component_index']
        if key in owners:continue
        g = native[key]
        if shape(proposal['geometry']).symmetric_difference(g).area != 0:
            raise ValueError('Native filled body changed source geometry')
        row = copy.deepcopy(proposal)
        row.update(native_geometry=mapping(g),evidence_variant='native_filled_body',detector_evidence=[])
        row['detector_geometry'] = row.pop('geometry')
        owners[key] = row
    context = collect_context_intervals([r for r in owners.values() if r['evidence_variant']=='native_filled_body'],strokes)
    for item in context:
        owners[item['source_path'],item['native_component_index']]['native_context_intervals'] = item['native_context_intervals']
    rejected = []
    for variant, diagnostics in [('short', short_diag), ('shared', shared_diag)]:
        for refusal in diagnostics['rejected_components']:
            item = copy.deepcopy(refusal)
            item['native_component_index'] = item.pop('component')
            key = item['source_path'], item['native_component_index']
            if key in owners:
                continue
            item.update(evidence_variant=variant, status='REJECTED', material=None,
                        quantity_release_allowed=False)
            rejected.append(item)
    return list(owners.values()), {
        'variants': {'short': short_diag, 'shared': shared_diag, 'native_joint_network': network_diag, 'native_filled_body': filled_body_diag},
        'rejected_components': rejected,
        'source_only_detection': True,
        'previous_geometry_used_for_detection': False,
        'detector_candidate_count': len(owners)}


def native_ink(row, strokes, scale):
    """Only actual source intervals within the full native component.

    Never stroke the polygon boundary: a shared fill boundary may have no ink.
    Intersection can shorten a real source line, but cannot create a cap or a
    new closing edge. Source key, complete part and interval are retained.
    """
    if row.get('evidence_variant')=='native_filled_body':
        if 'source_segment_provenance' not in row:
            refs=set(map(tuple,row['source_boundary_parts']))
            refs.update((v['source_path'],v['extracted_part']) for v in row['proof']['local_body_evidence']['local_hatch_aliases'])
            row['source_segment_provenance']=source_segment_provenance(shape(row['native_geometry']),strokes,refs,scale)
        return [{'source_path':q['source_path'],'part':q['part'],'source_segment':q['segment_index'],
                 'points':q['points'],'source_part_points':q['source_part_points'],
                 'geometry_source':'actual_native_stroke_interval','new_closing_edge':False}
                for q in row['source_segment_provenance']['actual_native_ink_intervals']]
    g = shape(row['native_geometry'])
    refs = {tuple(k) for k in row['source_hatch_parts'] + row['source_boundary_parts']}
    refs.update(tuple(k) for k in row.get('explicit_closed_source_outline_parts', []))
    out = []
    for source in strokes:
        key = source['source_path'], source['part']
        if key not in refs:
            continue
        line = LineString(source['points'])
        for part in get_parts(line.intersection(g)):
            minimum = 0 if row.get('evidence_variant') == 'native_joint_network' else .1
            if part.geom_type != 'LineString' or part.length * scale <= minimum:
                continue
            out.append({'source_path': key[0], 'part': key[1],
                        'points': [list(q) for q in part.coords],
                        'source_part_points': source['points'],
                        'geometry_source': 'actual_native_stroke_interval',
                        'new_closing_edge': False})
    return out


def open_review_scope(proposals, issues):
    """Select whole native components only after the full source detection.

    Review boxes choose inspection scope; they never clip or create a source
    component, justify a missing boundary, or assign a material.
    """
    opened = [(q['id'], box(*q['bbox_pdf_display_pt'])) for q in issues if q['status'] == 'open']
    selected = []
    for proposal in proposals:
        g = shape(proposal['native_geometry'])
        ids = [uuid for uuid, region in opened if g.intersection(region).area > 0]
        if ids:
            selected.append({**proposal, 'open_review_issue_ids': ids})
    return selected


def reconcile(proposals, diagnostics, core, strokes, *, pdf_page, source_sha256):
    """Assign one owner against the saved core, with no new material geometry."""
    scale = core['summary']['mm_per_pdf_point']
    existing = unary_union([shape(row['geometry']) for layer in ('monolith', 'masonry', 'insulation')
                            for row in core.get(layer, [])])
    candidates, references = [], []
    for proposal in proposals:
        row = copy.deepcopy(proposal)
        g = shape(row['native_geometry'])
        covered = g.intersection(existing)
        missing = g.difference(existing)
        covered_mm2, missing_mm2 = covered.area * scale**2, missing.area * scale**2
        row.update(pdf_page=pdf_page, source_pdf_sha256=source_sha256,
                   material=None, nominal_width_mm=None, material_confirmed=False,
                   engineer_approved=False, export_to_masonry=False,
                   quantity_release_allowed=False, status='REQUIRES_REVIEW',
                   covered_core_area_mm2=covered_mm2, uncovered_area_mm2=missing_mm2,
                   coverage_comparison_scope='saved_monolith_masonry_insulation_only',
                   display_native_ink=[], proofs=row.get('proofs', []))
        if missing_mm2 <= .01:
            row.update(ownership='reference_only', geometry=None)
            references.append(row)
        elif covered_mm2 > .01:
            # The residual is diagnostic trace only. In particular its cut
            # boundary must never become a fabricated physical wall edge.
            row.update(ownership='partial_reference', geometry=None,
                       uncovered_geometry=mapping(missing))
            references.append(row)
        else:
            row.update(ownership='full_new_native', geometry=mapping(g),
                       display_native_ink=native_ink(row, strokes, scale))
            candidates.append(row)
    # The new network rule retains even a subprecision REAL native interval.
    # Its query boundary pairs never become strokes or full-part ownership.
    from native_interval_adapter import normalize_view
    source_by_key = {(r['source_path'], r['part']): r for r in strokes}
    for row in candidates:
        if row.get('evidence_variant') != 'native_joint_network':
            continue
        legacy = {name: [r for r in core.get(name, []) if isinstance(r, dict)
                        and 'points' in r and any(k in r for k in ('source_path', 'source_parts', 'source_references'))]
                  for name in ('wall_contours', 'door_lines', 'window_profiles',
                               'ground_floor_glazing_profiles', 'stepped_glazing_profiles',
                               'facade_subsystem_profiles', 'screens', 'shared', 'display_shared')}
        legacy['other_architectural_source_review'] = [ink for other in candidates if other is not row
                                                       for ink in other.get('display_native_ink', [])]
        owner = f"native-review:{row['source_path']}:{row['native_component_index']}"
        inputs = [{**ink, 'owners': [owner]} for ink in row['display_native_ink']]
        ledger = normalize_view(inputs, legacy, strokes, supplemental_layer='architectural_source_review')
        displayed = []
        for atom in ledger['supplemental']:
            primary = atom['references'][0]
            native = source_by_key[primary['source_path'], primary['part']]
            displayed.append({'points': atom['points'], 'source_path': primary['source_path'],
                              'part': primary['part'], 'source_segment': primary['source_segment'],
                              'source_references': atom['references'], 'source_part_points': native['points'],
                              'source_width_pdf_pt': native.get('width_pdf_pt'),
                              'display_owner': atom['display_owner'], 'claims': atom['claims'],
                              'geometry_source': 'actual_native_stroke_interval', 'new_closing_edge': False,
                              'source_role': 'associated_native_ink_interval_not_material_boundary',
                              'whole_source_part_owned': False})
        row.update(display_native_ink=displayed, native_ink_interval_ownership=ledger,
                   black_outline_status='partial_or_unknown_not_implied_by_fill_boundary',
                   native_fill_boundary_is_diagnostic_not_a_new_black_stroke=True,
                   context_parts_are_referenced_not_whole_part_owned=True)
    filled = [r for r in candidates if r.get('evidence_variant')=='native_filled_body']
    if filled:
        legacy = physical_legacy_inventory(core)
        legacy['other_architectural_source_review'] = [ink for r in candidates if r not in filled
                                                     for ink in r.get('display_native_ink',[])]
        ledger = normalize_candidate_ink(filled,legacy,strokes)
        for row in filled:
            row.update(display_native_ink=display_ink_for_owner(ledger,row['source_path'],row['native_component_index'],strokes),
                       native_ink_interval_ownership=ledger,
                       black_outline_status='partial_or_unknown_not_implied_by_native_body',
                       native_fill_boundary_is_diagnostic_not_a_new_black_stroke=True,
                       context_parts_are_referenced_not_whole_part_owned=True)
            annotate_render_correspondence(row,core,strokes)
    diag = copy.deepcopy(diagnostics)
    diag.update(schema='native-architectural-source-review-v1',
                partial_coverage_policy='reference_only',
                source_only_phase_completed_before_core_comparison=True,
                core_comparison_sha256=core_digest(core),
                material_core_modified=False, CAD_modified=False,
                material_confirmed=False, quantity_release_allowed=False,
                counts={'full_new_native': len(candidates),
                        'partial_reference': sum(r['ownership'] == 'partial_reference' for r in references),
                        'reference_only': sum(r['ownership'] == 'reference_only' for r in references)})
    return {CANDIDATES: candidates, REFERENCES: references, DIAGNOSTICS: diag}
