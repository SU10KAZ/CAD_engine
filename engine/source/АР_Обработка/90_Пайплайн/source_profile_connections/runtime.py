"""Two-phase, source-first runtime for unknown framed profile connections."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import pipeline as p
from shapely.geometry import LineString
from shapely.strtree import STRtree

from .cycles import graph_sections
from .contacts import detect_rail_contacts
from .evidence import certify
from .ownership import bind
from .physical_inventory import physical_legacy_inventory, inventory_contract
from .render_coverage import apply_render_coverage
from .actual_scene import capture, native_inventory
from .pdf_source import SourceBindingError, coordinate_precision_mm, file_source_sha256, prove_pdf_intervals

FAMILY = 'native-single-link-profile-connections-v1'
UNKNOWN_CLASS = 'unknown_framed_profile_connection'
CAD_KEY = 'qa_profile_connections'
CAD_LAYER = 'QA_ПРОФИЛЬНЫЕ_СВЯЗИ_НЕИЗВЕСТНОЕ_ЗАПОЛНЕНИЕ'
LEGACY_LAYERS = ('window_profiles', 'ground_floor_glazing_profiles',
                 'stepped_glazing_profiles', 'facade_subsystem_profiles',
                 'screens', 'display_shared', 'wall_contours', 'door_lines')


def review_enabled(run_flag=False, view_flag=False):
    """Activation policy is caller metadata, never a source/page recognition rule."""
    if type(run_flag) is not bool or type(view_flag) is not bool:
        raise SourceBindingError('Run and view profile review capabilities must be boolean')
    return run_flag and view_flag


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PreparedConnections:
    binding: dict
    evidence: dict
    source_strokes: list
    pdf_operator_proofs: list
    contact_diagnostics: dict


def detect_native(strokes, fills, hatches, elements, *, scale, page_rect):
    """Pure source facts only; no historical/core dataset is an argument."""
    import door_detector as dd
    precision = coordinate_precision_mm(page_rect, scale)
    doors = dd.detect(elements)
    excluded = {tuple(part['source']) for door in doors for part in door.get('components', [])}
    arc_keys = {element.key for element in elements if dd.circle_arc(element)}
    excluded |= arc_keys
    curves = [row for row in strokes if (row['source_path'], row['part']) in arc_keys]
    sections = graph_sections(strokes, scale, excluded)
    groups, contacts = detect_rail_contacts(strokes, sections, scale, precision, excluded)
    evidence = certify(groups, sections, strokes, fills, hatches, scale, precision, curves)
    contacts = {**contacts, 'native_complex_profile_cycles': len(sections),
                'source_contact_precision_mm': precision,
                'excluded_native_source_parts': len(excluded)}
    return evidence, contacts


def prepare_from_pdf(page, crop, *, scale, scale_status, source_sha256,
                     source_view, enabled=False):
    """Read fresh file-bound PDF before core recognition/comparison.

    Disabled is a strict no-op: no extraction, source hashing, or output fields.
    Activation is explicit per run; it does not follow filenames or page IDs.
    """
    if type(enabled) is not bool:
        raise SourceBindingError('Source profile connection activation must be boolean')
    if not enabled:
        return None
    if (not isinstance(source_sha256, str) or len(source_sha256) != 64
            or file_source_sha256(page) != source_sha256):
        raise SourceBindingError('Native PDF SHA does not match the run binding')
    if type(source_view) is not int or source_view < 1:
        raise SourceBindingError('A positive source view binding is required')
    rectangle = p.fitz.Rect(crop)
    if (not all(math.isfinite(v) for v in crop) or rectangle.is_empty
            or not page.rect.contains(rectangle)):
        raise SourceBindingError('Invalid native displayed source crop')
    coordinate_precision_mm(page.rect, scale)
    from architectural_geometry import source_strokes
    from architecture_audit import source_inventory
    import door_detector as dd
    drawings = page.get_drawings()
    strokes = source_strokes(page, crop)
    fills, hatches, errors = source_inventory(page, drawings, rectangle, scale)
    if errors:
        raise SourceBindingError('Native fill extraction errors require source review')
    elements = dd.extract_elements(page, drawings, rectangle, scale)
    evidence, contacts = detect_native(strokes, fills, hatches, elements,
                                       scale=scale, page_rect=page.rect)
    proofs = prove_pdf_intervals(page, drawings, evidence, scale)
    binding = {'source_sha256': source_sha256, 'pdf_page': page.number + 1,
               'source_view': source_view, 'crop_pdf_display_pt': list(crop),
               'mm_per_pdf_point': scale, 'calibration_status': scale_status,
               'coordinate_frame': 'native_pdf_display_pt', 'family': FAMILY}
    return PreparedConnections(binding, evidence, strokes, proofs, contacts)


def _legacy(data, scene):
    return native_inventory(data, capture(scene))


def _assert_no_positive_overlap(new_rows, old_rows, *, self_check=False):
    """Exact ink assertion; any broad-phase padding is arithmetic, not geometry."""
    old = [LineString(row['points']) for row in old_rows]
    tree = STRtree(old)
    for index, row in enumerate(new_rows):
        line = LineString(row['points'])
        magnitude = max(1., *(abs(v) for point in row['points'] for v in point))
        candidates = tree.query(line.buffer(16 * math.ulp(magnitude)))
        for candidate in candidates:
            candidate = int(candidate)
            if self_check and candidate <= index:
                continue
            if line.intersection(old[candidate]).length > 0:
                raise SourceBindingError('Positive physical ink overlap requires ownership review')


def attach_to_data(data, prepared, *, scene=None):
    """Bind to final core only after source detection; never rewrite core owners."""
    if prepared is None:
        return data
    if scene is None:
        raise SourceBindingError('Actual configured Scene is required for post-detection reconciliation')
    snapshot = capture(scene)
    summary = data['summary']
    for key in ('source_sha256', 'pdf_page', 'source_view', 'crop_pdf_display_pt', 'mm_per_pdf_point'):
        if summary.get(key) != prepared.binding[key]:
            raise SourceBindingError('Core/source profile connection binding mismatch: ' + key)
    if summary.get('calibration_status') != prepared.binding['calibration_status']:
        raise SourceBindingError('Core/source scale status mismatch')
    legacy = native_inventory(data, snapshot)
    core_digest = _digest({'native_inventory': legacy, 'actual_configured_scene': snapshot['digest']})
    evidence_digest = _digest({'binding': prepared.binding, 'evidence': prepared.evidence})
    previous = data.get('source_profile_connection_review')
    if previous is not None:
        if (previous.get('evidence_digest') != evidence_digest
                or previous.get('core_digest') != core_digest
                or previous.get('physical_rows_digest') != _digest(data.get('source_profile_panel_review_parts', []))
                or previous.get('render_covered_rows_digest') != _digest(data.get('source_profile_panel_render_covered_intervals', []))):
            raise SourceBindingError('Existing profile connection review needs a fresh core binding')
        return data
    if any(row.get('evidence_family') == FAMILY for row in data.get('source_profile_panel_review_parts', [])):
        raise SourceBindingError('Existing profile connection rows have no source metadata')
    owned = bind(prepared.evidence, prepared.source_strokes, legacy)
    new_rows = [{**row, 'evidence_family': FAMILY, 'element_class': UNKNOWN_CLASS}
                for row in owned['source_profile_panel_review_parts']]
    _assert_no_positive_overlap(new_rows, new_rows, self_check=True)
    _assert_no_positive_overlap(new_rows, [row for rows in legacy.values() for row in rows])
    # Keep the native ledger intact. Derived material boundaries are a
    # separate representation namespace, never fake native source owners.
    full_native_rows = new_rows
    for row, atom in zip(full_native_rows, (owned['ledger'] or {}).get('supplemental', [])):
        row['display_owner'] = atom['display_owner']
        row['claims'] = atom['claims']
    routed = apply_render_coverage({'display_native_ink': full_native_rows}, snapshot, prepared.source_strokes)
    new_rows = routed['display_native_ink']
    render_covered = list(data.get('source_profile_panel_render_covered_intervals', [])) + routed['render_covered_native_intervals']
    physical = list(data.get('source_profile_panel_review_parts', [])) + new_rows
    references = list(data.get('source_profile_panel_references', [])) + [
        {**row, 'evidence_family': FAMILY, 'element_class': UNKNOWN_CLASS}
        for row in owned['source_profile_panel_references']]
    metadata = {'schema': FAMILY, 'enabled': True, 'element_class': UNKNOWN_CLASS,
                'source_binding': prepared.binding, 'evidence_digest': evidence_digest,
                'core_digest': core_digest, 'physical_rows_digest': _digest(physical),
                'render_covered_rows_digest': _digest(render_covered),
                'native_owned_rows_digest': _digest(owned['source_profile_panel_review_parts']),
                'new_native_owned_intervals': len(full_native_rows),
                'render_covered_intervals': len(routed['render_covered_native_intervals']),
                'native_render_coverage_policy': routed['native_render_coverage_policy'],
                'source_connections': len(prepared.evidence['accepted']),
                'new_physical_intervals': len(new_rows),
                'existing_owner_references': len(owned['source_profile_panel_references']),
                'original_pdf_operator_edges_verified': len(prepared.pdf_operator_proofs),
                'native_pdf_operator_proofs': prepared.pdf_operator_proofs,
                'contact_diagnostics': prepared.contact_diagnostics,
                'source_evidence': [{key: value for key, value in case.items() if key != 'parts'}
                                    for case in prepared.evidence['accepted']],
                'interval_ownership': owned['ledger'],
                'physical_inventory_contract': {'authority':'actual configured Scene',
                    'provenance_pool_only':inventory_contract(), 'metadata_flags_do_not_override_actual_rendering':True},
                'actual_configured_scene_sha256':snapshot['digest'],
                'actual_entity_counts':{key:{kind:sum(e['layer']==key and e['kind']==kind for e in snapshot['entity_inventory'])
                    for kind in ('line','polygon')} for key in snapshot['active_layers']},
                'actual_active_layers':snapshot['active_layers'],
                'physical_inventory_rows': {key: len(rows) for key, rows in legacy.items()},
                'active_native_alias_provenance': [
                    {'logical_layer':key,'physical_alias_records':row['physical_alias_records']}
                    for key,rows in legacy.items() for row in rows
                    if len(row.get('physical_alias_records',[]))>1],
                'window_unit_count': None, 'glass_material_confirmed': False,
                'fixed_or_operable_role_confirmed': False,
                'engineering_acceptance': False, 'quantity_release_allowed': False}
    return {**data, 'summary': {**summary,
                              'unknown_profile_connections': metadata['source_connections'],
                              'unknown_profile_connection_intervals': len(new_rows)},
            'source_profile_panel_review_parts': physical,
            'source_profile_panel_references': references,
            'source_profile_panel_render_covered_intervals': render_covered,
            'source_profile_connection_review': metadata}


def with_cad_style(styles):
    result = dict(styles)
    value = ('Исходные профильные связи: заполнение и роль неизвестны',
             (165, 91, 0), CAD_LAYER, 30)
    if CAD_KEY in result and result[CAD_KEY] != value:
        raise SourceBindingError('Conflicting diagnostic CAD layer definition')
    result[CAD_KEY] = value
    return result


def populate_review_scene(scene, data):
    metadata = data.get('source_profile_connection_review')
    if not metadata or not metadata.get('enabled'):
        return
    if metadata.get('physical_rows_digest') and metadata['physical_rows_digest'] != _digest(data.get('source_profile_panel_review_parts', [])):
        raise SourceBindingError('Native display intervals changed after reconciliation')
    if metadata.get('render_covered_rows_digest') and metadata['render_covered_rows_digest'] != _digest(data.get('source_profile_panel_render_covered_intervals', [])):
        raise SourceBindingError('Actual representation proxies changed after reconciliation')
    if metadata.get('actual_configured_scene_sha256') and capture(scene)['digest'] != metadata['actual_configured_scene_sha256']:
        raise SourceBindingError('Configured Scene changed after native routing')
    if CAD_KEY not in scene.layers:
        raise SourceBindingError('Diagnostic profile connection CAD layer is missing')
    rows = [row for row in data.get('source_profile_panel_review_parts', [])
            if row.get('evidence_family') == FAMILY]
    if any(row.get('native_ink_only') is not True or row.get('invented_closing_edges') is not False
           or row.get('element_class') != UNKNOWN_CLASS for row in rows):
        raise SourceBindingError('Unproved diagnostic profile connection scene geometry')
    # Interval ownership has already coalesced physical ink. Do not drop small
    # genuine intervals through the generic scene display-length threshold.
    lines = [LineString(row['points']) for row in rows]
    if any(line.is_empty or line.length <= 0 for line in lines):
        raise SourceBindingError('Empty native profile connection interval')
    layer = scene.layers[CAD_KEY]
    if layer['polygons']:
        raise SourceBindingError('Unknown profile connections cannot create material polygons')
    layer['lines'] = lines
    layer['line_tree'] = STRtree(lines)


def install_review_scene(scene, data, styles):
    """Add only the new QA layer after binding to the final configured Scene."""
    if not data.get('source_profile_connection_review', {}).get('enabled'):
        return styles
    import full_plan_pass as fp
    if styles != fp.STYLES:
        raise SourceBindingError('Supplied styles differ from the actual configured renderer')
    result = with_cad_style(styles)
    scene.layers.setdefault(CAD_KEY, {'polygons': [], 'lines': [],
        'polygon_tree': STRtree([]), 'line_tree': STRtree([])})
    populate_review_scene(scene, data)
    return result
