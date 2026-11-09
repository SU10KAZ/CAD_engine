"""Native interval adapter for source-only profile-connection review evidence."""
from native_interval_adapter import normalize_view

class OwnershipBlocked(ValueError):
    pass

def bind(evidence, strokes, legacy_layers):
    claims = []
    for item in evidence['accepted']:
        owner = 'PROFILE_CONNECTION_' + ':'.join(item['profile_components'])
        for part in item['parts']:
            claims.append({**part, 'owners': [owner]})
    if not claims:
        return {'source_profile_panel_review_parts': [], 'source_profile_panel_references': [], 'ledger': None}
    ledger = normalize_view(claims, legacy_layers, strokes, supplemental_layer='source_profile_panel_review_parts')
    if ledger['legacy_conflicts']:
        raise OwnershipBlocked('Existing positive native ownership conflict')
    rows = []
    for atom in ledger['supplemental']:
        ref = atom['references'][0]
        rows.append({'points': atom['points'], 'source_path': ref['source_path'], 'part': ref['part'], 'source_segment': ref['source_segment'], 'source_references': atom['references'], 'owners': atom['owners'], 'native_ink_only': True, 'invented_closing_edges': False, 'system': 'source_mirrored_profiles_single_native_link_infill_and_role_unknown'})
    return {'source_profile_panel_review_parts': rows, 'source_profile_panel_references': ledger['covered_by_legacy'], 'ledger': ledger, 'engineering_acceptance': False, 'quantity_release_allowed': False, 'window_unit_count': None}
