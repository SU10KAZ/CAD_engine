from pathlib import Path
import sys, math, copy, unittest, collections
from shapely.geometry import Polygon, mapping, LineString
from shapely.affinity import affine_transform
from source_profile_connections.cycles import graph_sections
from source_profile_connections.contacts import detect_rail_contacts
from source_profile_connections.evidence import certify
from source_profile_connections.ownership import bind, OwnershipBlocked

def fixture():
    pts = [(-50, -75), (0, -75), (0, -65), (-40, -65), (-40, 65), (0, 65), (0, 75), (-50, 75), (-50, -75)]
    rows = []
    for j, poly in enumerate((pts, [(1000 - x, y) for x, y in pts])):
        for i, (a, b) in enumerate(zip(poly, poly[1:])):
            rows.append({'source_path': j * 100 + i + 1, 'part': 0, 'points': [list(a), list(b)], 'width_pdf_pt': 0})
    rows.append({'source_path': 1000, 'part': 0, 'points': [[-40, 0], [1040, 0]], 'width_pdf_pt': 0})
    return {'rows': rows, 'scale': 1, 'precision': 0.001, 'fills': [], 'hatches': [], 'source_curves': [], 'excluded': []}

def run(d):
    sections = graph_sections(d['rows'], d['scale'], d['excluded'])
    groups, _ = detect_rail_contacts(d['rows'], sections, d['scale'], d['precision'], d['excluded'])
    return certify(groups, sections, d['rows'], d['fills'], d['hatches'], d['scale'], d['precision'], d['source_curves'])

def transformed(d, angle, shift, factor, ids=0):
    d = copy.deepcopy(d)
    c, s = (math.cos(angle), math.sin(angle))
    matrix = [c * factor, -s * factor, s * factor, c * factor, *shift]

    def pt(a):
        return [(c * a[0] - s * a[1]) * factor + shift[0], (s * a[0] + c * a[1]) * factor + shift[1]]
    for row in d['rows'] + d['hatches'] + d['source_curves']:
        row['points'] = [pt(p) for p in row['points']]
        row['source_path'] += ids
        row['width_pdf_pt'] = row.get('width_pdf_pt', 0) * factor
    for fill in d['fills']:
        from shapely.geometry import shape
        fill['geometry'] = mapping(affine_transform(shape(fill['geometry']), matrix))
        fill['source_path'] += ids
    d['scale'] /= factor
    d['excluded'] = [(x + ids, y) for x, y in d['excluded']]
    return d

class FamilyTests(unittest.TestCase):

    def test_actual_profiles_and_one_native_link(self):
        d = fixture()
        before = copy.deepcopy(d)
        r = run(d)
        self.assertEqual(d, before)
        self.assertEqual(len(r['accepted']), 1)
        self.assertFalse(r['accepted'][0]['glass_material_confirmed'])
        self.assertFalse(r['accepted'][0]['new_geometry_or_gap_filling'])
        self.assertEqual(len(r['accepted'][0]['link_source_refs']), 1)

    def test_bare_line_and_two_plain_rectangles_are_not_profiles(self):
        d = fixture()
        d['rows'] = d['rows'][-1:]
        self.assertFalse(run(d)['accepted'])
        d = fixture()
        d['rows'] = []
        for j, x in enumerate((-50, 1000)):
            p = [(x, -75), (x + 50, -75), (x + 50, 75), (x, 75), (x, -75)]
            d['rows'] += [{'source_path': j * 10 + i, 'part': 0, 'points': [a, b]} for i, (a, b) in enumerate(zip(p, p[1:]))]
        d['rows'].append({'source_path': 999, 'part': 0, 'points': [[0, 0], [1000, 0]]})
        self.assertFalse(run(d)['accepted'])

    def test_missing_real_profile_edge_not_closed(self):
        d = fixture()
        d['rows'].pop(2)
        self.assertFalse(run(d)['accepted'])

    def test_tiny_actual_profile_gap_not_snapped(self):
        for gap in (1.0, 0.001, 1e-06):
            d = fixture()
            d['rows'][0]['points'][1][0] -= gap
            self.assertFalse(run(d)['accepted'])

    def test_detached_native_link_not_extended(self):
        d = fixture()
        d['rows'][-1]['points'][0][0] += 1
        self.assertFalse(run(d)['accepted'])

    def test_nonmirrored_real_profiles_not_repaired(self):
        d = fixture()
        for row in d['rows'][8:16]:
            row['points'] = [[x, y + 2] for x, y in row['points']]
        d['rows'][-1]['points'][1][1] += 2
        self.assertFalse(run(d)['accepted'])

    def test_opaque_native_context_rejected(self):
        d = fixture()
        d['fills'] = [{'source_path': 5000, 'fill': [0.5, 0.5, 0.5], 'geometry': mapping(Polygon([(0, -60), (1000, -60), (1000, 60), (0, 60)]))}]
        self.assertFalse(run(d)['accepted'])

    def test_gray_hatch_context_rejected(self):
        d = fixture()
        d['hatches'] = [{'source_path': 6000 + i, 'part': 0, 'points': [(100 + i * 100, -60), (160 + i * 100, 60)]} for i in range(2)]
        self.assertFalse(run(d)['accepted'])

    def test_black_diagonals_rejected(self):
        d = fixture()
        d['rows'] += [{'source_path': 6000 + i, 'part': 0, 'points': [(100 + i * 100, -60), (160 + i * 100, 60)]} for i in range(4)]
        self.assertFalse(run(d)['accepted'])

    def test_periodic_lamella_bars_rejected(self):
        d = fixture()
        d['rows'] += [{'source_path': 7000 + i, 'part': 0, 'points': [(x, -75), (x, 75)]} for i, x in enumerate(range(100, 901, 150))]
        self.assertFalse(run(d)['accepted'])

    def test_curve_or_swing_context_rejected(self):
        d = fixture()
        d['source_curves'] = [{'source_path': 8000, 'part': 0, 'points': [[100, 0], [140, 40], [200, 50]]}]
        self.assertFalse(run(d)['accepted'])

    def test_source_reserved_for_door_not_reclassified(self):
        for key in ((1000, 0), (3, 0)):
            d = fixture()
            d['excluded'] = [key]
            self.assertFalse(run(d)['accepted'])

    def test_nearby_parallel_context_line_not_borrowed_as_second_face(self):
        d = fixture()
        d['rows'].append({'source_path': 9999, 'part': 0, 'points': [[-40, 200], [1040, 200]]})
        r = run(d)
        self.assertEqual(len(r['accepted']), 1)
        self.assertEqual(r['accepted'][0]['link_source_refs'], [[1000, 0, 0]])
        self.assertFalse(any((q['source_path'] == 9999 for q in r['accepted'][0]['parts'])))

    def test_no_new_link_manufactured(self):
        d = fixture()
        d['rows'].pop()
        self.assertFalse(run(d)['accepted'])

    def test_color_is_not_material_or_source_ID_rule(self):
        d = fixture()
        for row in d['rows']:
            row['color'] = [0.66667] * 3
            row['source_path'] += 50000
        self.assertEqual(len(run(d)['accepted']), 1)

    def test_rotation_translation_coordinate_units_and_order(self):
        for angle, shift, factor in ((0.37, (200, 300), 1), (math.pi / 2, (5000, 2000), 0.1), (-0.27, (-150, 800), 10)):
            d = transformed(fixture(), angle, shift, factor, 34000)
            d['rows'].reverse()
            self.assertEqual(len(run(d)['accepted']), 1)
            out = bind(run(d), d['rows'], {})
            self.assertLessEqual(out['ledger']['checks']['length_error'], 1e-08)

    def test_native_output_is_interval_owned_once_with_aliases(self):
        d = fixture()
        d['rows'].append({**copy.deepcopy(d['rows'][-1]), 'source_path': 12345})
        r = run(d)
        self.assertEqual(len(r['accepted']), 1)
        out = bind(r, d['rows'], {})
        self.assertEqual(out['ledger']['checks']['length_error'], 0)
        refs = [ref for q in out['source_profile_panel_review_parts'] for ref in q['source_references']]
        self.assertTrue(any((q['source_path'] == 12345 for q in refs)))
        self.assertTrue(any((q['source_path'] == 1000 for q in refs)))

    def test_partial_existing_ownership_is_reference(self):
        d = fixture()
        r = run(d)
        legacy = {'window_profiles': [{'points': [[-40, 0], [500, 0]], 'source_parts': [[1000, 0]], 'owners': ['old']}]}
        before = copy.deepcopy(legacy)
        out = bind(r, d['rows'], legacy)
        self.assertEqual(before, legacy)
        self.assertTrue(out['source_profile_panel_references'])
        self.assertTrue(out['source_profile_panel_review_parts'])

    def test_fresh_native_source_required_for_physical_output(self):
        d = fixture()
        with self.assertRaises(ValueError):
            bind(run(d), [], {})

    def test_long_parent_source_exports_only_owned_profile_interval(self):
        d = fixture()
        d['rows'][7]['points'] = [[-50, 500], [-50, -75]]
        r = run(d)
        self.assertEqual(len(r['accepted']), 1)
        out = bind(r, d['rows'], {})
        pieces = [q for q in out['source_profile_panel_review_parts'] if any((x['source_path'] == 8 for x in q['source_references']))]
        self.assertTrue(pieces)
        self.assertTrue(all((-75 <= p[1] <= 75 for q in pieces for p in q['points'])))

    def test_existing_positive_overlap_fails_closed(self):
        d = fixture()
        q = {'points': [[-40, 0], [500, 0]], 'source_parts': [[1000, 0]], 'owners': ['old']}
        with self.assertRaises(OwnershipBlocked):
            bind(run(d), d['rows'], {'window_profiles': [q, copy.deepcopy(q)]})

    def test_returned_thin_bands_do_not_become_complex_end_profiles(self):
        d = fixture()
        d['rows'] = []
        for i, points in enumerate([[(0, 0), (650, 0), (642, -8), (8, -8), (0, 0)], [(0, 0), (0, -40), (8, -40), (8, -8)], [(650, 0), (650, -40), (642, -40), (642, -8)]]):
            d['rows'].extend(({'source_path': i * 100 + j, 'part': 0, 'points': [a, b]} for j, (a, b) in enumerate(zip(points, points[1:]))))
        self.assertFalse(run(d)['accepted'])
if __name__ == '__main__':
    unittest.main(verbosity=2)
