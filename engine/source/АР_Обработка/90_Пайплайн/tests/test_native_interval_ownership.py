import sys
sys.dont_write_bytecode=True
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
import pipeline
import unittest,math,copy,json,itertools
from shapely.geometry import LineString
from shapely.ops import unary_union
from native_interval_ownership import normalize,source_parameters
from native_interval_adapter import normalize_view,prepare_rows,source_index

def row(a,b,sid=1,owner='new',layer='new',native=None):
    return {'id':f'{layer}:{sid}','points':[list(a),list(b)],'owners':[owner],'layer':layer,
        'references':[{'source_path':sid,'part':0,'source_segment':0,'native_points':native or[list(a),list(b)]}]}
def total(items):return sum(LineString(q['points']).length for q in items)
def geometry(items):return unary_union([LineString(q['points'])for q in items])
def transform(rows,angle=0,mirror=1,shift=(0,0)):
    out=copy.deepcopy(rows);c,s=math.cos(angle),math.sin(angle)
    def point(p):
        x,y=p[0]*mirror,p[1];return [c*x-s*y+shift[0],s*x+c*y+shift[1]]
    for q in out:
        q['points']=[point(p)for p in q['points']]
        for ref in q['references']:ref['native_points']=[point(p)for p in ref['native_points']]
    return out

class OwnershipTests(unittest.TestCase):
    def test_collinear_overlap_atomic_and_alias_complete(self):
        r=normalize([row((0,0),(10,0)),row((3,0),(8,0),2,'other')])
        self.assertEqual(len(r['supplemental']),3);self.assertAlmostEqual(total(r['supplemental']),10)
        middle=r['supplemental'][1];self.assertEqual(middle['owners'],['new','other'])
        self.assertEqual({x['source_path']for x in middle['references']},{1,2})
        self.assertEqual(next(x for x in middle['references']if x['source_path']==1)['source_parameter_interval'],[.3,.8])

    def test_partial_legacy_never_returns_full_part(self):
        r=normalize([row((0,0),(10,0))],[row((4,0),(6,0),2,'old','window')])
        self.assertEqual([x['points']for x in r['supplemental']],[[[0.,0.],[4.,0.]],[[6.,0.],[10.,0.]]])
        self.assertAlmostEqual(total(r['supplemental']),8);self.assertAlmostEqual(total(r['covered_by_legacy']),2)
        self.assertTrue(all(not q['render']for q in r['covered_by_legacy']))
        self.assertEqual(r['covered_by_legacy'][0]['display_owner']['layer'],'window')

    def test_complete_legacy_coverage_is_annotation_only(self):
        r=normalize([row((2,0),(8,0))],[row((0,0),(10,0),2,'old','window')])
        self.assertEqual(r['supplemental'],[]);self.assertAlmostEqual(total(r['covered_by_legacy']),6)
        self.assertEqual(next(x for x in r['covered_by_legacy'][0]['references']if x['source_path']==2)['source_parameter_interval'],[.2,.8])

    def test_touch_has_no_positive_length_shared_ink(self):
        r=normalize([row((0,0),(1,0)),row((1,0),(2,0),2)])
        self.assertEqual(len(r['supplemental']),2);self.assertEqual(total(r['supplemental']),2)
        self.assertTrue(all(len(x['references'])==1 for x in r['supplemental']))

    def test_real_gap_not_bridged_even_tiny(self):
        for gap in(.5,1e-5,1e-10):
            r=normalize([row((0,0),(1,0)),row((1+gap,0),(2,0),2)])
            self.assertEqual(len(r['supplemental']),2)
            self.assertFalse(geometry(r['supplemental']).covers(__import__('shapely').geometry.Point(1+gap/2,0)))
            self.assertAlmostEqual(total(r['supplemental']),2-gap,places=12)

    def test_crossing_and_corner_not_collinear_ownership(self):
        r=normalize([row((0,0),(10,0)),row((5,-2),(5,2),2),row((10,0),(12,2),3)])
        self.assertEqual(len(r['supplemental']),3)
        self.assertTrue(all(len(x['references'])==1 for x in r['supplemental']))

    def test_parallel_distinct_lines_do_not_snap(self):
        r=normalize([row((0,0),(10,0)),row((0,1e-8),(10,1e-8),2)])
        self.assertEqual(len(r['supplemental']),2);self.assertAlmostEqual(total(r['supplemental']),20)

    def test_large_origin_does_not_turn_normal_separation_into_roundoff(self):
        r=normalize([row((1e15,0),(1e15+10,0)),row((1e15,2),(1e15+10,2),2)])
        self.assertEqual(len(r['supplemental']),2)
        with self.assertRaises(ValueError):normalize([row((1e15,0),(1e15+11,0),native=[[1e15,0],[1e15+10,0]])])

    def test_different_nonparallel_direction_not_merged(self):
        r=normalize([row((0,0),(10,0)),row((0,0),(10,.001),2)])
        self.assertEqual(len(r['supplemental']),2)

    def test_opposite_native_direction_has_directed_t_proof(self):
        r=normalize([row((0,0),(10,0)),row((8,0),(3,0),2)])
        middle=next(x for x in r['supplemental']if len(x['references'])==2)
        ref=next(x for x in middle['references']if x['source_path']==2)
        self.assertEqual(ref['source_parameters_at_output_endpoints'],[1.,0.])
        self.assertEqual(ref['source_parameter_interval'],[0.,1.])

    def test_aliases_owners_and_duplicate_inputs_are_preserved_once(self):
        a=row((0,0),(10,0));b=row((10,0),(0,0),2,'other');b['owners']+=['other','third']
        r=normalize([a,b,copy.deepcopy(a)])
        self.assertEqual(len(r['supplemental']),1)
        self.assertEqual(r['supplemental'][0]['owners'],['new','other','third'])
        self.assertEqual(len(r['supplemental'][0]['references']),2)
        self.assertEqual(len(r['supplemental'][0]['claims']),2)

    def test_rotation_mirror_translation_invariants(self):
        base=[row((0,0),(10,0)),row((3,0),(8,0),2,'other')]
        for angle,mirror in itertools.product((0,math.pi/2,math.radians(37),math.radians(173)),(1,-1)):
            r=normalize(transform(base,angle,mirror,(18543.1,-8113.7)))
            self.assertAlmostEqual(total(r['supplemental']),10,places=8)
            self.assertAlmostEqual(sum(LineString(q['points']).length for q in r['supplemental']if len(q['references'])==2),5,places=8)
            self.assertLess(r['checks']['length_error'],1e-8)

    def test_legacy_window_and_subsystem_owners_not_reclassified(self):
        old=[row((2,0),(4,0),2,'screen_support','subsystem'),row((4,0),(6,0),3,'old_window','window')]
        r=normalize([row((0,0),(10,0))],old)
        self.assertEqual({q['display_owner']['layer']for q in r['covered_by_legacy']},{'subsystem','window'})
        self.assertAlmostEqual(total(r['supplemental']),6)
        self.assertEqual(r['legacy_conflicts'],[])

    def test_legacy_conflicts_are_explicit_not_hidden(self):
        old=[row((2,0),(6,0),2,'a','window'),row((4,0),(8,0),3,'b','subsystem')]
        r=normalize([row((0,0),(10,0))],old)
        self.assertEqual(len(r['legacy_conflicts']),1)
        self.assertAlmostEqual(LineString(r['legacy_conflicts'][0]['points']).length,2)
        self.assertTrue(r['checks']['legacy_conflicts_require_caller_review'])

    def test_clipped_input_refers_to_original_native_parameter_interval(self):
        r=normalize([row((4,0),(6,0),native=[[0,0],[10,0]])])
        self.assertEqual(r['supplemental'][0]['references'][0]['source_parameter_interval'],[.4,.6])

    def test_source_extension_or_new_perpendicular_is_rejected(self):
        for a,b in[((0,0),(11,0)),((0,0),(10,.01)),((-1,0),(3,0))]:
            with self.assertRaises(ValueError):normalize([row(a,b,native=[[0,0],[10,0]])])

    def test_missing_provenance_and_zero_length_rejected(self):
        with self.assertRaises(ValueError):normalize([{'points':[[0,0],[1,0]],'references':[]}])
        with self.assertRaises(ValueError):normalize([row((1,1),(1,1))])

    def test_order_determinism_and_input_immutable(self):
        rows=[row((0,0),(10,0)),row((3,0),(8,0),2,'other'),row((12,0),(15,0),3)]
        before=json.dumps(rows,sort_keys=True);canonical=json.dumps(normalize(rows),sort_keys=True)
        for permutation in itertools.permutations(rows):self.assertEqual(json.dumps(normalize(permutation),sort_keys=True),canonical)
        self.assertEqual(json.dumps(rows,sort_keys=True),before)

    def test_adapter_splits_partial_native_alias_references(self):
        native=[{'source_path':1,'part':0,'points':[[0,0],[10,0]]},
                {'source_path':2,'part':0,'points':[[3,0],[8,0]]}]
        item={'points':[[0,0],[10,0]],'source_parts':[[1,0],[2,0]],'owners':['bay']}
        r=normalize_view([item],{},native)
        self.assertEqual(len(r['supplemental']),3)
        middle=next(q for q in r['supplemental']if len(q['references'])==2)
        self.assertEqual({q['source_path']for q in middle['references']},{1,2})
        self.assertAlmostEqual(total(r['supplemental']),10)

    def test_adapter_cannot_bridge_missing_native_reference_gap(self):
        native=[{'source_path':1,'part':0,'points':[[0,0],[4,0]]},
                {'source_path':2,'part':0,'points':[[6,0],[10,0]]}]
        with self.assertRaises(ValueError):normalize_view([{'points':[[0,0],[10,0]],'source_parts':[[1,0],[2,0]]}],{},native)

    def test_adapter_native_polyline_corner_is_not_chord(self):
        native=[{'source_path':1,'part':0,'points':[[0,0],[5,1],[10,0]]}]
        with self.assertRaises(ValueError):normalize_view([{'points':[[0,0],[10,0]],'source_parts':[[1,0]]}],{},native)

    def test_adapter_preserves_real_legacy_record_identity_and_native_t(self):
        native=[{'source_path':1,'part':0,'points':[[0,0],[10,0]]},
                {'source_path':2,'part':0,'points':[[20,0],[30,0]]},
                {'source_path':3,'part':0,'points':[[0,0],[10,0]]}]
        new=[{'points':[[0,0],[10,0]],'source_parts':[[1,0]],'owners':['new']}]
        legacy={'window':[{'points':[[20,0],[30,0]],'source_parts':[[2,0]],'owners':['unrelated']},
                          {'points':[[4,0],[6,0]],'source_parts':[[3,0]],'owners':['window_owner']}]}
        r=normalize_view(new,legacy,native);atom=r['covered_by_legacy'][0]
        self.assertEqual(atom['display_owner']['original_record_id'],'window:1')
        self.assertEqual(atom['display_owner']['original_row_index'],1)
        self.assertEqual(next(q for q in atom['references']if q['source_path']==3)['source_parameter_interval'],[.4,.6])
        self.assertEqual(total(r['supplemental']),8)

    def test_rotated_mirrored_partial_legacy_and_real_gap(self):
        for angle,mirror in((math.radians(37),1),(math.radians(37),-1),(math.pi/2,-1)):
            new=transform([row((0,0),(10,0)),row((12,0),(15,0),3)],angle,mirror,(5432.1,-2513.7))
            old=transform([row((4,0),(6,0),2,'old','subsystem')],angle,mirror,(5432.1,-2513.7))
            r=normalize(new,old)
            self.assertAlmostEqual(total(r['supplemental']),11,places=8)
            self.assertAlmostEqual(total(r['covered_by_legacy']),2,places=8)
            self.assertEqual(len(r['supplemental']),3)
            self.assertTrue(all(q['display_owner']['layer']=='subsystem'for q in r['covered_by_legacy']))

    def test_empty_supplement_preserves_all_legacy_without_rewriting(self):
        old=[row((0,0),(10,0),2,'old','window')];before=json.dumps(old,sort_keys=True)
        r=normalize([],old)
        self.assertEqual(r['supplemental'],[]);self.assertEqual(r['covered_by_legacy'],[])
        self.assertFalse(r['checks']['legacy_geometry_rewritten'])
        self.assertEqual(before,json.dumps(old,sort_keys=True))

if __name__=='__main__':unittest.main(verbosity=2)
