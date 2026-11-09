import sys,os,unittest,math,copy,json
from pathlib import Path
sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
import pipeline
from native_interval_adapter import normalize_view
from shapely.geometry import LineString,Point
from shapely.ops import unary_union

def total(rows):return sum(LineString(q['points']).length for q in rows)
def native(sid,points):return {'source_path':sid,'part':0,'points':points}
def item(points,refs,**meta):return {'points':points,'source_parts':[[sid,0]for sid in refs],**meta}

class AdapterFixTests(unittest.TestCase):
    def call(self,new,old,strokes,**kwargs):
        before=json.dumps([new,old,strokes],sort_keys=True)
        result=normalize_view(new,{'window_profiles':old},strokes,**kwargs)
        self.assertEqual(before,json.dumps([new,old,strokes],sort_keys=True))
        self.assertFalse(result['legacy_conflicts'])
        self.assertTrue(all(not q['render']for q in result['covered_by_legacy']))
        self.assertTrue(all(q['render']for q in result['supplemental']))
        return result

    def test_rotation_mirror_through_public_adapter(self):
        for angle in(0,37,173,90):
            for mirror in(1,-1):
                with self.subTest(angle=angle,mirror=mirror):
                    t=math.radians(angle)
                    def p(x):return [5432.1+mirror*x*math.cos(t),-2513.7+mirror*x*math.sin(t)]
                    strokes=[native(1,[p(0),p(10)]),native(2,[p(0),p(10)]),native(3,[p(12),p(15)])]
                    r=self.call([item([p(0),p(10)],[1]),item([p(12),p(15)],[3])],[item([p(4),p(6)],[2])],strokes)
                    self.assertAlmostEqual(total(r['covered_by_legacy']),2,places=8)
                    self.assertAlmostEqual(total(r['supplemental']),11,places=8)

    def test_one_ULP_parallel_alias(self):
        y=-2513.7;other=math.nextafter(y,math.inf)
        r=self.call([item([[5432.1,y],[5442.1,y]],[1])],[item([[5436.1,other],[5438.1,other]],[2])],
            [native(1,[[5432.1,y],[5442.1,y]]),native(2,[[5432.1,other],[5442.1,other]])])
        self.assertAlmostEqual(total(r['covered_by_legacy']),2)
        self.assertAlmostEqual(total(r['supplemental']),8)

    def test_genuine_parallel_plane_not_search_padding(self):
        y=-2513.7;other=y+1e-7
        r=self.call([item([[5432.1,y],[5442.1,y]],[1])],[item([[5436.1,other],[5438.1,other]],[2])],
            [native(1,[[5432.1,y],[5442.1,y]]),native(2,[[5432.1,other],[5442.1,other]])])
        self.assertEqual(r['covered_by_legacy'],[]);self.assertAlmostEqual(total(r['supplemental']),10)

    def test_huge_tangent_origin_does_not_merge_normal_planes(self):
        # Search padding can include the unrelated row; directional narrow phase rejects it.
        r=self.call([item([[1e15,0],[1e15+10,0]],[1])],[item([[1e15+4,2],[1e15+6,2]],[999])],
            [native(1,[[1e15,0],[1e15+10,0]])])
        self.assertEqual(r['covered_by_legacy'],[]);self.assertAlmostEqual(total(r['supplemental']),10)

    def test_crossing_and_endpoint_contact_are_not_shared_ink(self):
        for points in([ [5,-2],[5,2] ],[ [10,0],[15,0] ]):
            with self.subTest(points=points):
                r=self.call([item([[0,0],[10,0]],[1])],[item(points,[999])],[native(1,[[0,0],[10,0]])])
                self.assertEqual(r['covered_by_legacy'],[]);self.assertAlmostEqual(total(r['supplemental']),10)

    def test_unrelated_unsupported_polyline_edges_are_untouched(self):
        r=self.call([item([[0,0],[10,0]],[1])],[item([[4,5],[4,0],[6,0],[6,5]],[2])],
            [native(1,[[0,0],[10,0]]),native(2,[[4,0],[6,0]])])
        self.assertAlmostEqual(total(r['covered_by_legacy']),2)
        self.assertAlmostEqual(total(r['supplemental']),8)

    def test_selected_unsupported_source_still_fails(self):
        for strokes in([native(1,[[0,0],[10,0]])],[native(1,[[0,0],[10,0]]),native(2,[[4,0],[5,0]])]):
            with self.subTest(strokes=strokes),self.assertRaises(ValueError):
                normalize_view([item([[0,0],[10,0]],[1])],{'window_profiles':[item([[4,0],[6,0]],[2])]},strokes)

    def test_original_edge_identity_roles_aliases_and_directed_parameters(self):
        new=[item([[0,0],[10,0]],[1,3],id='source-bay',role='source_outline',roles=['native_ink'],owners=['new'])]
        old=[item([[20,0],[30,0]],[999],id='unrelated'),item([[4,5],[4,0],[6,0],[6,5]],[2],id='legacy-record',role='shared_frame_context',roles=['context'],owners=['old'])]
        strokes=[native(1,[[0,0],[10,0]]),native(2,[[6,0],[4,0]]),native(3,[[10,0],[0,0]])]
        r=self.call(new,old,strokes);atom=r['covered_by_legacy'][0];owner=atom['display_owner']
        self.assertEqual((owner['original_row_index'],owner['original_row_edge']),(1,1))
        self.assertEqual(owner['original_record_id'],'window_profiles:1')
        self.assertEqual(owner['input_record_id'],'legacy-record');self.assertEqual(owner['input_role'],'shared_frame_context')
        self.assertEqual(owner['input_roles'],['context'])
        self.assertEqual({q['source_path']for q in atom['references']},{1,2,3})
        oldref=next(q for q in atom['references']if q['source_path']==2)
        self.assertEqual(oldref['source_parameters_at_output_endpoints'],[1.,0.])
        self.assertEqual(oldref['source_parameter_interval'],[0.,1.])
        newclaim=next(q for q in atom['claims']if not q['legacy'])
        self.assertEqual(newclaim['input_role'],'source_outline')
        for ref in atom['references']:
            pts=next(q['points']for q in strokes if q['source_path']==ref['source_path'])
            for endpoint,t in zip(atom['points'],ref['source_parameters_at_output_endpoints']):
                self.assertLess(math.dist(endpoint,[pts[0][i]+t*(pts[1][i]-pts[0][i])for i in(0,1)]),1e-10)

    def test_real_gaps_stay_empty(self):
        for gap in(.5,1e-5,1e-10):
            with self.subTest(gap=gap):
                new=[item([[0,0],[1,0]],[1]),item([[1+gap,0],[2,0]],[3])]
                r=self.call(new,[item([[.2,0],[.4,0]],[2])],[native(1,[[0,0],[1,0]]),native(2,[[.2,0],[.4,0]]),native(3,[[1+gap,0],[2,0]])])
                self.assertAlmostEqual(total(r['supplemental']),2-gap-.2,places=12)
                self.assertFalse(unary_union([LineString(q['points'])for q in r['supplemental']]).covers(Point(1+gap/2,0)))

    def test_empty_supplement_leaves_unsupported_legacy_alone(self):
        r=self.call([],[item([[0,0],[10,0]],[999])],[])
        self.assertEqual(r['supplemental'],[]);self.assertEqual(r['covered_by_legacy'],[])

    def test_supplemental_layer_keyword_compatible(self):
        r=self.call([item([[0,0],[10,0]],[1])],[],[native(1,[[0,0],[10,0]])],supplemental_layer='source_review_ink')
        self.assertEqual(r['supplemental'][0]['display_owner']['layer'],'source_review_ink')

    def test_same_layer_name_preserves_distinct_new_and_legacy_roles(self):
        r=self.call([item([[0,0],[10,0]],[1],id='new-record',role='new-outline')],
            [item([[4,0],[6,0]],[2],id='old-record',role='old-context')],
            [native(1,[[0,0],[10,0]]),native(2,[[4,0],[6,0]])],supplemental_layer='window_profiles')
        atom=r['covered_by_legacy'][0]
        self.assertEqual({q['legacy']:q['input_record_id']for q in atom['claims']},{False:'new-record',True:'old-record'})
        self.assertEqual({q['legacy']:q['input_role']for q in atom['claims']},{False:'new-outline',True:'old-context'})
        self.assertEqual(atom['display_owner']['input_record_id'],'old-record')

if __name__=='__main__':unittest.main(verbosity=2)
