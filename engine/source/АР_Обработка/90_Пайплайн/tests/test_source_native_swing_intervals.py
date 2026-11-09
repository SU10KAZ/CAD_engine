import sys
sys.dont_write_bytecode=True
import unittest,math,copy
from shapely.geometry import LineString
from source_native_swing_intervals import normalize_source_ink,annotate_native_aliases
from fractions import Fraction
import source_native_swing as s
from unittest.mock import patch
from test_source_native_swing import fixture,baseline

def source(k,points):return {'source_path':k,'part':0,'points':points,'closed':False,'width_pdf_pt':.1}
def row(k,points,**meta):return {'source_path':k,'part':0,'points':points,**meta}
def owned(k,points):return row(k,points,id='new:'+str(k),opening_id='NEW',owners=['NEW'],role='native_leaf_ink')
def length(rows):return sum(math.dist(*r['points'])for r in rows)

class CallerIntervalsTests(unittest.TestCase):
    def call(self,new,core,strokes):
        before=copy.deepcopy([new,core,strokes]);result=normalize_source_ink(new,core,strokes)
        self.assertEqual(before,[new,core,strokes]);return result
    def test_rotation_mirror_and_native_alias_roles_through_caller(self):
        for angle in(37,173,90):
            for mirror in(1,-1):
                t=math.radians(angle)
                def p(x):return [5432.1+mirror*x*math.cos(t),-2513.7+mirror*x*math.sin(t)]
                r=self.call([owned(1,[p(0),p(10)])],{'window_profiles':[row(2,[p(4),p(6)],id='old-window',owners=['W'])]},
                    [source(1,[p(0),p(10)]),source(2,[p(0),p(10)]),source(3,[p(8),p(9)])])
                self.assertAlmostEqual(length(r['covered_by_legacy']),2,places=8);self.assertAlmostEqual(length(r['supplemental']),8,places=8)
                self.assertTrue(any(ref['source_path']==3 for q in r['unclassified_native_role_alias_rows']for ref in q['references']))
                self.assertEqual(r['covered_by_legacy'][0]['display_owner']['input_record_id'],'old-window')
    def test_one_ulp_alias_not_an_exact_geos_intersection(self):
        y=-2513.7;dy=math.nextafter(y,math.inf)
        r=self.call([owned(1,[[5432.1,y],[5442.1,y]])],{'window_profiles':[row(2,[[5436.1,dy],[5438.1,dy]])]},
            [source(1,[[5432.1,y],[5442.1,y]]),source(2,[[5432.1,dy],[5442.1,dy]])])
        self.assertAlmostEqual(length(r['covered_by_legacy']),2)
    def test_strictly_positive_tiny_intervals_and_true_gap(self):
        for amount in(1e-11,1e-12):
            # Scene.unique_lines omits this tiny standalone window row, while
            # CAD assembly parts retain strictly positive source ink.
            tiny=row(2,[[.5,0],[.5+amount,0]])
            r=self.call([owned(1,[[0,0],[1,0]])],{'door_assemblies':[{'leaf_and_swing_parts':[tiny]}]},
                [source(1,[[0,0],[1,0]]),source(2,[[.5,0],[.5+amount,0]])])
            self.assertGreater(length(r['covered_by_legacy']),0);self.assertAlmostEqual(length(r['covered_by_legacy']),amount,places=15)
            omitted=self.call([owned(1,[[0,0],[1,0]])],{'window_profiles':[tiny]},
                [source(1,[[0,0],[1,0]]),source(2,[[.5,0],[.5+amount,0]])])
            self.assertEqual(omitted['covered_by_legacy'],[])
        gap=1e-10
        r=self.call([owned(1,[[0,0],[1,0]]),owned(3,[[1+gap,0],[2,0]])],{},
            [source(1,[[0,0],[1,0]]),source(3,[[1+gap,0],[2,0]]),source(4,[[-1,0],[3,0]])])
        self.assertAlmostEqual(length(r['supplemental']),2-gap,places=13)
        self.assertFalse(any(min(a[0],b[0])<1+gap/2<max(a[0],b[0])for a,b in(q['points']for q in r['supplemental'])))
        self.assertTrue(all(q['render']is False and q['physical_owner']is None and q['acquires_whole_part']is False for q in r['unclassified_native_role_alias_rows']))
    def test_true_parallel_plane_crossing_and_point_contact(self):
        for pts in([ [4,1e-7],[6,1e-7] ],[ [5,-1],[5,1] ],[ [10,0],[12,0] ]):
            r=self.call([owned(1,[[0,0],[10,0]])],{'window_profiles':[row(999,pts)]},[source(1,[[0,0],[10,0]])])
            self.assertEqual(r['covered_by_legacy'],[])
    def test_only_participating_legacy_edge_is_validated(self):
        r=self.call([owned(1,[[0,0],[10,0]])],{'window_profiles':[row(2,[[4,5],[4,0],[6,0],[6,5]])]},
            [source(1,[[0,0],[10,0]]),source(2,[[4,0],[6,0]])])
        self.assertAlmostEqual(length(r['covered_by_legacy']),2)
        self.assertEqual(r['covered_by_legacy'][0]['display_owner']['original_row_edge'],1)
        with self.assertRaises(ValueError):self.call([owned(1,[[0,0],[10,0]])],{'window_profiles':[row(999,[[4,0],[6,0]])]},[source(1,[[0,0],[10,0]])])
    def test_nested_material_hatch_owns_ink_and_proof_only_does_not(self):
        raw=[source(1,[[0,0],[10,0]]),source(2,[[0,0],[10,0]])]
        core={'masonry':[{'source_path':42,'hatch_lines':[row(2,[[4,0],[6,0]])]}],
            'architectural_source_candidates':[{'display_native_ink':[row(999,[[4,0],[6,0]],render=False)]}],
            'thin_contours':[row(999,[[4,0],[6,0]])]}
        r=self.call([owned(1,[[0,0],[10,0]])],core,raw)
        self.assertAlmostEqual(length(r['covered_by_legacy']),2);self.assertEqual(r['covered_by_legacy'][0]['display_owner']['physical_parent_reference']['body_source_path'],42)
    def test_aliases_do_not_acquire_a_whole_host(self):
        r=self.call([owned(1,[[4,0],[6,0]])],{},[source(1,[[4,0],[6,0]]),source(2,[[-100,0],[100,0]])])
        self.assertAlmostEqual(length(r['supplemental']),2);self.assertAlmostEqual(length(r['unclassified_native_role_alias_rows']),2)
        self.assertTrue(all(max(ref['source_parameter_interval'])<1 for q in r['unclassified_native_role_alias_rows']for ref in q['references']))
    def test_alias_metadata_cannot_change_physical_main_atoms(self):
        main=[owned(1,[[0,0],[10,0]])];old={'window_profiles':[row(2,[[4,0],[6,0]])]}
        raw=[source(1,[[0,0],[10,0]]),source(2,[[0,0],[10,0]])]
        plain=self.call(main,old,raw);extra=self.call(main,old,raw+[source(999,[[.1,0],[.2,0]])])
        fields=('points','references','display_owner','claims','render')
        for key in('supplemental','covered_by_legacy'):
            self.assertEqual([{f:q[f]for f in fields}for q in plain[key]],[{f:q[f]for f in fields}for q in extra[key]])
        self.assertEqual(extra['physical_main_fingerprint_before_annotations'],extra['physical_main_fingerprint_after_annotations'])
    def test_partial_alias_has_atom_subspan_and_directed_native_t(self):
        r=self.call([owned(1,[[0,0],[10,0]])],{},[source(1,[[0,0],[10,0]]),source(2,[[6,0],[4,0]])])
        alias=next(q for q in r['unclassified_native_role_alias_rows']if q['references'][0]['source_path']==2)
        self.assertEqual(alias['atom_parameter_interval'],[.4,.6]);self.assertEqual(alias['references'][0]['source_parameters_at_output_endpoints'],[1.,0.])
        self.assertFalse(alias['render']);self.assertIsNone(alias['physical_owner']);self.assertFalse(alias['acquires_whole_part'])
    def test_one_step_positive_alias_not_lost_near_atom_t_one(self):
        left=math.nextafter(1.,0.)
        r=self.call([owned(1,[[-1e15,0],[1,0]])],{},[source(1,[[-1e15,0],[1,0]]),source(2,[[left,0],[1,0]])])
        alias=next(q for q in r['unclassified_native_role_alias_rows']if q['references'][0]['source_path']==2)
        def exact(x):return Fraction(int(x['numerator']),int(x['denominator']))
        a,b=map(exact,alias['atom_parameter_interval_exact']);self.assertGreater(b,a)
        self.assertTrue(alias['floating_atom_t_collapsed']);self.assertEqual(alias['points'],[[left,0],[1.,0]])
        self.assertGreater(math.dist(*alias['points']),0);self.assertEqual(r['supplemental'][0]['points'],[[-1e15,0.],[1.,0.]])
    def test_affine_roundoff_cannot_promote_native_endpoint_contact(self):
        raw=[source(1,[[0,0],[1,0]]),source(2,[[1,0],[2,0]])]
        atom={'points':[[0,0],[math.nextafter(1.,math.inf),0]],'references':[{'source_path':1,'part':0,'source_segment':0}],
            'claims':[{'legacy':False,'original_record_id':'NEW'}]}
        before=copy.deepcopy(atom);contacts=[];aliases=annotate_native_aliases([atom],raw,contact_diagnostics=contacts)
        self.assertEqual(aliases,[]);self.assertEqual(atom,before);self.assertEqual(len(contacts),1)
        self.assertEqual(contacts[0]['role'],'native_endpoint_contact_only')
    def test_positive_native_one_step_next_to_endpoint_is_preserved(self):
        end=math.nextafter(1.,math.inf)
        r=self.call([owned(1,[[0,0],[end,0]])],{},[source(1,[[0,0],[end,0]]),source(2,[[1,0],[end,0]])])
        alias=next(q for q in r['unclassified_native_role_alias_rows']if q['references'][0]['source_path']==2)
        self.assertEqual(alias['points'],[[1.,0.],[end,0.]]);self.assertTrue(alias['strictly_positive_exact_interval'])
    def test_logical_support_uses_native_union_without_erasing_one_step(self):
        end=math.nextafter(1.,math.inf)
        raw=[source(1,[[0,0],[1,0]]),source(3,[[0,0],[end,0]]),source(2,[[1,0],[end,0]])]
        atom={'points':[[0,0],[end,0]],'references':[{'source_path':k,'part':0,'source_segment':0}for k in(1,3)],'claims':[]}
        aliases=annotate_native_aliases([atom],raw)
        self.assertEqual(len(aliases),1);self.assertEqual(aliases[0]['points'],[[1.,0.],[end,0.]])
    def test_logical_native_union_does_not_fill_a_real_parent_gap(self):
        raw=[source(1,[[0,0],[.9,0]]),source(3,[[1.1,0],[2,0]]),source(2,[[0,0],[2,0]])]
        atom={'points':[[0,0],[2,0]],'references':[{'source_path':k,'part':0,'source_segment':0}for k in(1,3)],'claims':[]}
        aliases=annotate_native_aliases([atom],raw)
        self.assertEqual(len(aliases),2);self.assertEqual([q['points']for q in aliases],[[[0.,0.],[.9,0.]],[[1.1,0.],[2.,0.]]])
    def test_reference_only_context_keeps_owners_roles_and_true_gap(self):
        raw=[source(1,[[0,0],[2,0]]),source(2,[[2,0],[0,0]])]
        physical=self.call([owned(1,[[0,0],[2,0]])],{},raw)['supplemental'];before=copy.deepcopy(physical)
        refs=[row(2,[[.1,0],[.9,0]],source_segment=0,id='contextA',owners=['OLD'],role='existing_context',roles=['source'],aliases=['parentA']),
            row(2,[[1.1,0],[1.9,0]],source_segment=0,id='contextB')]
        aliases=annotate_native_aliases(physical,raw,refs);self.assertEqual(physical,before);self.assertEqual(len(aliases),2)
        a=next(q for q in aliases if q['input_record_id']=='contextA');self.assertEqual(a['owners'],['OLD']);self.assertEqual(a['input_role'],'existing_context');self.assertEqual(a['input_aliases'],['parentA'])
        self.assertFalse(any(q['atom_parameter_interval'][0]<.5<q['atom_parameter_interval'][1]for q in aliases))
    def test_full_enrich_retains_ulp_unknown_alias(self):
        elements,binding=fixture(split_arc=True,split_leaf=True)
        native=next(q for q in binding['strokes']if q['source_path']==10);a,b=native['points']
        pts=[[a[i]+t*(b[i]-a[i])for i in(0,1)]for t in(.3,.6)]
        pts=[[x,math.nextafter(y,math.inf)]for x,y in pts]
        binding['strokes'].append(source(999,pts));binding['operator_kinds']['999']=['l'];binding['native_vectors_sha256']=s.digest(binding['strokes'])
        proposals,_=s.detect(elements,100,binding);self.assertEqual(len(proposals),2)
        out=s.enrich(baseline(proposals,binding),proposals,binding)
        self.assertTrue(any(ref['source_path']==999 for q in out['source_native_swing_global_interval_ledger']['unclassified_native_role_alias_rows']for ref in q['references']))
    def test_scene_keeps_strictly_positive_native_display_interval(self):
        import architecture_pass as ap
        result=self.call([owned(1,[[0,0],[1e-12,0]])],{},[source(1,[[0,0],[1e-12,0]])])
        data={'door_frames':[],'door_lines':[],'source_native_swing_updated_openings':['NEW'],
            'source_native_swing_display_intervals':{'NEW':result['supplemental']},
            'window_profiles':[],'facade_subsystem_profiles':[],'facade_review_candidates':[],'cladding':[],'display_shared':[],'unresolved_hatches':[]}
        def base_init(scene,data):
            scene.data=data;scene.layers={k:{'polygons':[],'lines':[]}for k in('doors','profiles','subsystem','cladding','facade_candidates','qa')}
        with patch.object(ap.fp.Scene,'__init__',base_init):scene=ap.ArchitectureScene(data)
        self.assertEqual(len(scene.layers['doors']['lines']),1);self.assertGreater(scene.layers['doors']['lines'][0].length,0)

if __name__=='__main__':unittest.main(verbosity=2)
