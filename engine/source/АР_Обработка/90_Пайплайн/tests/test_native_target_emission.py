"""Target coverage uses real Scene/CAD branches over one native proof atlas."""
import sys
sys.dont_write_bytecode=True
import unittest,copy,math
from fractions import Fraction
import pipeline
import architecture_pass as ap,architecture_transfer as transfer
from shapely.geometry import LineString
from native_interval_adapter import _positive_collinear_overlap
from source_native_swing_intervals import normalize_source_ink,target_emission_rows,_fingerprint
from door_assemblies import add_cad_door_blocks
import source_native_swing as swing
from test_source_native_swing import fixture,baseline
from test_native_physical_legacy_inventory import core,block,source as inventory_source

def source(k,points=None):return{**inventory_source(k,points),'role':'synthetic_native_ink'}

def raw_source(k,points):return{**source(k),'points':points}
def native_atom(points,k=2):return{'points':copy.deepcopy(points),'references':[{'source_path':k,'part':0,'source_segment':0}]}
def memory_CAD(data):
    doc=pipeline.ezdxf.new('R2018');doc.appids.new('AR_PLAN_PASS')
    add_cad_door_blocks(doc,data['door_assemblies'],'0',lambda ps:ps)
    lines=[]
    for insert in doc.modelspace().query('INSERT'):
        for e in insert.virtual_entities():
            if e.dxftype()=='LINE':lines.append([list(e.dxf.start)[:2],list(e.dxf.end)[:2]])
            elif e.dxftype()=='LWPOLYLINE':
                pts=[list(p)[:2]for p in e.get_points()]
                if e.closed and pts[0]!=pts[-1]:pts.append(pts[0])
                lines.extend([a,b]for a,b in zip(pts,pts[1:])if a!=b)
    return lines
def exact_horizontal_coverage(lines):
    intervals=sorted(tuple(sorted(Fraction.from_float(float(p[0]))for p in pts))for pts in lines)
    merged=[];duplicates=[]
    for lo,hi in intervals:
        if merged and lo<merged[-1][1]:duplicates.append((lo,hi))
        if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    return merged,duplicates
def materialize(data,result):
    out=copy.deepcopy(data);scene=target_emission_rows(result,'scene');cad=target_emission_rows(result,'cad')
    out['source_native_swing_updated_openings']=['NEW'];out['source_native_swing_display_intervals']={'NEW':scene}
    new=block('NEW',[],True,scene);new['native_source_cad_display_intervals']=cad;out['door_assemblies'].append(new)
    return out

class NativeTargetEmissionTests(unittest.TestCase):
    def setUp(self):transfer.configure_transfer_styles()
    def test_four_target_matrix_and_partial_overlap_have_exact_single_coverage(self):
        for old_scene,old_cad in((None,None),(None,[0.,10.]),([0.,10.],None),([0.,10.],[0.,10.]),
            ([2.,7.],[5.,9.]),([3.,4.],None),(None,[3.,4.])):
            with self.subTest(scene=old_scene,cad=old_cad):
                data=core();raw=[source(1),source(2),source(3)]
                if old_scene:data['door_lines']=[{**source(2,[[old_scene[0],0],[old_scene[1],0]]),'opening_id':'OLD'}]
                if old_cad:data['door_assemblies']=[block('OLD',[source(3,[[old_cad[0],0],[old_cad[1],0]])])]
                r=normalize_source_ink([{**source(1),'id':'NEW','opening_id':'NEW','owners':['NEW']}],data,raw,['NEW'])
                fingerprint=_fingerprint(r);out=materialize(data,r)
                scene=[list(q.coords)for q in ap.ArchitectureScene(out).layers['doors']['lines']]
                for target,lines in(('scene',scene),('cad',memory_CAD(out))):
                    merged,dupes=exact_horizontal_coverage(lines)
                    self.assertEqual(merged,[(Fraction(0),Fraction(10))],target);self.assertFalse(dupes,target)
                self.assertEqual(_fingerprint(r),fingerprint)
                self.assertEqual(sum(len(q['emitted'])+len(q['covered_by_legacy'])for q in r['target_emission_index'].values()),
                    2*(len(r['supplemental'])+len(r['covered_by_legacy'])))
    def test_tiny_CAD_only_interval_is_emitted_in_Scene_and_not_duplicated_in_CAD(self):
        for amount in(1e-11,1e-12,math.ulp(.5)):
            pts=[[.5,0],[.5+amount,0]];data=core();data['door_assemblies']=[block('TINY',[source(2,pts)])]
            r=normalize_source_ink([{**source(1),'id':'NEW','opening_id':'NEW','owners':['NEW']}],data,[source(1),source(2)])
            self.assertTrue(r['covered_by_legacy']);self.assertTrue(target_emission_rows(r,'scene'))
            tiny=r['covered_by_legacy'][0]
            self.assertTrue(any(q['points']==tiny['points']for q in target_emission_rows(r,'scene')))
            self.assertFalse(any(q['points']==tiny['points']for q in target_emission_rows(r,'cad')))
            out=materialize(data,r)
            for lines in([list(q.coords)for q in ap.ArchitectureScene(out).layers['doors']['lines']],memory_CAD(out)):
                merged,dupes=exact_horizontal_coverage(lines);self.assertEqual(merged,[(Fraction(0),Fraction(10))]);self.assertFalse(dupes)
    def test_real_source_gap_and_endpoint_contact_not_filled(self):
        end=math.nextafter(4.,math.inf);new=[{**source(1,[[0,0],[4,0]]),'id':'A','opening_id':'NEW','owners':['NEW']},
            {**source(2,[[end,0],[10,0]]),'id':'B','opening_id':'NEW','owners':['NEW']}]
        r=normalize_source_ink(new,{'door_assemblies':[block('CONTACT',[source(3,[[4,0],[end,0]])])]},
            [source(1,[[0,0],[4,0]]),source(2,[[end,0],[10,0]]),source(3,[[4,0],[end,0]])])
        for target in('scene','cad'):
            merged,dupes=exact_horizontal_coverage([q['points']for q in target_emission_rows(r,target)])
            self.assertEqual(merged,[(Fraction(0),Fraction(4)),(Fraction(end),Fraction(10))]);self.assertFalse(dupes)
    def test_native_priority_is_shared_across_targets_and_does_not_duplicate_openings(self):
        owned=[{**source(1),'id':'B','opening_id':'B','owners':['B'],'priority':2},
            {**source(2),'id':'A','opening_id':'A','owners':['A'],'priority':0}]
        r=normalize_source_ink(owned,{'door_lines':[source(3)]},[source(1),source(2),source(3)])
        self.assertFalse(target_emission_rows(r,'scene'));cad=target_emission_rows(r,'cad');self.assertEqual(len(cad),1)
        self.assertEqual(cad[0]['display_owner']['original_record_id'],'A')
        self.assertEqual({q['original_record_id']for q in cad[0]['claims']if not q['legacy']},{'A','B'})
    def test_explicit_empty_native_CAD_override_is_authoritative_for_inventory_and_exporter(self):
        data=core();data['source_native_swing_updated_openings']=['OLD'];atom=native_atom([[0,0],[10,0]])
        data['source_native_swing_display_intervals']={'OLD':[atom]}
        old=block('OLD',[],True,[atom]);old['native_source_cad_display_intervals']=[];data['door_assemblies']=[old]
        r=normalize_source_ink([{**source(1),'id':'NEW','opening_id':'NEW','owners':['NEW']}],data,[source(1),source(2)])
        self.assertFalse(target_emission_rows(r,'scene'));self.assertTrue(target_emission_rows(r,'cad'))
        self.assertFalse(memory_CAD(data))
    def test_rotated_mirrored_partial_target_ownership(self):
        for angle,mirror in((37,1),(112,-1),(90,1)):
            t=math.radians(angle)
            def p(x):return[100+mirror*x*math.cos(t),-200+x*math.sin(t)]
            data={'door_lines':[raw_source(2,[p(2),p(7)])],'door_assemblies':[block('CAD',[raw_source(3,[p(5),p(9)])])]}
            raw=[raw_source(k,[p(0),p(10)])for k in(1,2,3)]
            r=normalize_source_ink([{**raw[0],'id':'NEW','opening_id':'NEW','owners':['NEW']}],data,raw)
            for target,old in(('scene',data['door_lines']),('cad',data['door_assemblies'][0]['leaf_and_swing_parts'])):
                lines=old+target_emission_rows(r,target)
                self.assertAlmostEqual(sum(LineString(q['points']).length for q in lines),10,places=10)
                self.assertFalse(any(_positive_collinear_overlap(a,b)for i,a in enumerate(lines)for b in lines[i+1:]if a in old and b in old))
    def test_production_enrich_builds_different_target_maps_without_second_semantic_object(self):
        elements,binding=fixture(split_arc=True,split_leaf=True);proposals,_=swing.detect(elements,100,binding)
        before=baseline(proposals,binding);positive=swing.enrich(before,proposals,binding)
        atom=max(positive['source_native_swing_global_interval_ledger']['supplemental'],key=lambda q:LineString(q['points']).length)
        ref=atom['references'][0];oldrow={'points':copy.deepcopy(atom['points']),'source_path':ref['source_path'],'part':ref['part'],'role':'old_leaf','opening_id':'COUNTER_OLD','door_id':'COUNTER_OLD'}
        for mode in('CAD_only','Scene_only','Scene_only_native'):
            data=copy.deepcopy(before)
            if mode=='Scene_only':data['door_lines'].append(oldrow)
            elif mode=='Scene_only_native':
                data['source_native_swing_updated_openings']=['COUNTER_OLD']
                data['source_native_swing_display_intervals']={'COUNTER_OLD':[copy.deepcopy(atom)]}
                data['source_native_swing_cad_display_intervals']={'COUNTER_OLD':[]}
                old=block('COUNTER_OLD',[],True,[atom]);old['opening_id']='COUNTER_OLD'
                old['native_source_cad_display_intervals']=[];data['door_assemblies'].append(old)
            else:
                old=block('COUNTER_OLD',[],True,[atom]);old['opening_id']='COUNTER_OLD';data['door_assemblies'].append(old)
            final=swing.enrich(data,proposals,binding)
            for key,value in core().items():final.setdefault(key,value)
            self.assertEqual(len(final['doors']),len(positive['doors']));self.assertEqual(len(final['openings']),len(positive['openings']))
            self.assertIn('source_native_swing_cad_display_intervals',final)
            target=LineString(atom['points'])
            scene=[q for v in ap.ArchitectureScene(final).layers.values()for q in v['lines']]
            cad=[LineString(q)for q in memory_CAD(final)]
            from shapely.ops import unary_union
            self.assertAlmostEqual(unary_union(scene).intersection(target).length,target.length,places=10)
            self.assertAlmostEqual(unary_union(cad).intersection(target).length,target.length,places=10)

if __name__=='__main__':unittest.main()
