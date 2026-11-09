"""Synthetic native-vector fixtures, not copied pilot/floor geometry."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline,math,copy,unittest
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union
from shapely.strtree import STRtree
import door_detector as dd
from unittest.mock import patch
import source_native_swing as s
from source_native_swing_geometry import fit_parts

def fixture(angle=0,mirror=1,split_arc=False,split_leaf=False,rename=False):
    rows=[]
    def add(k,pts,closed=False):rows.append({'source_path':k,'part':0,'points':pts,'closed':closed,'width_pdf_pt':.1})
    def rect(k,x0,y0,x1,y1):add(k,[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]],True)
    curve=lambda r,center,angles:[(np.array(center)+r*np.array([math.cos(a),math.sin(a)])).tolist()for a in angles]
    small=curve(400,[0,0],np.linspace(0,math.pi/2,6));large=curve(900,[0,1300],np.linspace(0,-math.pi/2,9))
    add(1,small)
    if split_arc:add(2,large[:5]);add(3,large[4:])
    else:add(2,large)
    if split_leaf:
        pts=[[0,0],[400,0],[400,36],[0,36],[0,0]]
        for i,(a,b)in enumerate(zip(pts,pts[1:])):add(10+i,[a,b])
    else:rect(10,0,0,400,36)
    rect(15,0,1264,900,1300);rect(20,-70,-30,0,0);rect(21,-70,1300,0,1330)
    c,t=math.cos(math.radians(angle)),math.sin(math.radians(angle));mat=np.array([[c,-t],[t,c]])@np.diag([mirror,1])
    for row in rows:
        world=[(mat@np.array(p)+[5000,6000]).tolist()for p in row['points']]
        row['points']=[[x/100,-y/100]for x,y in world]
    if rename:
        mapping={q['source_path']:9871-37*i for i,q in enumerate(rows)}
        for q in rows:q['source_path']=mapping[q['source_path']]
    binding=s.make_binding(rows,100,'0'*64,[0,0,200,200],{str(q['source_path']):['l']for q in rows})
    elements=[dd.Element(q['source_path'],0,[[x*100,-y*100]for x,y in q['points']],q['closed'])for q in rows]
    return elements,binding

def baseline(rows,binding):
    old=copy.deepcopy(max(rows,key=lambda q:q['radius_mm']));old.update(id='DOOR_LEAF_051',opening_id='DOOR_OPENING_050',opening_kind='single_leaf',partner_leaf_ids=[])
    old.pop('partner_arc_sources',None)
    # Existing successful geometry and identities are not replaced by the new
    # family; their exact component and measurement dictionaries must survive.
    old['leaf_geometry']={'method':'successful_legacy_native_leaf','kept_measurement':123.}
    raw={(q['source_path'],q['part']):q for q in binding['strokes']}
    lines=[{'points':raw[tuple(q['source'])]['points'],'source_path':q['source'][0],'part':q['source'][1],
        'role':q['role'],'door_id':old['id'],'opening_id':old['opening_id']}for q in old['components']]
    return {'summary':{'mm_per_pdf_point':100,'calibration_status':'test','quantity_release_allowed':False},'doors':[old],
        'door_lines':lines,'openings':[{'id':'DOOR_OPENING_050','kind':'single_leaf','leaf_ids':[old['id']]}],
        'door_frames':[{'opening_id':'DOOR_OPENING_050','leaf_ids':[old['id']],'kind':'single_leaf','axis_pdf':[[50,-60],[50,-73]],'jambs':[],'status':'incomplete'}],
        'door_assemblies':[{'id':'DOOR_BLOCK_050','opening_id':'DOOR_OPENING_050','leaf_ids':[old['id']]}]}

def shared_jamb_fixture():
    _,first=fixture();_,second=fixture();raw=copy.deepcopy(first['strokes'])
    for row in copy.deepcopy(second['strokes']):
        row['source_path']+=100;row['points']=[[x,y-13.3]for x,y in row['points']];raw.append(row)
    binding=s.make_binding(raw,100,'0'*64,[0,0,200,200],{str(q['source_path']):['l']for q in raw})
    elements=[dd.Element(q['source_path'],0,[[x*100,-y*100]for x,y in q['points']],q['closed'])for q in raw]
    data={'summary':{'mm_per_pdf_point':100,'calibration_status':'test','quantity_release_allowed':False},
        'doors':[],'openings':[],'door_lines':[],'door_frames':[],'door_assemblies':[]}
    return elements,binding,data

class NativeSwingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.elements,cls.binding=fixture(split_arc=True,split_leaf=True);cls.rows,_=s.detect(cls.elements,100,cls.binding)
    def test_two_independent_ordinary_native_leaves(self):
        self.assertEqual(len(self.rows),2);self.assertTrue(s.validate_proposals(self.rows,self.binding))
        self.assertEqual({len(r['arc_sources'])for r in self.rows},{1,2});self.assertTrue(any(len(r['leaf_sources'])==4 for r in self.rows))
    def test_missing_real_leaf_cap(self):
        elements,binding=fixture(split_arc=True,split_leaf=True);badkey=(13,0)
        binding['strokes']=[q for q in binding['strokes']if(q['source_path'],q['part'])!=badkey];binding['native_vectors_sha256']=s.digest(binding['strokes'])
        rows,_=s.detect([e for e in elements if e.key!=badkey],100,binding);self.assertFalse(any(r.get('partner_arc_sources')for r in rows))
    def test_missing_jamb_cannot_be_guessed(self):
        elements,binding=fixture();binding['strokes']=[q for q in binding['strokes']if q['source_path']!=21];binding['native_vectors_sha256']=s.digest(binding['strokes'])
        rows,_=s.detect([e for e in elements if e.source_path!=21],100,binding);self.assertEqual(rows,[])
    def test_no_full_source_binding(self):
        bad=copy.deepcopy(self.binding);bad['full_page_scope']=False
        with self.assertRaises(ValueError):s.detect(self.elements,100,bad)
    def test_modified_native_vertex_rejected(self):
        rows=copy.deepcopy(self.rows);rows[0]['source_parts_mm'][0]['points'][1][0]+=.3
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_dummy_axis_is_not_a_proof(self):
        rows=copy.deepcopy(self.rows);rows[0]['axis_evidence']={'axis_mm':[[0,0],[0,1300]]}
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_wrong_native_vertex_ref(self):
        rows=copy.deepcopy(self.rows);rows[0]['axis_evidence']['jambs'][0]['native_vertex_refs'][0]['vertex']=999
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_complete_jamb_payload_cannot_be_empty(self):
        rows=copy.deepcopy(self.rows);rows[0]['axis_evidence']['jambs'][0]['native_parts']=[]
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_jamb_source_closure_cannot_be_relabelled(self):
        rows=copy.deepcopy(self.rows);part=rows[0]['axis_evidence']['jambs'][0]['native_parts'][0];part['closed']=not part['closed']
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_partner_source_binding_must_be_reciprocal(self):
        rows=copy.deepcopy(self.rows);rows[0]['partner_arc_sources']=[[999,0]]
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_inflated_source_precision(self):
        bad=copy.deepcopy(self.binding);bad['precision_mm']=10.
        with self.assertRaises(ValueError):s.validate_proposals(self.rows,bad)
    def test_proposal_binding_precision_cannot_be_relabelled(self):
        rows=copy.deepcopy(self.rows);rows[0]['source_binding']['precision_mm']=100
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_fake_angular_precision_witness(self):
        rows=copy.deepcopy(self.rows);rows[0]['source_precision_angular_reversals']=[{'actual_negative_angle_rad':1}]
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_gap_metadata_cannot_be_zeroed(self):
        rows=copy.deepcopy(self.rows);r=next(r for r in rows if r['native_arc_join_witnesses']);r['native_arc_join_witnesses'][0]['gap_mm']=1.
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_source_fit_cannot_be_replaced(self):
        rows=copy.deepcopy(self.rows);rows[0]['radius_mm']+=3
        with self.assertRaises(ValueError):s.validate_proposals(rows,self.binding)
    def test_material_or_acceptance_cannot_be_promoted(self):
        for field,value in [('material','steel'),('nominal_width_mm',900),('height_mm',2100),('engineer_approved',True),('quantity_release_allowed','false'),('arc_completed_to_90_degrees',True)]:
            rows=copy.deepcopy(self.rows);rows[0][field]=value
            with self.assertRaises(ValueError,msg=field):s.validate_proposals(rows,self.binding)
    def test_pair_commit_is_atomic(self):
        data=baseline(self.rows,self.binding);before=copy.deepcopy(data)
        with self.assertRaises(ValueError):s.enrich(data,self.rows[:1],self.binding)
        self.assertEqual(data,before)
    def test_existing_leaf_and_opening_owner_exact(self):
        data=baseline(self.rows,self.binding);before=copy.deepcopy(data);out=s.enrich(data,self.rows,self.binding)
        self.assertEqual(data,before);self.assertEqual(len(out['doors']),2);self.assertEqual(len(out['openings']),1)
        kept=next(q for q in out['doors']if q['id']=='DOOR_LEAF_051');self.assertEqual(kept['components'],data['doors'][0]['components']);self.assertEqual(kept['leaf_geometry'],data['doors'][0]['leaf_geometry'])
        self.assertEqual(kept['opening_id'],'DOOR_OPENING_050');self.assertEqual(out['openings'][0]['kind'],'double_leaf')
    def test_foreign_window_owner_rejects_whole_pair(self):
        data=baseline(self.rows,self.binding);small=min(self.rows,key=lambda q:q['radius_mm']);part=small['leaf_sources'][0]
        data['window_profiles']=[{'source_parts':[part],'owners':['WINDOW_EXISTING'],'points':[[0,0],[1,0]]}]
        out,changes=s.reconcile(data,self.rows);self.assertIs(out,data);self.assertTrue(any(q['action']=='rejected_existing_window_facade_or_gate_part_owner'for q in changes))
    def test_foreign_physical_owner_is_not_stolen(self):
        data=baseline(self.rows,self.binding);small=min(self.rows,key=lambda q:q['radius_mm']);part=next(q for q in small['source_parts_mm']if q['role']!='swing_arc')
        data['doors'].append({'id':'FOREIGN','arc_source':[999,0],'components':[{'source':[999,0]}]})
        data['door_lines'].append({'door_id':'FOREIGN','opening_id':'OTHER','source_path':999,'part':0,'points':[[x/100,-y/100]for x,y in part['points']]})
        out,changes=s.reconcile(data,self.rows);self.assertIs(out,data);self.assertTrue(any(q['action']=='rejected_foreign_physical_ink_owner'for q in changes))
    def test_native_display_union_and_no_duplicate_ink(self):
        out=s.enrich(baseline(self.rows,self.binding),self.rows,self.binding);ledger=out['source_native_swing_global_interval_ledger'];atoms=ledger['supplemental']
        lines=[LineString(q['points'])for q in atoms];tree=STRtree(lines)
        for i,line in enumerate(lines):
            for j in tree.query(line):
                if int(j)>i:self.assertLessEqual(line.intersection(lines[int(j)]).length,1e-10)
        self.assertFalse(ledger['legacy_conflicts']);self.assertAlmostEqual(ledger['checks']['length_error'],0.,places=9)
        for atom in atoms:
            self.assertFalse(atom['invented_closing_edges']);self.assertTrue(atom['native_ink_only'])
            for ref in atom['references']:self.assertGreaterEqual(min(ref['source_parameter_interval']),0);self.assertLessEqual(max(ref['source_parameter_interval']),1)
    def test_renderer_adds_only_actual_native_lines_no_hatch_void(self):
        from door_assemblies import add_cad_door_blocks
        out=s.enrich(baseline(self.rows,self.binding),self.rows,self.binding);doc=pipeline.ezdxf.new();doc.layers.new('D');doc.appids.new('AR_PLAN_PASS')
        add_cad_door_blocks(doc,out['door_assemblies'],'D',lambda points:points)
        native=[e for block in out['door_assemblies']for e in doc.blocks['AR_'+block['id']]]
        self.assertTrue(native);self.assertTrue(all(e.dxftype()=='LINE'for e in native));self.assertEqual(len(list(doc.modelspace().query('INSERT'))),1)
    def test_two_new_blocks_share_one_physical_jamb_interval(self):
        elements,binding,data=shared_jamb_fixture();rows,_=s.detect(elements,100,binding);self.assertEqual(len(rows),4)
        out=s.enrich(data,rows,binding);self.assertEqual(len(out['openings']),2)
        ledger=out['source_native_swing_global_interval_ledger']
        shared=[q for q in ledger['supplemental']if len({c.get('original_record_id')for c in q['claims']if not c['legacy']})>1]
        self.assertTrue(shared);self.assertTrue(any(v['covered_by_native_peer']for v in out['source_native_swing_interval_ledger'].values()))
        displayed=[q for values in out['source_native_swing_display_intervals'].values()for q in values]
        self.assertEqual(len(displayed),len(ledger['supplemental']))
    def test_shared_frame_window_facade_conflict_remains_reference_only(self):
        elements,binding,data=shared_jamb_fixture();rows,_=s.detect(elements,100,binding)
        profile=next(q for q in binding['strokes']if q['source_path']==21)
        for layer in('window_profiles','facade_subsystem_profiles'):
            data[layer]=[{'source_path':21,'part':0,'points':profile['points'],'owners':[layer]}]
        out=s.enrich(data,rows,binding);ledger=out['source_native_swing_global_interval_ledger']
        self.assertTrue(ledger['covered_by_legacy']);self.assertTrue(ledger['legacy_conflicts'])
        self.assertEqual(out['window_profiles'],data['window_profiles']);self.assertEqual(out['facade_subsystem_profiles'],data['facade_subsystem_profiles'])
        self.assertTrue(all(v['legacy_conflicts']for v in out['source_native_swing_interval_ledger'].values()))
    def test_rotation_mirror_and_source_renaming(self):
        for angle,mirror,rename in[(37,1,False),(112,-1,False),(0,1,True)]:
            elements,binding=fixture(angle=angle,mirror=mirror,split_arc=True,split_leaf=True,rename=rename);rows,_=s.detect(elements,100,binding)
            self.assertEqual(len(rows),2,(angle,mirror,rename));self.assertTrue(s.validate_proposals(rows,binding))
            self.assertTrue(all(r['engineer_approved']is False and r['material']is None for r in rows))
    def test_nonparking_context_is_identity_and_does_not_read_a_page(self):
        class ForbiddenPage:
            def __getattribute__(self,key):raise AssertionError('page should not be read')
        data={'sentinel':'no pilot geometry fixture'}
        self.assertIs(s.enrich_from_page(data,ForbiddenPage(),None,'Секция. План этажа','0'*64),data)
    def test_title_rename_does_not_control_enabled_public_entrypoint(self):
        data=baseline(self.rows,self.binding);data['summary']['crop_pdf_display_pt']=[0,0,200,200]
        outputs=[]
        with patch.object(s,'binding_from_page',return_value=self.binding),patch.object(dd,'extract_elements',return_value=self.elements):
            for title in('Автостоянка','Лист без названия','Renamed native geometry'):
                outputs.append(s.enrich_from_page(data,object(),[],title,'0'*64,enabled=True))
        self.assertEqual(outputs[0],outputs[1]);self.assertEqual(outputs[1],outputs[2]);self.assertEqual(len(outputs[0]['doors']),2)
    def test_nonboolean_capability_rejected(self):
        with self.assertRaises(ValueError):s.enrich_from_page({},object(),[],'Любое название','0'*64,enabled='false')
    def test_existing_physical_frame_is_not_silently_removed(self):
        data=baseline(self.rows,self.binding);data['door_frames'][0]['jambs']=[{'geometry':{'type':'Polygon','coordinates':[[[0,0],[1,0],[1,1],[0,0]]]}}]
        before=copy.deepcopy(data);out,changes=s.reconcile(data,self.rows)
        self.assertIs(out,data);self.assertEqual(data,before)
        self.assertTrue(any(q['action']=='rejected_existing_physical_frame_requires_explicit_delta_review'for q in changes))

if __name__=='__main__':unittest.main(verbosity=2)
