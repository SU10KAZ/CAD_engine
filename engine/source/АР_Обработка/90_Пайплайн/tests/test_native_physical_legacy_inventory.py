"""Compare the inventory with real configured Scene and in-memory CAD blocks."""
import sys
sys.dont_write_bytecode=True
import unittest,copy,math
import architecture_pass as ap
import architecture_transfer as transfer
from shapely.geometry import LineString
from native_physical_legacy_inventory import physical_legacy_inventory
from source_native_swing_intervals import normalize_source_ink,_expanded_physical_inventory
from door_assemblies import add_cad_door_blocks
import pipeline

FIELDS={'window_profiles':'profiles','facade_subsystem_profiles':'subsystem','display_shared':'qa',
    'masonry':'masonry','insulation':'insulation','compound_core':'frame_zone'}
def source(k,points=None):return {'source_path':k,'part':0,'points':points or[[0,0],[10,0]],'closed':False,'width_pdf_pt':.1}
def core():return {k:[]for k in('insulation','masonry','monolith','cladding','compound_boards','compound_core','profiles',
    'door_lines','wall_contours','screens','masonry_underlays_requiring_review','thin_contours','unresolved_hatches','shared',
    'door_frames','door_assemblies','window_profiles','facade_subsystem_profiles','facade_review_candidates','display_shared')}
def setup_row(field,row,parent_flags=None):
    data=core()
    if field in('masonry','insulation','compound_core'):
        data[field]=[{'geometry':{'type':'Polygon','coordinates':[[[0,0],[10,0],[0,5],[0,0]]]},
            'source_path':42,'hatch_lines':[row],**(parent_flags or{})}]
    else:data[field]=[row]
    return data
def call(data,raw=None,updated=()):
    return normalize_source_ink([{**source(1),'id':'NEW0','opening_id':'NEW','owners':['NEW']}],data,raw or[source(1),source(2)],updated)
def claims(result):return[q for a in result['covered_by_legacy']for q in a['claims']if q['legacy']]
def block(label,parts,native=False,native_parts=None):
    return {'id':label,'axis_pdf':[[0,0],[1,0]],'leaf_and_swing_parts':parts,'native_source_reference_only':native,
        'native_source_display_intervals':native_parts or[],'frame_parts':[],'opening':{},'leaf_count':1,
        'sizes':{'frame_outer_width_mm_measured':None}}

class PhysicalInventoryTests(unittest.TestCase):
    def setUp(self):transfer.configure_transfer_styles()
    def test_scene_ignored_flags_and_body_flags(self):
        for field,layer in FIELDS.items():
            for flags in ({},{'render':False},{'physical_export_allowed':False},{'role':'diagnostic'},{'role':'source_context_only'}):
                with self.subTest(field=field,flags=flags):
                    row={**source(2),**flags};data=setup_row(field,row,{'render':False})
                    self.assertTrue(any(q.equals(LineString(row['points']))for q in ap.ArchitectureScene(data).layers[layer]['lines']))
                    r=call(data);self.assertFalse(r['supplemental']);self.assertTrue(r['covered_by_legacy'])
    def test_unbound_selected_refuses_and_unrelated_edges_remain_ignored(self):
        for field in FIELDS:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError,'no source references'):call(setup_row(field,{'points':[[4,0],[6,0]]}))
                self.assertFalse(call(setup_row(field,{'points':[[20,0],[30,0]]}))['covered_by_legacy'])
                # A source-bound participating middle edge must not validate
                # the unsupported nonparticipating first/last edges.
                data=setup_row(field,source(2,[[4,5],[4,0],[6,0],[6,5]]))
                self.assertTrue(call(data,[source(1),source(2,[[4,0],[6,0]])])['covered_by_legacy'])
    def test_per_path_parent_and_default_or_explicit_owners(self):
        for explicit in(False,True):
            data={'window_profiles':[{**source(2),**({'owners':['W']}if explicit else{})}],
                'facade_subsystem_profiles':[{**source(2),**({'owners':['F']}if explicit else{})}]}
            r=call(data);observed=claims(r);self.assertEqual(len(observed),2)
            for q in observed:
                path=q['physical_parent_reference_path'];field=path.split('/')[0]
                self.assertEqual(q['physical_parent_reference'],{'field':field,'row':0})
                self.assertEqual(q['owners'],[('W'if field=='window_profiles'else'F')if explicit else'legacy:'+path])
    def test_scene_loose_door_and_gate_rows_survive_unrelated_assembly(self):
        for field,assembly,layer in(('door_lines','door_assemblies','doors'),('gate_lines','gate_assemblies','gates')):
            data=core();data[field]=[source(2)];data[assembly]=[block('FAR',[source(3,[[20,0],[30,0]])])]
            self.assertTrue(ap.ArchitectureScene(data).layers[layer]['lines'])
            r=call(data);self.assertFalse(r['supplemental'])
            self.assertEqual(claims(r)[0]['physical_parent_reference_path'],field+'/0')
            self.assertEqual(claims(r)[0]['physical_render_targets'],['scene'])
    def test_CAD_native_branch_and_scene_closure_branch_are_independent(self):
        for field in('door_assemblies','gate_assemblies','closure_assemblies'):
            native={**source(2),'references':[{'source_path':2,'part':0,'source_segment':0}]}
            data={field:[block('NATIVE',[source(3,[[20,0],[30,0]])],True,[native])]}
            r=call(data);self.assertFalse(r['supplemental'])
            self.assertTrue(all('/native_source_display_intervals/'in q['physical_parent_reference_path']for q in claims(r)))
            doc=pipeline.ezdxf.new('R2018');doc.appids.new('AR_PLAN_PASS')
            add_cad_door_blocks(doc,data[field],'0',lambda pts:pts)
            lines=list(doc.blocks['AR_NATIVE'].query('LINE'));self.assertEqual(len(lines),1)
            self.assertEqual(list(lines[0].dxf.start)[:2],[0.,0.]);self.assertEqual(list(lines[0].dxf.end)[:2],[10.,0.])
        data=core();data['closure_assemblies']=[block('CLOSURE',[source(2)],True,[{**source(3,[[20,0],[30,0]]),'references':[{'source_path':3,'part':0,'source_segment':0}]}])]
        self.assertTrue(ap.ArchitectureScene(data).layers['closures']['lines'])
        self.assertEqual(claims(call(data))[0]['physical_render_targets'],['scene'])
    def test_scene_threshold_and_native_positive_threshold(self):
        for amount in(1e-8,1e-11,1e-12):
            # At zero offset, the boundary value is exact in both computations.
            tiny=source(2,[[0,0],[amount,0]])
            self.assertFalse(ap.ArchitectureScene(setup_row('window_profiles',tiny)).layers['profiles']['lines'])
            self.assertFalse(call({'window_profiles':[tiny]})['covered_by_legacy'])
            self.assertTrue(call({'door_assemblies':[block('TINY',[tiny])]})['covered_by_legacy'])
    def test_native_CAD_LINE_uses_first_two_points_only(self):
        native={'points':[[0,0],[4,0],[10,0]],'references':[{'source_path':2,'part':0,'source_segment':0}]}
        r=call({'door_assemblies':[block('PREFIX',[],True,[native])]})
        self.assertEqual(sum(math.dist(*q['points'])for q in r['covered_by_legacy']),4)
        self.assertEqual(sum(math.dist(*q['points'])for q in r['supplemental']),6)
    def test_display_map_reference_adapter_and_updated_self_coverage(self):
        atom={'points':[[0,0],[10,0]],'references':[{'source_path':2,'part':0,'source_segment':0}]}
        data=core();data.update(source_native_swing_updated_openings=['OTHER'],source_native_swing_display_intervals={'OTHER':[atom]})
        self.assertTrue(ap.ArchitectureScene(data).layers['doors']['lines'])
        self.assertFalse(call(data)['supplemental'])
        self.assertFalse(call(data,updated=['OTHER'])['covered_by_legacy'])
    def test_duplicate_same_path_targets_merge_without_duplicate_claim(self):
        data={'closure_assemblies':[block('CLOSURE',[source(2)])]}
        observed=claims(call(data));self.assertEqual(len(observed),1)
        self.assertEqual(observed[0]['physical_render_targets'],['cad','scene'])
    def test_viewer_only_and_replaced_fields_do_not_own_scene_ink(self):
        data={k:[source(2)]for k in('thin_contours','shared','profiles')}
        data['architectural_source_candidates']=[{'display_native_ink':[source(2)]}]
        self.assertFalse(call(data)['covered_by_legacy'])

if __name__=='__main__':unittest.main()
