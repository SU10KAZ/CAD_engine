"""Runtime contracts on synthetic native PDF; no project drawings are fixtures."""
import copy
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pipeline as p
from source_profile_connections import runtime as r
from source_profile_connections.pdf_source import SourceBindingError, coordinate_precision_mm
from test_source_profile_connections import fixture, run, transformed
from scene_test_utils import attach_actual,scene_for


def prepared():
    d=fixture()
    binding={'source_sha256':'a'*64,'pdf_page':1,'source_view':1,
             'crop_pdf_display_pt':[0.,0.,1400.,400.],'mm_per_pdf_point':1.,
             'calibration_status':'needs_review','coordinate_frame':'native_pdf_display_pt','family':r.FAMILY}
    return r.PreparedConnections(binding,run(d),d['rows'],[],{})


def core(q):
    return {'summary':{k:v for k,v in q.binding.items() if k not in ('coordinate_frame','family')},
            **{key:[] for key in r.LEGACY_LAYERS},'door_assemblies':[],
            'pilot_contract':{'door_blocks':65,'leaves':67,'common_rooms':8}}


class RuntimeTests(unittest.TestCase):
    def test_default_off_has_no_access_or_fields(self):
        trap=SimpleNamespace()
        self.assertIsNone(r.prepare_from_pdf(trap,None,scale=None,scale_status=None,
                      source_sha256=None,source_view=None))
        d={'protected':'pilot','65/67/8':True}
        self.assertIs(attach_actual(d,None),d)
    def test_two_explicit_boolean_capabilities(self):
        for runflag,viewflag,expected in [(False,False,False),(True,False,False),(False,True,False),(True,True,True)]:
            self.assertIs(r.review_enabled(runflag,viewflag),expected)
        for a,b in [(1,True),(True,'yes')]:
            with self.assertRaises(SourceBindingError):r.review_enabled(a,b)
    def test_attach_is_pure_unknown_and_idempotent(self):
        q=prepared();d=core(q);old=copy.deepcopy(d);out=attach_actual(d,q)
        self.assertEqual(d,old);self.assertIs(attach_actual(out,q),out)
        for key in d:
            if key!='summary':self.assertEqual(out[key],d[key])
        m=out['source_profile_connection_review']
        self.assertEqual(m['source_connections'],1);self.assertIsNone(m['window_unit_count'])
        for key in ('glass_material_confirmed','engineering_acceptance','quantity_release_allowed','fixed_or_operable_role_confirmed'):
            self.assertIs(m[key],False)
        self.assertTrue(all(x['element_class']==r.UNKNOWN_CLASS for x in out['source_profile_panel_review_parts']))
    def test_each_source_binding_field_is_checked(self):
        q=prepared()
        for key in ('source_sha256','pdf_page','source_view','crop_pdf_display_pt','mm_per_pdf_point','calibration_status'):
            d=core(q);d['summary'][key]=None
            with self.assertRaises(SourceBindingError):attach_actual(d,q)
    def test_stale_core_and_tampered_rows_are_rejected(self):
        q=prepared();out=attach_actual(core(q),q)
        for kind in ('core','rows'):
            d=copy.deepcopy(out)
            if kind=='core':d['door_lines'].append({'points':[[9000,0],[9000,10]],'source_path':9000,'part':0})
            else:
                row=d['source_profile_panel_review_parts'][0];row['points'][0]=[row['points'][0][0]+1,row['points'][0][1]]
            with self.assertRaises(SourceBindingError):attach_actual(d,q)
    def test_existing_other_family_is_owned_and_preserved(self):
        q=prepared();d=core(q)
        row={'points':[[-40,0],[500,0]],'source_parts':[[1000,0]],'owners':['other']}
        d['source_profile_panel_review_parts']=[row];d['window_profiles']=[row]
        out=attach_actual(d,q)
        self.assertEqual(out['source_profile_panel_review_parts'][0],row)
        self.assertTrue(out['source_profile_panel_references'])
    def test_unbound_own_rows_are_rejected(self):
        q=prepared();d=core(q);d['source_profile_panel_review_parts']=[{'evidence_family':r.FAMILY}]
        with self.assertRaises(SourceBindingError):attach_actual(d,q)
    def test_style_is_amber_and_conflict_is_rejected(self):
        old={'foo':('x',(1,2,3),'x',1)};out=r.with_cad_style(old)
        self.assertNotIn(r.CAD_KEY,old);self.assertEqual(out[r.CAD_KEY][1],(165,91,0))
        with self.assertRaises(SourceBindingError):r.with_cad_style({r.CAD_KEY:None})
    def test_scene_requires_style_and_forbids_polygons(self):
        q=prepared();d=attach_actual(core(q),q)
        with self.assertRaises(SourceBindingError):r.populate_review_scene(SimpleNamespace(layers={}),d)
        with self.assertRaises(SourceBindingError):r.populate_review_scene(SimpleNamespace(layers={r.CAD_KEY:{'polygons':[1]}}),d)
    def test_scene_preserves_tiny_native_interval(self):
        d={'source_profile_connection_review':{'enabled':True},'source_profile_panel_review_parts':[
          {'evidence_family':r.FAMILY,'element_class':r.UNKNOWN_CLASS,'native_ink_only':True,
           'invented_closing_edges':False,'points':[[0,0],[1e-10,0]]}]}
        s=SimpleNamespace(layers={r.CAD_KEY:{'polygons':[],'lines':[]}})
        r.populate_review_scene(s,d);self.assertEqual(s.layers[r.CAD_KEY]['lines'][0].length,1e-10)
    def test_precision_does_not_become_geometric_snapping(self):
        for scale in (True,0,-1,float('nan'),1e9):
            with self.assertRaises(SourceBindingError):coordinate_precision_mm([0,0,1400,400],scale)
    def test_native_pdf_wrapper_and_operator_proof(self):
        with tempfile.TemporaryDirectory(prefix='source_profile_unit_') as root:
            pdfpath=Path(root)/'source.pdf';doc=p.fitz.open();page=doc.new_page(width=1400,height=400)
            d=transformed(fixture(),0,(150,200),1)
            for row in d['rows']:
                page.draw_line(*[p.fitz.Point(x) for x in row['points']],color=(0,0,0),width=.05)
            doc.save(pdfpath);doc.close()
            digest=hashlib.sha256(pdfpath.read_bytes()).hexdigest()
            with p.fitz.open(pdfpath) as doc:
                kwargs=dict(scale=1.,scale_status='needs_review',source_sha256=digest,source_view=1,enabled=True)
                q=r.prepare_from_pdf(doc[0],[0,0,1400,400],**kwargs)
                self.assertEqual(len(q.evidence['accepted']),1)
                self.assertEqual(len(q.pdf_operator_proofs),19)
                self.assertTrue(all(x['operator_interval_proofs'] for x in q.pdf_operator_proofs))
                for key,value in [('source_sha256','0'*64),('source_view',True),('scale',True)]:
                    with self.assertRaises(SourceBindingError):r.prepare_from_pdf(doc[0],[0,0,1400,400],**{**kwargs,key:value})
                with self.assertRaises(SourceBindingError):r.prepare_from_pdf(doc[0],[-1,0,1400,400],**kwargs)
    def test_rotated_file_bound_pdf_uses_display_coordinates_once(self):
        with tempfile.TemporaryDirectory(prefix='source_profile_rotation_') as root:
            pdfpath=Path(root)/'rotated.pdf';doc=p.fitz.open();page=doc.new_page(width=1400,height=400)
            d=transformed(fixture(),0,(150,200),1)
            for row in d['rows']:
                page.draw_line(*map(p.fitz.Point,row['points']),color=(0,0,0),width=.05)
            page.set_rotation(90);doc.save(pdfpath);doc.close()
            with p.fitz.open(pdfpath) as doc:
                q=r.prepare_from_pdf(doc[0],list(doc[0].rect),scale=1.,scale_status='needs_review',
                    source_sha256=hashlib.sha256(pdfpath.read_bytes()).hexdigest(),source_view=1,enabled=True)
                self.assertEqual(len(q.evidence['accepted']),1)
                self.assertEqual(len(q.pdf_operator_proofs),19)
                self.assertEqual(q.binding['crop_pdf_display_pt'],[0.,0.,400.,1400.])
    def test_actual_material_native_hatch_keeps_existing_owner(self):
        q=prepared();d=core(q)
        d['masonry']=[{'source_path':5000,'hatch_lines':[{'source_path':1000,'part':0,'points':[[-40,0],[500,0]]}]}]
        old=copy.deepcopy(d);out=attach_actual(d,q)
        self.assertEqual(d,old);self.assertEqual(out['masonry'],d['masonry'])
        self.assertTrue(out['source_profile_panel_references'])
        self.assertIn('masonry_native_hatch_ink',out['source_profile_connection_review']['physical_inventory_rows'])
        self.assertTrue(any(x['display_owner']['layer']=='masonry_native_hatch_ink' for x in out['source_profile_panel_references']))
    def test_unbound_actual_qa_hatch_fails_only_when_selected(self):
        q=prepared();d=core(q);d['unresolved_hatches']=[[[-40,0],[500,0]]]
        with self.assertRaises(ValueError):attach_actual(d,q)
        d['unresolved_hatches']=[[[9000,0],[9100,0]]]
        self.assertEqual(attach_actual(d,q)['source_profile_connection_review']['source_connections'],1)
    def test_derived_material_boundary_is_not_native_source_owner(self):
        q=prepared();d=core(q);d['monolith']=[{'source_path':5000,'geometry':{'type':'Polygon','coordinates':[[[-40,0],[500,0],[500,10],[-40,0]]]}}]
        out=attach_actual(d,q)
        self.assertFalse(out['source_profile_panel_references'])
        self.assertEqual(out['monolith'],d['monolith'])
    def test_rendered_body_coverage_keeps_native_union_owner_and_aliases(self):
        from shapely.geometry import LineString
        from shapely.ops import unary_union
        q=prepared();d=core(q);d['monolith']=[{'source_path':5000,'geometry':{'type':'Polygon','coordinates':[[[-40,0],[500,0],[500,10],[-40,0]]]}}]
        out=attach_actual(d,q);m=out['source_profile_connection_review']
        covered=out['source_profile_panel_render_covered_intervals']
        self.assertTrue(covered);self.assertFalse(out['source_profile_panel_references'])
        self.assertTrue(all(x['render'] is False and x['native_source_interval_owner_retained'] and not x['body_boundary_promoted_to_native_ink'] for x in covered))
        ledger=unary_union([LineString(x['points']) for x in m['interval_ownership']['supplemental']])
        routed=unary_union([LineString(x['points']) for x in out['source_profile_panel_review_parts']+covered])
        self.assertEqual(ledger.symmetric_difference(routed).length,0)
        self.assertTrue(all(x['source_references'] for x in covered))
        self.assertIs(attach_actual(out,q),out)
    def test_changed_rendered_body_requires_fresh_binding(self):
        q=prepared();d=core(q);d['monolith']=[];out=attach_actual(d,q)
        out['monolith']=[{'geometry':{'type':'Polygon','coordinates':[[[0,0],[10,0],[10,10],[0,0]]]}}]
        with self.assertRaises(SourceBindingError):attach_actual(out,q)
    def test_active_attach_requires_configured_scene(self):
        q=prepared()
        with self.assertRaisesRegex(SourceBindingError,'configured Scene'):
            r.attach_to_data(core(q),q)
    def test_actual_override_and_stale_proxy_target(self):
        from shapely.geometry import mapping,Polygon
        q=prepared();d=core(q);d['monolith']=[{'geometry':mapping(Polygon([[-40,0],[500,0],[500,10],[-40,0]]))}]
        scene=scene_for(d);scene.layers['monolith']['polygons']=[]
        out=r.attach_to_data(d,q,scene=scene)
        self.assertFalse(out['source_profile_panel_render_covered_intervals'])
        scene=scene_for(d);out=r.attach_to_data(d,q,scene=scene)
        self.assertTrue(out['source_profile_panel_render_covered_intervals'])
        scene.layers['monolith']['polygons']=[]
        with self.assertRaisesRegex(SourceBindingError,'Scene changed'):
            r.install_review_scene(scene,out,__import__('architecture_transfer').fp.STYLES)
    def test_install_cannot_replace_the_actual_renderer_style_map(self):
        q=prepared();d=core(q);scene=scene_for(d);out=r.attach_to_data(d,q,scene=scene)
        with self.assertRaisesRegex(SourceBindingError,'styles differ'):
            r.install_review_scene(scene,out,{})
    def test_memory_only_pdf_has_no_false_file_binding(self):
        doc=p.fitz.open();page=doc.new_page()
        with self.assertRaises(SourceBindingError):r.prepare_from_pdf(page,list(page.rect),scale=1,scale_status='needs_review',source_sha256='0'*64,source_view=1,enabled=True)
        doc.close()

if __name__=='__main__':unittest.main(verbosity=2)
