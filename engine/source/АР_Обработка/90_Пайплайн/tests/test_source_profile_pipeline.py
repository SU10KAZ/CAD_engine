"""Exercise run_view control flow with real source detector, binder and CAD exporter.

Unrelated recognizers and raster/report writers are stubs on a synthetic PDF.
"""
from contextlib import ExitStack
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
import pipeline as p
import architecture_transfer as at
import scale_validation
import source_profile_connections as api
from source_profile_connections import runtime as r
from test_source_profile_connections import fixture,transformed


class PipelineHookTests(unittest.TestCase):
    def exercise(self,runflag,viewflag,*,fixed=False):
        with tempfile.TemporaryDirectory(prefix='profile_pipeline_unit_') as directory:
            root=Path(directory);pdfpath=root/'source.pdf';doc=p.fitz.open();page=doc.new_page(width=1400,height=400)
            source=transformed(fixture(),0,(150,200),1)
            for row in source['rows']:page.draw_line(*map(p.fitz.Point,row['points']),color=(0,0,0),width=.05)
            doc.save(pdfpath);doc.close();trace=[]
            digest=p.digest(pdfpath);crop=[0.,0.,1400.,400.]
            region={'crop':crop,'core':crop,'analysis_crop':crop,'source_profile_connection_review':viewflag}
            run={'source_sha256':digest,'source_profile_connection_review':runflag,'engine_manifest_sha256':'b'*64,'baseline_version':'synthetic','jobs':[]}
            if fixed:
                run['source_view_inputs']={'1:1':{'source_sha256':digest,'analysis_crop':crop,'mm_per_pdf_point':1.,
                  'scale_certificate_sha256':'c'*64,'source_profile_connection_review':viewflag}}
            record={'pdf_page':1,'title':'Synthetic source profiles','scale_labels':[],'floors':[]}
            def analyze(*a,**k):
                trace.append('core_recognizer')
                self.assertIn('source_prepare_returned',trace)
                d={key:[] for key in ('monolith','masonry','insulation','cladding','doors','common_rooms','door_lines',
                    'door_assemblies','door_frames','profiles','window_profiles','facade_subsystem_profiles','wall_contours','screens',
                    'masonry_underlays_requiring_review','thin_contours','unresolved_hatches','shared','display_shared')}
                d['summary']={'source_sha256':digest,'pdf_page':1,'crop_pdf_display_pt':crop,'mm_per_pdf_point':1.,'calibration_status':'needs_review'}
                return d
            def topology(data,*a):trace.append('topology');return data,{'portals':{'portals':[]}}
            realprepare=api.prepare_from_pdf;realattach=api.attach_to_data
            def prepare(*a,**k):
                self.assertNotIn('core_recognizer',trace);q=realprepare(*a,**k);trace.append('source_prepare_returned');return q
            def attach(data,q,**kwargs):
                self.assertIn('topology',trace);trace.append('ownership_attach');return realattach(data,q,**kwargs)
            patches=[(at,'CODE',Path(scale_validation.__file__).parent),(at,'save_run',lambda *a:None),
              (p,'source',lambda:pdfpath),(at.sv,'analyze',lambda *a,**k:{'status':'needs_review'}),
              (at,'choose_scale',lambda *a:(1.,'synthetic_source','needs_review')),
              (at,'fresh_bays',lambda *a:([],[])),(at.plan_layers,'analyze',analyze),
              (at.arch,'recognize_architecture',lambda data,*a:data),(at,'apply_topology',topology),
              (at.audit,'fill_coverage',lambda *a:{'missing_monolith_source_paths':[],'unassigned_hatched_white_fills':[]}),
              (at.audit,'door_arc_coverage',lambda *a:{'unassigned_arc_candidates':[]}),
              (at.fp,'source_image',lambda *a:(Image.new('RGB',(4,4),'white'),.001)),
              (at,'view_report',lambda *a:None),(api,'prepare_from_pdf',prepare),(api,'attach_to_data',attach)]
            import ground_floor_glazing,door_assemblies,parking_review,review_annotations,room_schedule
            patches += [(ground_floor_glazing,'enrich_stepped',lambda data,*a:data),(door_assemblies,'build_door_assemblies',lambda data:[]),
              (parking_review,'write_preview',lambda *a:None),(parking_review,'write',lambda *a:{}),
              (review_annotations,'attach',lambda *a:None),(room_schedule,'diagnostics',lambda *a:{'missing_plan_labels':0,'boundaries_requiring_review':0})]
            with ExitStack() as stack,p.fitz.open(pdfpath) as doc:
                for obj,name,value in patches:stack.enter_context(patch.object(obj,name,value))
                job=at.run_view(doc[0],doc[0].get_drawings(),record,region,1,run,root)
            self.assertEqual(job['status'],'needs_review',job.get('error'))
            folder=root/job['folder']
            with gzip.open(folder/'Геометрия.json.gz','rt',encoding='utf-8') as f:data=json.load(f)
            cad=json.loads((folder/'Контроль_CAD.json').read_text(encoding='utf-8-sig'))
            self.assertLess(trace.index('source_prepare_returned'),trace.index('core_recognizer'))
            self.assertLess(trace.index('topology'),trace.index('ownership_attach'))
            if runflag and viewflag:
                self.assertEqual(data['source_profile_connection_review']['source_connections'],1)
                self.assertGreater(cad['layers'][r.CAD_KEY],0)
            else:
                self.assertNotIn('source_profile_connection_review',data)
                self.assertNotIn(r.CAD_KEY,cad['layers'])
            self.assertFalse(data['summary']['quantity_release_allowed'])
            return data,cad
    def test_source_before_core_attach_after_topology_and_real_amber_cad(self):
        self.exercise(True,True)
    def test_disabled_views_have_no_metadata_or_extra_cad_layer(self):
        for runflag,viewflag in [(True,False),(False,True),(False,False)]:self.exercise(runflag,viewflag)
    def test_fixed_input_capability_is_used(self):
        self.exercise(True,True,fixed=True)

if __name__=='__main__':unittest.main(verbosity=2)
