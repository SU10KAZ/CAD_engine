"""Transfer isolation and uncertain scale must survive the move beyond a pilot."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from architecture_transfer import choose_scale,recognition_only,analysis_region,locate_regions,cad_export,configure_transfer_styles,EmptyCadGeometry
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
from shapely.geometry import box,MultiPolygon
import full_plan_pass as fp
from plan_layers import analyze


class TransferTests(unittest.TestCase):
    def test_fixed_retry_scale_must_belong_to_the_same_source_pdf(self):
        from architecture_transfer import run_view
        with self.assertRaisesRegex(RuntimeError,'another source PDF'):
            run_view(None,None,{'pdf_page':1},{},1,{'source_sha256':'current',
                'source_view_inputs':{'1:1':{'source_sha256':'different'}}},None)

    def test_unknown_scale_does_not_inherit_pilot_scale(self):
        self.assertEqual(choose_scale({'status':'unknown'},[]),(None,'unknown','needs_review'))
        scale,basis,status=choose_scale({'status':'unknown'},[100])
        self.assertAlmostEqual(scale,100*25.4/72)
        self.assertEqual((basis,status),('printed_scale_only','needs_review'))
        self.assertIsNone(choose_scale({'status':'unknown'},[100,200])[0])

    def test_fitted_scale_keeps_unresolved_dimension_checks(self):
        self.assertEqual(choose_scale({'status':'needs_review','mm_per_pdf_point_fitted':35.2},[100]),
                         (35.2,'dimension_chains','needs_review'))

    def test_new_view_cannot_fall_back_to_pilot_facade(self):
        with self.assertRaisesRegex(ValueError,'independently detected'):
            analyze(False,view_context={'pdf_page':69},persist=False)

    def test_recognition_cannot_read_any_native_cad_or_pilot_results(self):
        for path in (p.PROJECT/'anything.dwg',p.PROJECT/'anything.dxf',
                     p.ROOT/'Пилот_Лист_9/Окна_проверка.json',
                     p.ROOT/'12_Проемы_и_границы_МОП/06_Данные/anything.json'):
            with self.subTest(path=path),recognition_only(),self.assertRaisesRegex(RuntimeError,'Recognition attempted'):
                path.read_bytes()

    def test_region_margin_is_scaled_and_clipped_to_source_context(self):
        self.assertEqual(analysis_region([100,100,200,200],[95,0,300,300],100),[95,78,222,222])

    def test_one_unprinted_dimension_does_not_define_metric_recognition(self):
        result={'status':'needs_review','mm_per_pdf_point_fitted':28.8,'fit_controls':1,'heldout_controls':0,'fit_chains':1,'heldout_chains':0}
        self.assertIsNone(choose_scale(result,[])[0])
        scale,basis,status=choose_scale(result,[200])
        self.assertAlmostEqual(scale,200*25.4/72)
        self.assertEqual((basis,status),('printed_scale_only','needs_review'))

    def test_two_plan_captions_keep_table_out_of_view_selection(self):
        doc=p.fitz.open();page=doc.new_page(width=1000,height=700)
        captions=[{'text':'План этажа','bbox':[150,40,250,55]},
                  {'text':'План антресоли','bbox':[600,40,700,55]}]
        drawings=[]
        for start in (100,550):
            for i in range(10):drawings.append({'type':'f','fill':(.753,.753,.753),'rect':p.fitz.Rect(start+i*8,100,start+i*8+4,450)})
        # The explication has thick black strokes but no architectural fills.
        for i in range(30):drawings.append({'type':'s','color':(0,0,0),'width':.5,'rect':p.fitz.Rect(850,80+i*10,990,80+i*10)})
        with patch.object(p,'native_spans',return_value=captions):regions=locate_regions(page,drawings,True)
        self.assertEqual(len(regions),2)
        self.assertLess(regions[1]['crop'][2],850)
        self.assertFalse(any(q['approved']for q in regions))
        doc.close()

    def test_multipart_qa_regions_export_as_lines_without_material_hatches(self):
        scene=SimpleNamespace(layers={k:{'polygons':[],'lines':[]}for k in fp.STYLES})
        scene.layers['qa']['polygons']=[MultiPolygon([box(1,1,2,2),box(5,5,6,6)])]
        data={'summary':{'pdf_page':69,'mm_per_pdf_point':70,'crop_pdf_display_pt':[0,0,10,10],
                         'source_sha256':'synthetic','dataset_id':'synthetic'},'door_assemblies':[]}
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=cad_export(data,scene,folder)
            doc=p.ezdxf.readfile(folder/result['file']);entities=list(doc.modelspace())
            self.assertEqual(len(entities),2)
            self.assertTrue(all(q.dxftype()=='LWPOLYLINE'for q in entities))
            self.assertEqual(result['audit_errors'],0)

    def test_repeated_view_rendering_keeps_qa_out_of_material_order_graph(self):
        with patch.object(fp,'STYLES',dict(fp.STYLES)):
            configure_transfer_styles();first=dict(fp.STYLES)
            configure_transfer_styles()
            self.assertEqual(fp.STYLES,first)
            self.assertIn('qa_rooms',fp.STYLES)

    def test_upload_export_rejects_an_empty_dxf_before_writing(self):
        scene = SimpleNamespace(layers={k: {'polygons': [], 'lines': []} for k in fp.STYLES})
        data = {'summary': {'pdf_page': 1, 'mm_per_pdf_point': 70, 'crop_pdf_display_pt': [0, 0, 10, 10]},
                'door_assemblies': []}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with self.assertRaises(EmptyCadGeometry):
                cad_export(data, scene, folder, require_geometry=True)
            self.assertEqual(list(folder.iterdir()), [])


if __name__=='__main__':unittest.main()
