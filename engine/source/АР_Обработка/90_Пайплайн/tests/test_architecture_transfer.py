"""Transfer isolation and uncertain scale must survive the move beyond a pilot."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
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

    def test_monolith_area_fill_is_split_from_walls_and_columns(self):
        from architecture_transfer import split_monolith_area_fills
        rule={'min_area_mm2':4e6,'min_inscribed_square_mm':1500,'min_wall_remainder_mm2':50000,'min_remainder_width_mm':10}
        zone=box(0,0,11250,16800);wall=box(11250,5000,16250,5300);merged=zone.union(wall)
        long_wall=box(20000,0,20300,16000);block=box(30000,0,31400,5000);column=box(40000,0,40900,700)
        ring=box(50000,0,60000,8000).difference(box(50500,500,59500,7500))
        walls,areas=split_monolith_area_fills([merged,long_wall,block,column,ring],1,rule)
        # The hatched zone of a technical space is an area fill; the wall attached to it stays monolith.
        self.assertEqual(len(areas),1);self.assertAlmostEqual(areas[0].area,zone.area,delta=1)
        self.assertEqual(len(walls),5);self.assertAlmostEqual(sum(q.area for q in walls),wall.area+long_wall.area+block.area+column.area+ring.area,delta=1)
        # A 1.4 m wide ramp block (7 m2), a long wall (4.8 m2) and a 500 mm ring of walls (8.5 m2) hold no 1.5 m square.
        self.assertTrue(all(q.intersection(zone).area<1 for q in walls))
        # A 1.5 m square fits, but the fill is small: a thick column, not an area.
        self.assertEqual(split_monolith_area_fills([box(0,0,1900,1900)],1,rule),([box(0,0,1900,1900)],[]))
        # Metric: the same zone drawn at 50 mm per point; no rule, no split.
        small=box(0,0,225,336);self.assertEqual(len(split_monolith_area_fills([small],50,rule)[1]),1)
        self.assertEqual(split_monolith_area_fills([merged],1,None),([merged],[]))

    def test_area_fill_remainder_has_no_zero_width_needle(self):
        from architecture_transfer import split_monolith_area_fills
        from shapely.geometry import Polygon
        rule={'min_area_mm2':4e6,'min_inscribed_square_mm':1500,'min_wall_remainder_mm2':50000,'min_remainder_width_mm':10}
        # A zone with a slanted left edge (4 mm over 16.8 m) and two 300 x 200 nubs at its left corners: the opening keeps
        # the slanted edge only approximately, the remainder was the two nubs joined by a needle of zero width.
        zone=Polygon([(29151.3,19000),(29451.3,19000),(29451.3,18800),(40401.3,18800),(40401.3,2400),(29451.3,2400),
                      (29451.3,2200),(29155.3,2200)])
        walls,areas=split_monolith_area_fills([zone],1,rule)
        self.assertEqual(len(walls),2)
        for wall in walls:
            x0,y0,x1,y1=wall.bounds;self.assertLess(y1-y0,300);self.assertLess(x1-x0,310)
        # Nothing is lost: the needle goes with the area fill.
        self.assertAlmostEqual(sum(q.area for q in walls)+sum(q.area for q in areas),zone.area,delta=1)

    def test_monolith_coloured_fill_without_concrete_hatch_is_for_review_only_on_a_sheet_that_hatches_concrete(self):
        from architecture_transfer import unhatched_monolith_rows
        from shapely.geometry import mapping
        rule={'min_area_mm2':50000,'max_density_ratio':.3,'max_share':.25,'min_reference_fills':5,'min_sheet_hatch_length_mm':20000}
        row=lambda geometry,density:{'geometry':mapping(geometry),**({}if density is None else{'concrete_hatch_density':density})}
        base=row(box(0,0,900,2226),0.0);scrap=row(box(3000,0,3020,40),0.0);unknown=row(box(4000,0,5000,1000),None)
        walls=[row(box(6000+i*500,0,6250+i*500,5000),.0108)for i in range(6)]
        rows=[base,*walls,scrap,unknown]
        # An equipment base without the hatch among hatched walls; tiny scraps and rows without a measurement are left alone.
        found,record=unhatched_monolith_rows(rows,1,250e3,rule)
        self.assertEqual(found,[base]);self.assertTrue(record['applied']);self.assertAlmostEqual(record['reference_density'],.0108)
        # A sheet that does not hatch its concrete at all (black underground plans): the rule is off. No rule, no change.
        self.assertEqual(unhatched_monolith_rows(rows,1,0,rule),([],None));self.assertEqual(unhatched_monolith_rows(rows,1,250e3,None),([],None))
        # The density is judged against the sheet: at 1:400 the same paper hatch is half as dense in building mm (0.0054),
        # the walls stay walls and the base is still found. An absolute threshold of 0.003 would take nothing for granted.
        sparse=[row(box(6000+i*500,0,6250+i*500,5000),.0054)for i in range(6)]
        self.assertEqual(unhatched_monolith_rows([base,*sparse],1,250e3,rule)[0],[base])
        self.assertEqual(unhatched_monolith_rows([row(box(6000+i*500,0,6250+i*500,5000),.0025)for i in range(6)],1,250e3,rule)[0],[])
        # Columns drawn without the hatch beside hatched walls: the drawing convention of the sheet, not an exception.
        columns=[row(box(i*1000,8000,i*1000+300,8300),0.0)for i in range(4)]
        found,record=unhatched_monolith_rows([*columns,*walls],1,250e3,rule)
        self.assertEqual(found,[]);self.assertFalse(record['applied']);self.assertEqual(record['fills'],4)
        # Too few large fills to know the hatch of the sheet.
        self.assertEqual(unhatched_monolith_rows([base,*walls[:3]],1,250e3,rule),([],None))
        # Monolith restored from the concrete hatch is not judged; metric: the same base at 50 mm per point.
        self.assertEqual(unhatched_monolith_rows([{**base,'restored_from_concrete_hatch':True},*walls],1,250e3,rule)[0],[])
        small=[row(box(120+i*10,0,125+i*10,100),.0108)for i in range(6)]
        self.assertEqual(len(unhatched_monolith_rows([row(box(0,0,18,44.5),0.0),*small],50,250e3,rule)[0]),1)

    def test_monolith_fills_for_review_go_to_their_own_qa_layer_as_contours_and_to_the_control_record(self):
        from shapely.geometry import mapping
        from scene_test_utils import scene_for
        # 10 mm per point: a hatched zone 12 x 16 m, a wall 250 mm x 6 m with the concrete hatch, an equipment base without it.
        zone=box(100,100,1300,1700);wall=box(1500,100,1525,700);base=box(1600,100,1690,322)
        others=[box(1750+i*40,100,1775+i*40,700)for i in range(4)]
        # Wall contours: around the zone (it is not a wall) and around the wall (they stay).
        contours=[{'points':list(zone.exterior.coords)},{'points':list(wall.exterior.coords)}]
        data={'summary':{'pdf_page':1,'mm_per_pdf_point':10,'crop_pdf_display_pt':[0,0,2000,2000],'source_sha256':'synthetic',
                         'dataset_id':'synthetic','concrete_hatch_length_mm':250e3},
              'monolith':[{'source_path':1,'geometry':mapping(zone),'concrete_hatch_density':.0108},
                          {'source_path':2,'geometry':mapping(wall),'concrete_hatch_density':.0108},
                          {'source_path':3,'geometry':mapping(base),'concrete_hatch_density':0.0},
                          *[{'source_path':4+i,'geometry':mapping(q),'concrete_hatch_density':.0108}for i,q in enumerate(others)]],
              'door_assemblies':[],'wall_contours':contours}
        scene=scene_for(data)
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=cad_export({**data,'summary':scene.data['summary']},scene,folder)
            doc=p.ezdxf.readfile(folder/result['file'])
            by_layer={}
            for entity in doc.modelspace():by_layer.setdefault(entity.dxf.layer,[]).append(entity.dxftype())
        self.assertEqual(by_layer['QA_МОНОЛИТ_НЕ_СТЕНА_ПРОВЕРИТЬ'],['LWPOLYLINE','LWPOLYLINE'])
        self.assertEqual(by_layer[fp.STYLES['monolith'][2]],['HATCH']*5)
        review=sorted(result['monolith_fills_for_review'],key=lambda q:q['area_m2'])
        self.assertEqual([q['reason']for q in review],['no_concrete_hatch','area_fill'])
        self.assertAlmostEqual(review[0]['area_m2'],.9*2.22,places=2);self.assertAlmostEqual(review[1]['area_m2'],192,places=1)
        # Millimetres of the view frame: origin at the lower left corner of the crop, y up.
        self.assertEqual(review[1]['bbox_mm'],[1000.0,3000.0,13000.0,19000.0])
        self.assertEqual(result['layers']['monolith'],5);self.assertEqual(result['layers']['qa_monolith_review'],2)
        # The source fills stay in the data: ownership checks of the pipeline still see all of them.
        self.assertEqual(len(scene.data['monolith']),7)
        # The contour of the zone is no longer a wall contour; the contour of the wall stays.
        from shapely.ops import unary_union
        kept=unary_union(scene.layers['walls']['lines'])
        self.assertAlmostEqual(kept.length,wall.length,delta=.1);self.assertEqual(kept.intersection(zone.boundary.buffer(.01)).length,0)
        # A sheet without such fills gets neither the layer nor the record.
        plain=scene_for({'summary':dict(data['summary']),'monolith':[data['monolith'][1],*data['monolith'][3:]],'door_assemblies':[]})
        self.assertNotIn('qa_monolith_review',plain.layers);self.assertNotIn('qa_monolith_review',fp.STYLES)

    def test_render_check_takes_only_monolith_printed_as_a_grey_fill(self):
        from shapely.geometry import mapping
        from source_render_validation import printed_monolith
        wall=box(0,0,100,10);arc=box(200,0,210,100);half=box(300,0,340,20);column=box(300,0,340,40)
        data={'monolith':[{'geometry':mapping(wall)},{'geometry':mapping(arc),'restored_from_concrete_hatch':True},
                          {'geometry':mapping(column),'source_fill_geometry':mapping(half),'column_outline_restored':True}]}
        self.assertAlmostEqual(printed_monolith(data).area,wall.area+half.area)

    def test_monolith_restored_from_concrete_hatch_is_recorded_in_the_control_record(self):
        from shapely.geometry import mapping
        from scene_test_utils import scene_for
        arc=box(100,100,130,400)
        data={'summary':{'pdf_page':1,'mm_per_pdf_point':10,'crop_pdf_display_pt':[0,0,2000,2000],'source_sha256':'synthetic','dataset_id':'synthetic',
                         'monolith_from_concrete_hatch':[{'source_hatch_paths':[7,8],'area_mm2':300*3000,'effective_width_mm':279.4,'density_ratio':1.04,
                                                          'bounds_pdf_display_pt':list(arc.bounds)}]},
              'monolith':[{'source_path':7,'geometry':mapping(arc),'restored_from_concrete_hatch':True}],'door_assemblies':[]}
        scene=scene_for(data)
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            result=cad_export({**data,'summary':scene.data['summary']},scene,Path(temporary))
        self.assertEqual(result['monolith_from_concrete_hatch'],[{'source_hatch_paths':[7,8],'area_m2':.9,'effective_width_mm':279.4,'density_ratio':1.04,
                                                                  'bbox_mm':[1000.0,16000.0,1300.0,19000.0]}])
        self.assertEqual(result['layers']['monolith'],1)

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
