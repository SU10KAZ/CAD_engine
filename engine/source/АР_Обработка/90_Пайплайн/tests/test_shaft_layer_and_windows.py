import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pymupdf as fitz
import pipeline as p
import window_pilot as wp
import door_detector as dd
import architecture_transfer as at
import full_plan_pass as fp
import material_profiles as mp
from shapely.geometry import box,mapping
from test_material_profiles import rotated_page,fill,sheet_like_page_9

SCALE=35.0


def summary():
    return {'pdf_page':9,'mm_per_pdf_point':SCALE,'crop_pdf_display_pt':[0,0,100,100],'source_sha256':'synthetic','dataset_id':'synthetic'}


def empty_scene():
    return SimpleNamespace(layers={key:{'polygons':[],'lines':[]}for key in fp.STYLES})


class ShaftLayerTests(unittest.TestCase):
    def export(self,shafts,**extra):
        data={'summary':summary(),'door_assemblies':[],'shafts':shafts,**extra}
        scene=empty_scene();scene.layers['qa']['polygons']=[box(1,1,2,2)]
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=at.cad_export(data,scene,folder)
            return result,p.ezdxf.readfile(folder/result['file'])

    def test_shaft_goes_to_its_own_layer_as_closed_polyline_with_label_in_xdata(self):
        shafts=[{'geometry':mapping(box(10,10,20,20)),'labels':['ОВ','ВК']},{'geometry':mapping(box(30,10,40,20)),'labels':[]}]
        result,doc=self.export(shafts)
        self.assertEqual(at.SHAFT_LAYER,'09_ШАХТЫ')
        self.assertEqual(result['layers']['shafts'],2)
        self.assertEqual(result['audit_errors'],0)
        rows=[e for e in doc.modelspace()if e.dxf.layer==at.SHAFT_LAYER]
        self.assertEqual(len(rows),2)
        self.assertTrue(all(e.dxftype()=='LWPOLYLINE'and e.closed for e in rows))
        tags=sorted(tuple(v for c,v in e.get_xdata('AR_PLAN_PASS')if c==1000)for e in rows)
        self.assertEqual(tags,[('shafts',),('shafts','label=ОВ','label=ВК')])
        self.assertTrue(all(dict(e.get_xdata('AR_PLAN_PASS'))[1071]==9 for e in rows))
        # The only other entity is the QA marker: shafts are not a material layer (no hatches anywhere).
        self.assertEqual({e.dxftype()for e in doc.modelspace()if e.dxf.layer!=at.SHAFT_LAYER},{'LWPOLYLINE'})

    def test_shaft_hole_is_an_extra_ring_not_a_second_shaft(self):
        ring=box(10,10,30,30).difference(box(15,15,20,20))
        result,doc=self.export([{'geometry':mapping(ring),'labels':['ЭОМ']}])
        self.assertEqual(result['layers']['shafts'],1)
        roles=sorted(next(v for c,v in e.get_xdata('AR_PLAN_PASS')if c==1000)for e in doc.modelspace()if e.dxf.layer==at.SHAFT_LAYER)
        self.assertEqual(roles,['hole','shafts'])

    def test_no_shafts_no_layer(self):
        result,doc=self.export([])
        self.assertNotIn('shafts',result['layers'])
        self.assertNotIn(at.SHAFT_LAYER,[layer.dxf.name for layer in doc.layers])

    def test_cad_walls_style_layer_lists_do_not_pick_the_shaft_layer(self):
        import json
        params=json.loads((Path(__file__).resolve().parents[5]/'generators/cad_walls/params/v1.json').read_text(encoding='utf-8'))
        for key in('layers_masonry','layers_monolith','layers_doors'):
            self.assertNotIn(at.SHAFT_LAYER,params[key]['value'])


class WindowBayLayerTests(unittest.TestCase):
    """Glazing bays go to layer 04_ОКНА as closed rectangles (bay length x host wall thickness) with the bay id in XDATA."""
    def export(self,rows):
        data={'summary':summary(),'door_assemblies':[],'window_bays':rows}
        scene=empty_scene();scene.layers['qa']['polygons']=[box(1,1,2,2)]
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=at.cad_export(data,scene,folder)
            return result,p.ezdxf.readfile(folder/result['file'])

    @staticmethod
    def row(bay_id,side,plane,lo,hi,thickness):
        return {'id':bay_id,'side':side,'host_plane_pdf_pt':plane,'length_mm':(hi-lo)*SCALE,'host_thickness_mm':thickness,'interval_pdf_pt':[lo,hi]}

    def test_bay_is_closed_rectangle_with_xdata_in_wall_frame(self):
        # left facade at x=10, bay along y 50..80 (30 pt = 1050 mm), host wall 210 mm = 6 pt inward.
        result,doc=self.export([self.row('GLAZING_BAY_001','left',10,50,80,210)])
        self.assertEqual(at.WINDOW_LAYER,'04_ОКНА')
        self.assertEqual(result['layers']['window_bays'],1)
        self.assertEqual(result['audit_errors'],0)
        (entity,)=[e for e in doc.modelspace()if e.dxf.layer==at.WINDOW_LAYER]
        self.assertTrue(entity.dxftype()=='LWPOLYLINE'and entity.closed)
        points=[(round(x,3),round(y,3))for x,y,*_ in entity.get_points()]
        xs=[x for x,_ in points];ys=[y for _,y in points]
        # model frame: x=(x-origin_x)*scale, y=(origin_y-y)*scale with origin (0,100)
        self.assertEqual((min(xs),max(xs)),(10*SCALE,16*SCALE))
        self.assertEqual((min(ys),max(ys)),((100-80)*SCALE,(100-50)*SCALE))
        self.assertEqual(round(max(ys)-min(ys)),1050)
        self.assertEqual(round(max(xs)-min(xs)),210)
        self.assertEqual(list(entity.get_xdata('AR_PLAN_PASS')),
                         [(1000,'window_bay'),(1071,9),(1000,'bay_id=GLAZING_BAY_001'),(1000,'length_mm=1050')])

    def test_every_side_goes_inward_from_the_facade_plane(self):
        scale=SCALE;depth=6
        cases={'left':(10,10+depth,50,80),'right':(10-depth,10,50,80)}
        for side,(x0,x1,y0,y1) in cases.items():
            self.assertEqual(at.window_rect_pdf_pt(self.row('B',side,10,50,80,depth*scale),scale),[x0,y0,x1,y1])
        self.assertEqual(at.window_rect_pdf_pt(self.row('B','top',10,50,80,depth*scale),scale),[50,10,80,10+depth])
        self.assertEqual(at.window_rect_pdf_pt(self.row('B','bottom',10,50,80,depth*scale),scale),[50,10-depth,80,10])

    def test_no_bays_no_layer(self):
        result,doc=self.export([])
        self.assertNotIn('window_bays',result['layers'])
        self.assertNotIn(at.WINDOW_LAYER,[layer.dxf.name for layer in doc.layers])

    def test_bay_without_host_thickness_is_skipped_with_warning(self):
        bays=[{'id':'GLAZING_BAY_001','side':'left','host_plane_pdf_pt':10,'length_mm':1050,'host_thickness_mm':210,
               'support_before_pdf_pt':[0,50],'support_after_pdf_pt':[80,100]},
              {'id':'GLAZING_BAY_002','side':'left','host_plane_pdf_pt':10,'length_mm':1050,'host_thickness_mm':None,
               'support_before_pdf_pt':[0,50],'support_after_pdf_pt':[80,100]}]
        rows,warnings=at.window_bay_rows(bays)
        self.assertEqual([row['id']for row in rows],['GLAZING_BAY_001'])
        self.assertEqual(rows[0]['interval_pdf_pt'],[50,80])
        self.assertEqual(len(warnings),1)
        self.assertIn('GLAZING_BAY_002',warnings[0])

    def test_find_bays_reports_host_thickness_from_the_supports_at_the_bay_edges(self):
        def pier(x0,y0,x1,y1):return {'type':'f','fill':(.753,.753,.753),'rect':fitz.Rect(x0,y0,x1,y1)}
        core=fitz.Rect(0,0,200,200)
        # left facade x=10: supports 6 pt deep (210 mm) on both sides of the bay y 50..80
        equal=[pier(10,10,16,50),pier(10,80,16,120),pier(10,10,190,12),pier(10,118,190,120),pier(188,10,190,120)]
        bays=wp.find_bays(equal,core,SCALE)
        left=[b for b in bays if b['side']=='left']
        self.assertEqual(len(left),1)
        self.assertAlmostEqual(left[0]['host_thickness_mm'],210.0)
        # different depth on the two sides of the bay: the host is not guessed
        unequal=[pier(10,10,16,50),pier(10,80,20,120),pier(10,10,190,12),pier(10,118,190,120),pier(188,10,190,120)]
        left=[b for b in wp.find_bays(unequal,core,SCALE)if b['side']=='left']
        self.assertEqual(len(left),1)
        self.assertIsNone(left[0]['host_thickness_mm'])

    def test_gap_between_supports_deeper_than_a_wall_is_not_given_a_window_host(self):
        def pier(x0,y0,x1,y1):return {'type':'f','fill':(.753,.753,.753),'rect':fitz.Rect(x0,y0,x1,y1)}
        core=fitz.Rect(0,0,400,400)
        self.assertEqual(wp.T['host_thickness_max_mm'],2000)
        # left facade x=10: a passage between two building blocks, supports 150 pt deep (5250 mm) on both sides of the gap.
        blocks=[pier(10,10,160,50),pier(10,80,160,120),pier(300,10,302,120)]
        left=[b for b in wp.find_bays(blocks,core,SCALE)if b['side']=='left']
        self.assertEqual(len(left),1);self.assertIsNone(left[0]['host_thickness_mm'])
        rows,warnings=at.window_bay_rows(left);self.assertEqual(rows,[]);self.assertEqual(len(warnings),1)
        # Piers 600 mm deep and the 1178 mm side walls of a deep loggia are still window hosts.
        for depth_pt,expected in((600/SCALE,600.0),(1178/SCALE,1178.0)):
            piers=[pier(10,10,10+depth_pt,50),pier(10,80,10+depth_pt,120),pier(300,10,302,120)]
            left=[b for b in wp.find_bays(piers,core,SCALE)if b['side']=='left']
            self.assertAlmostEqual(left[0]['host_thickness_mm'],expected,delta=.01)

    def test_cad_consumers_do_not_pick_the_window_layer_as_walls(self):
        import json
        params=json.loads((Path(__file__).resolve().parents[5]/'generators/cad_walls/params/v1.json').read_text(encoding='utf-8'))
        for key in('layers_masonry','layers_monolith','layers_doors'):
            self.assertNotIn(at.WINDOW_LAYER,params[key]['value'])
        mep=json.loads((Path(__file__).resolve().parents[5]/'generators/cad_mep/params/v1.json').read_text(encoding='utf-8'))
        self.assertIn(at.WINDOW_LAYER,mep['dxf_tie_exclude_layers']['value'])
        self.assertNotIn(at.WINDOW_LAYER,mep['dxf_wall_layers']['value'])


class DarkProfileWindowsTests(unittest.TestCase):
    """Facade supports (window bays) are the monolith fills of the sheet's profile, not a fixed gray."""
    def setUp(self):
        self.doc,self.page=rotated_page()

    def tearDown(self):
        self.doc.close()

    def sheet(self,monolith_gray,shafts):
        drawings,words=sheet_like_page_9(shafts=shafts,walls=0)
        piers=[fill(20+i*40,300,3,40,monolith_gray)for i in range(15)]
        displayed=[p.displayed_rect(self.page,d['rect'])for d in piers]
        core=fitz.Rect(min(r.x0 for r in displayed),min(r.y0 for r in displayed),max(r.x1 for r in displayed),max(r.y1 for r in displayed))
        return piers+drawings,words,core

    def run_fresh_bays(self,drawings,words,core):
        seen={}
        def extract(page,rows,crop,scale,profile=None):
            seen['profile']=profile;return []
        with patch.object(self.page,'get_text',lambda kind:words),patch.object(dd,'extract_elements',extract),\
             patch.object(wp,'detect',lambda bays,elements,scale:[{**bay,'status':'no_profile_evidence'}for bay in bays]),patch.object(wp,'normalize_physical_parts',lambda bays:bays):
            bays,warnings=at.fresh_bays(self.page,drawings,core,fitz.Rect(self.page.rect),SCALE)
        return bays,warnings,seen['profile']if 'profile' in seen else None

    def test_dark_profile_sheet_finds_bays_between_monolith_0_5_piers(self):
        drawings,words,core=self.sheet(.5,shafts=30)
        self.assertEqual(mp.select_profile(drawings,words,self.page,fitz.Rect(self.page.rect),SCALE)[0]['id'],'dark-monolith-shaft754-v1')
        bays,warnings,profile=self.run_fresh_bays(drawings,words,core)
        self.assertEqual(warnings,[])
        self.assertEqual(len(bays),28)
        self.assertEqual({bay['side']for bay in bays},{'left','right'})
        self.assertEqual(profile['id'],'dark-monolith-shaft754-v1')

    def test_default_profile_sheet_keeps_gray_0_753_supports(self):
        drawings,words,core=self.sheet(.753,shafts=0)
        bays,warnings,profile=self.run_fresh_bays(drawings,words,core)
        self.assertEqual((warnings,len(bays)),([],28))
        self.assertEqual(profile['id'],'gray753-monolith-v1')

    def test_default_profile_sheet_ignores_0_5_fills(self):
        drawings,words,core=self.sheet(.5,shafts=0)
        bays,warnings,profile=self.run_fresh_bays(drawings,words,core)
        self.assertEqual(bays,[])
        self.assertEqual(len(warnings),1)

    def test_find_bays_default_gray_is_unchanged_and_overridable(self):
        solids=[{'type':'f','fill':(g,g,g),'rect':fitz.Rect(10+i*40,10,13+i*40,50)}for i in range(4)for g in(.5,)]
        core=fitz.Rect(0,0,200,60)
        with self.assertRaises(ValueError):wp.find_bays(solids,core,SCALE)  # min() of an empty list: no .753 solids
        self.assertEqual(len(wp.find_bays(solids,core,SCALE,(.5,))),6)


if __name__=='__main__':unittest.main()
