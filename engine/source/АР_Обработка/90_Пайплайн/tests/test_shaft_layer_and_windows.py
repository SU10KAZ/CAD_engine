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
