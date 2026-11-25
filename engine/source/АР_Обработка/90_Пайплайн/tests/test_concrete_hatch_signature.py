"""Монолит по подписи штриховки: белая заливка + штриховка цвета/пера/угла/шага из профиля (plan_layers.analyze)."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import material_profiles as mp
from shapely.geometry import LineString,box

PURPLE=[.145,0,.29];BLACK=[0,0,0]
PURPLE_4_5={'color':PURPLE,'pen':.28,'angle_deg':135.0,'pitch_pt':4.5}
BLACK_1_6={'color':BLACK,'pen':.28,'angle_deg':135.0,'pitch_pt':1.6}
RECT=(40,40,100,80)  # 60x40 pt: диагональные штрихи не длиннее 60 pt


def hatch_lines(rect,pitch,angle_down=135):
    """Отрезки штриховки под 135° (направление (1,-1), y вниз) с перпендикулярным шагом pitch, обрезанные по rect."""
    x0,y0,x1,y1=rect;box_=box(x0,y0,x1,y1);step=pitch*math.sqrt(2);result=[]
    c=x0+y0
    while c<x1+y1:
        cut=LineString([(x0-100,c-x0+100),(x1+100,c-x1-100)]).intersection(box_)
        if cut.geom_type=='LineString'and cut.length>1e-6:result.append(list(cut.coords))
        c+=step
    return result


class ConcreteHatchSignatureTests(unittest.TestCase):
    def build_pdf(self,folder,color,pitch,pen=.28,extra=None,rotation=0):
        doc=fitz.open();page=doc.new_page(width=600,height=400)
        page.draw_rect(fitz.Rect(*RECT),color=(0,0,0),fill=(1,1,1),width=.5)
        for a,b in hatch_lines(RECT,pitch):page.draw_line(a,b,color=tuple(color),width=pen)
        for a,b in extra or[]:page.draw_line(a,b,color=(0,0,0),width=.5)
        if rotation:page.set_rotation(rotation)
        path=Path(folder)/'sheet.pdf';doc.save(path);doc.close();return path

    def run_analyze(self,path,signatures,crop=(0,0,600,400)):
        import pipeline,plan_layers
        template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
        for profile in template['profiles']:profile['concrete_hatch_signatures']=signatures
        context={'pdf_page':1,'printed_sheet':'1','crop_pdf_display_pt':list(crop),'plan_title':'synthetic',
                 'calibration':{'mm_per_pdf_point':1.0,'status':'dimension_checks_passed'},'cladding_reference_color':[.9,.9,.9]}
        with patch.object(pipeline,'source',lambda:path),patch.object(mp,'load_template',lambda path=mp.TEMPLATE,t=template:t):
            return plan_layers.analyze(False,view_context=context,window_bays=[],persist=False)

    def assert_monolith(self,data,count=1):
        self.assertEqual(len(data['monolith']),count)
        self.assertEqual(data['summary']['monolith_source_fills'],count)
        self.assertEqual(data['summary']['concrete_hatch_signatures']['monolith_regions'],count)
        for row in data['monolith']:
            self.assertEqual(row['geometry_source'],'source_white_fill_with_concrete_hatch_signature')
        self.assertEqual(data['masonry'],[],'регион бетона не должен попадать в кладку')

    def test_signature_makes_white_fill_monolith(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,PURPLE,4.5),[PURPLE_4_5])
        self.assert_monolith(data)
        evidence=data['monolith'][0]['concrete_hatch_signature']
        self.assertEqual(evidence['signature_index'],0)
        self.assertAlmostEqual(evidence['median_pitch_pt'],4.5,delta=.05)
        self.assertGreaterEqual(evidence['signature_share'],.5)

    def test_without_signatures_nothing_changes(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,PURPLE,4.5),[])
        self.assertEqual(data['monolith'],[])
        self.assertNotIn('concrete_hatch_signatures',data['summary'])

    def test_other_pitch_is_not_monolith(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,PURPLE,1.6),[PURPLE_4_5])
        self.assertEqual(data['monolith'],[])
        self.assertEqual(data['summary']['concrete_hatch_signatures']['monolith_regions'],0)

    def test_other_pen_or_color_is_not_monolith(self):
        with tempfile.TemporaryDirectory()as folder:
            self.assertEqual(self.run_analyze(self.build_pdf(folder,PURPLE,4.5,pen=.5),[PURPLE_4_5])['monolith'],[])
            self.assertEqual(self.run_analyze(self.build_pdf(folder,[.5,.5,.5],4.5),[PURPLE_4_5])['monolith'],[])

    def test_black_signature_with_fine_pitch(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,BLACK,1.6),[PURPLE_4_5,BLACK_1_6])
        self.assert_monolith(data)
        self.assertEqual(data['monolith'][0]['concrete_hatch_signature']['signature_index'],1)

    def test_mixed_region_below_share_is_not_monolith(self):
        extra=[((RECT[0]+1,RECT[1]+1+i*1.1),(RECT[2]-1,RECT[1]+1+i*1.1))for i in range(30)]  # горизонтальные штрихи другого рода
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,PURPLE,4.5,extra=extra),[PURPLE_4_5])
        self.assertEqual(data['monolith'],[])

    def test_rotated_page_uses_unrotated_angle(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,PURPLE,4.5,rotation=90),[PURPLE_4_5],crop=(0,0,400,600))
        self.assert_monolith(data)


if __name__=='__main__':unittest.main()
