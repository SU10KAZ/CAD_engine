"""Оформление АР: газобетон чёрной штриховкой, перегородки с крапом и тонким контуром, легенда без заголовка (поля профиля)."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pymupdf as fitz
import material_profiles as mp
import view_regions
from test_concrete_hatch_signature import RECT,hatch_lines
from test_operator_style_profile import style

BLACK_HATCH={'color':[0,0,0],'pen':.24,'angle_deg':135.0,'pitch_pt':1.13}
STIPPLE={'min_face_width_pt':.23,'min_strokes':2,'min_effective_width_mm':5,'max_effective_width_mm':20,'min_boundary_fraction':.3}
PARTITION=(150,40,158,140)  # 8 x 100: перегородка


class ArConventionTests(unittest.TestCase):
    def analyze(self,draw,**fields):
        import pipeline,plan_layers
        template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
        for profile in template['profiles']:profile.update(masonry_hatch_gray=[.471],**fields)
        context={'pdf_page':1,'printed_sheet':'1','crop_pdf_display_pt':[0,0,600,400],'plan_title':'synthetic',
                 'calibration':{'mm_per_pdf_point':1.0,'status':'dimension_checks_passed'},'cladding_reference_color':[.9,.9,.9]}
        with tempfile.TemporaryDirectory()as folder:
            doc=fitz.open();page=doc.new_page(width=600,height=400);draw(page);path=Path(folder)/'sheet.pdf';doc.save(path);doc.close()
            with patch.object(pipeline,'source',lambda:path),patch.object(mp,'load_template',lambda path=mp.TEMPLATE,t=template:t):
                return plan_layers.analyze(False,view_context=context,window_bays=[],persist=False)

    @staticmethod
    def hatched(cross=False,pitch=1.13):
        def draw(page):
            page.draw_rect(fitz.Rect(*RECT),color=(0,0,0),fill=(1,1,1),width=.5)
            for a,b in hatch_lines(RECT,pitch):
                page.draw_line(a,b,color=(0,0,0),width=.24)
                if cross:page.draw_line((a[0],120-a[1]),(b[0],120-b[1]),color=(0,0,0),width=.24)
        return draw

    @staticmethod
    def stippled(page,pen=.24,strokes=20):
        page.draw_rect(fitz.Rect(*PARTITION),color=(0,0,0),fill=(1,1,1),width=pen)
        for n in range(strokes):
            x,y=151+n%5,44+n*4.5;page.draw_line((x,y),(x+1.5,y+(n%3-1)),color=(.471,)*3,width=.24)

    def test_black_hatch_of_the_profile_is_masonry(self):
        data=self.analyze(self.hatched(),masonry_hatch_signatures=[BLACK_HATCH])
        rows=[r for r in data['masonry']if r['geometry_source']=='source_white_fill_with_profile_masonry_hatch_signature']
        self.assertEqual(len(rows),1);self.assertNotIn('hint_class_only',rows[0])

    def test_cross_hatch_and_other_pitch_are_not_masonry(self):
        for draw in(self.hatched(cross=True),self.hatched(pitch=2)):
            data=self.analyze(draw,masonry_hatch_signatures=[BLACK_HATCH])
            self.assertFalse([r for r in data['masonry']if r['geometry_source']=='source_white_fill_with_profile_masonry_hatch_signature'])

    def test_stipple_partition_needs_the_rule_and_an_outline(self):
        acceptance=dict(mp.default_profile()['masonry_acceptance'],min_area_mm2=300,min_effective_width_mm=5)
        source='source_white_fill_with_stipple_and_thin_pen_boundary'
        found=lambda data:[r for r in data['masonry']if r['geometry_source']==source]
        self.assertEqual(len(found(self.analyze(self.stippled,stipple_partitions=STIPPLE,masonry_acceptance=acceptance))),1)
        self.assertFalse(found(self.analyze(self.stippled,masonry_acceptance=acceptance)))
        self.assertFalse(found(self.analyze(lambda p:self.stippled(p,pen=.1),stipple_partitions=STIPPLE,masonry_acceptance=acceptance)))
        self.assertFalse(found(self.analyze(lambda p:self.stippled(p,strokes=1),stipple_partitions=STIPPLE,masonry_acceptance=acceptance)))

    def test_bad_optional_fields_are_rejected(self):
        good=style();good['profile'].update(masonry_hatch_signatures=[BLACK_HATCH],stipple_partitions=STIPPLE,isolated_fill_gap_pt=250)
        self.assertEqual(mp.validate_operator_profile(good)['isolated_fill_gap_pt'],250)
        for change in({'masonry_hatch_signatures':[{'pen':1}]},{'stipple_partitions':{}},{'stipple_partitions':{**STIPPLE,'min_strokes':0}},
                      {'stipple_partitions':{**STIPPLE,'max_effective_width_mm':5}},{'isolated_fill_gap_pt':0},{'isolated_fill_gap_pt':True}):
            bad=copy.deepcopy(good);bad['profile'].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):mp.validate_operator_profile(bad)


class AnnotationFillTests(unittest.TestCase):
    PLAN=[fitz.Rect(100+n*40,100,120+n*40,110)for n in range(10)]

    def test_legend_sample_and_key_plan_are_not_the_plan(self):
        sample,key=fitz.Rect(100,300,140,306),fitz.Rect(900,600,908,608)
        spans=[{'text':'- Стены из монолитного железобетона','bbox':[150,299,300,307]}]
        self.assertEqual(view_regions.annotation_fills([*self.PLAN,sample,key],spans,250),{10,11})

    def test_second_building_and_near_column_stay(self):
        second=[r+(700,0,700,0)for r in self.PLAN];column=fitz.Rect(300,200,310,210)
        self.assertEqual(view_regions.annotation_fills([*self.PLAN,*second,column],[],250),set())


if __name__=='__main__':unittest.main()
