"""Статистика оформления страницы (hatch_signatures) и классы подписей штриховки в подсказках (hatch_classes)."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import convert_hints as ch
import material_profiles as mp
from test_concrete_hatch_signature import BLACK,PURPLE,hatch_lines

K=100*25.4/72  # мм на пункт при 1:100
RECT_A=(40,40,100,80)     # фиолетовая штриховка, шаг 4,5 пт
RECT_B=(140,40,200,80)    # чёрная штриховка, шаг 1,6 пт
RECT_N=(300,40,306,46)    # шум: 36 пт2 = 0,045 м2 при 1:100


def purple_class(klass,**extra):
    return {'color':PURPLE,'pen_pt':.28,'angle_deg':135.0,'pitch_pt':4.5,'class':klass,**extra}


class HatchClassesTests(unittest.TestCase):
    def build_pdf(self,folder,rects=((RECT_A,PURPLE,4.5),(RECT_B,BLACK,1.6)),fills=((RECT_N,(.5,.5,.5)),((300,100,360,160),(.8,.8,.8)))):
        doc=fitz.open();page=doc.new_page(width=600,height=400)
        for rect,color,pitch in rects:
            page.draw_rect(fitz.Rect(*rect),color=(0,0,0),fill=(1,1,1),width=.5)
            for a,b in hatch_lines(rect,pitch):page.draw_line(a,b,color=tuple(color),width=.28)
        for rect,fill in fills:page.draw_rect(fitz.Rect(*rect),color=None,fill=fill)
        path=Path(folder)/'sheet.pdf';doc.save(path);doc.close();return path

    def analyze(self,path,classes=None,profile_signatures=(),hints_without_classes=False):
        import pipeline,plan_layers
        template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
        for profile in template['profiles']:profile['concrete_hatch_signatures']=list(profile_signatures)
        crop=[0,0,600,400]
        context={'pdf_page':1,'printed_sheet':'1','crop_pdf_display_pt':crop,'plan_title':'synthetic',
                 'calibration':{'mm_per_pdf_point':K,'status':'dimension_checks_passed'},'cladding_reference_color':[.9,.9,.9]}
        state=None
        if classes is not None or hints_without_classes:
            hints={'schema':ch.SCHEMA,'page':1,'hints':[{'id':'h1','type':'missing_wall','bbox_pt':[500,300,520,320],'comment':''}]}
            if classes is not None:hints['hatch_classes']=classes
            ch.validate(hints);state=ch.new_state(hints,crop)
            context.update(convert_hints=hints,convert_hints_state=state)
        with patch.object(pipeline,'source',lambda:path),patch.object(mp,'load_template',lambda path=mp.TEMPLATE,t=template:t):
            data=plan_layers.analyze(False,view_context=context,window_bays=[],persist=False)
        return data,context,state

    def test_statistics(self):
        with tempfile.TemporaryDirectory()as folder:
            data,context,_=self.analyze(self.build_pdf(folder))
            again=self.analyze(self.build_pdf(folder))[1]
        stats=context['hatch_signatures']
        self.assertEqual(stats['schema'],'quantor.cad_hatch_signatures.v1')
        hatches=[row for row in stats['signatures']if row['kind']=='hatch']
        fills=[row for row in stats['signatures']if row['kind']=='fill']
        self.assertEqual(sorted(row['pitch_pt']for row in hatches),[1.6,4.5])
        purple=next(row for row in hatches if row['pitch_pt']==4.5)
        self.assertEqual(purple['regions'],1);self.assertEqual(purple['angle_deg'],135.0)
        self.assertAlmostEqual(purple['area_mm2'],60*40*K*K,delta=60*40*K*K*.01)
        self.assertEqual(purple['examples_bbox_pt'],[list(map(float,RECT_A))])
        for color in(purple['color'],):self.assertAlmostEqual(color[0],.145,places=2)
        self.assertEqual([row['color']for row in fills if row['color']==[.8,.8,.8]],[[.8,.8,.8]])
        self.assertFalse([row for row in fills if row['color']==[.5,.5,.5]],'шум меньше 0,05 м2 отброшен')
        self.assertEqual([row['id']for row in stats['signatures']],[row['id']for row in again['hatch_signatures']['signatures']])
        self.assertEqual(len({row['id']for row in stats['signatures']}),len(stats['signatures']))
        self.assertNotIn('hatch_signatures',data['summary']);self.assertNotIn('hatch_signatures',data)
        # круговой прогон: записи статистики, поданные как классы, срабатывают
        classes=[{k:row[k]for k in('color','pen_pt','angle_deg','pitch_pt')}|{'class':'monolith','signature_id':row['id']}for row in hatches]
        with tempfile.TemporaryDirectory()as folder:
            data,_,state=self.analyze(self.build_pdf(folder),classes)
        self.assertEqual(len(data['monolith']),2)
        self.assertEqual([row['added']for row in state['classes']],[1,1])

    def test_monolith_class_without_profile(self):
        with tempfile.TemporaryDirectory()as folder:
            data,_,state=self.analyze(self.build_pdf(folder),[purple_class('monolith',signature_id='p1')])
        self.assertEqual(len(data['monolith']),1)
        self.assertEqual(data['monolith'][0]['geometry_source'],'source_white_fill_with_concrete_hatch_signature')
        row=state['classes'][0];self.assertEqual((row['class'],row['added']),('monolith',1))
        self.assertAlmostEqual(row['area_mm2'],60*40*K*K,delta=60*40*K*K*.01)
        report=ch.finalize(state,{'door_assemblies':[]},type('S',(),{'layers':{'masonry':{'polygons':[]}}})())
        self.assertEqual([r['status']for r in report if r['type']=='hatch_class'],['applied'])
        self.assertNotIn('concrete_hatch_signatures',data['summary'])

    def test_masonry_class(self):
        with tempfile.TemporaryDirectory()as folder:
            data,_,state=self.analyze(self.build_pdf(folder),[purple_class('masonry')])
        self.assertEqual(data['monolith'],[])
        mine=[row for row in data['masonry']if row.get('geometry_source')=='source_white_fill_with_hint_masonry_hatch_signature']
        self.assertEqual(len(mine),1)
        self.assertIn('hint_hatch_signature',mine[0]);self.assertIn('nominal_width_mm',mine[0])
        self.assertEqual(state['classes'][0]['added'],1)

    def test_masonry_class_marks_regions_taken_only_by_the_class(self):
        with tempfile.TemporaryDirectory()as folder:
            path=self.build_pdf(folder)
            plain,_,_=self.analyze(path)
            hinted,_,_=self.analyze(path,[purple_class('masonry')])
        by_source={row['source_path']:row for row in hinted['masonry']if'hint_hatch_signature'in row}
        self.assertEqual(len(by_source),1)
        row=next(iter(by_source.values()))
        self.assertIs(row['hint_class_only'],True,'ordinary thresholds refuse the sparse purple hatch')
        self.assertFalse([q for q in plain['masonry']if q['source_path']==row['source_path']])
        self.assertFalse([q for q in plain['masonry']if'hint_class_only'in q],'without a class nothing is marked')

    def test_insulation_class_goes_to_insulation_layer_not_masonry(self):
        with tempfile.TemporaryDirectory()as folder:
            data,_,state=self.analyze(self.build_pdf(folder),[purple_class('insulation')])
        self.assertEqual(data['monolith'],[])
        self.assertEqual(len(data['insulation']),1)
        row=data['insulation'][0]
        self.assertEqual(row['classification_evidence'],'operator_hint_hatch_signature')
        self.assertEqual(row['template_id'],'operator-hint-insulation-v1')  # the key of the separate DXF layer 05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ
        self.assertIsInstance(row['hatch_lines'],list);self.assertTrue(all('points'in line for line in row['hatch_lines']))
        self.assertIs(row['quantity_release_allowed'],False)
        self.assertFalse([q for q in data['masonry']if q['source_path']==row['source_path']])
        self.assertEqual(state['classes'][0]['added'],1)
        self.assertEqual(data['summary']['insulation_underlays'],1)

    def test_glazing_class_goes_to_glazing_list_not_masonry(self):
        with tempfile.TemporaryDirectory()as folder:
            data,_,state=self.analyze(self.build_pdf(folder),[purple_class('glazing')])
        self.assertEqual(data['monolith'],[]);self.assertEqual(data['insulation'],[])
        self.assertEqual(len(data['glazing_class']),1)
        row=data['glazing_class'][0]
        self.assertEqual(row['classification_evidence'],'operator_hint_hatch_signature')
        self.assertIs(row['quantity_release_allowed'],False)
        self.assertFalse([q for q in data['masonry']if q['source_path']==row['source_path']])
        self.assertEqual(state['classes'][0]['added'],1)
        self.assertEqual(data['summary']['class_glazing_regions'],1)

    def test_without_glazing_class_glazing_list_is_empty(self):
        with tempfile.TemporaryDirectory()as folder:
            data,_,_=self.analyze(self.build_pdf(folder),[purple_class('ignore')])
        self.assertEqual(data['glazing_class'],[]);self.assertEqual(data['summary']['class_glazing_regions'],0)

    def test_glazing_class_is_accepted_by_validation(self):
        hints={'schema':ch.SCHEMA,'page':1,'hints':[],'hatch_classes':[purple_class('glazing')]}
        self.assertEqual(ch.validate(hints),hints)
        with self.assertRaises(ValueError):ch.validate({**hints,'hatch_classes':[purple_class('window')]})

    def test_insulation_class_is_accepted_by_validation(self):
        hints={'schema':ch.SCHEMA,'page':1,'hints':[],'hatch_classes':[purple_class('insulation')]}
        self.assertEqual(ch.validate(hints),hints)

    def test_ignore_class_takes_region_nowhere(self):
        with tempfile.TemporaryDirectory()as folder:
            data,_,state=self.analyze(self.build_pdf(folder),[purple_class('ignore')])
        self.assertEqual(data['monolith'],[])
        self.assertFalse([row for row in data['masonry']if row['source_path']is not None and
                          row.get('geometry_source')=='source_white_fill_with_hint_masonry_hatch_signature'])
        self.assertEqual(state['classes'][0]['added'],1)

    def test_hint_has_priority_over_profile(self):
        profile=[{'color':PURPLE,'pen':.28,'angle_deg':135.0,'pitch_pt':4.5}]
        with tempfile.TemporaryDirectory()as folder:
            path=self.build_pdf(folder)
            only_profile,_,_=self.analyze(path,profile_signatures=profile)
            masonry,_,_=self.analyze(path,[purple_class('masonry')],profile_signatures=profile)
            ignore,_,_=self.analyze(path,[purple_class('ignore')],profile_signatures=profile)
        self.assertEqual(len(only_profile['monolith']),1)
        self.assertEqual(masonry['monolith'],[]);self.assertEqual(len(masonry['masonry']),1)
        self.assertEqual(ignore['monolith'],[])
        self.assertEqual(ignore['summary']['concrete_hatch_signatures']['monolith_regions'],0)

    def test_without_classes_result_is_unchanged(self):
        profile=[{'color':PURPLE,'pen':.28,'angle_deg':135.0,'pitch_pt':4.5}]
        with tempfile.TemporaryDirectory()as folder:
            path=self.build_pdf(folder)
            for signatures in((),profile):
                plain=self.analyze(path,profile_signatures=signatures)[0]
                hinted=self.analyze(path,hints_without_classes=True,profile_signatures=signatures)[0]
                for key in('monolith','masonry','insulation','masonry_underlays_requiring_review'):
                    self.assertEqual(json.dumps(plain[key],sort_keys=True),json.dumps(hinted[key],sort_keys=True))
                self.assertEqual(plain['summary'].get('concrete_hatch_signatures'),hinted['summary'].get('concrete_hatch_signatures'))


class ValidationTests(unittest.TestCase):
    def file(self,**changes):
        data={'schema':ch.SCHEMA,'page':1,'hints':[],'hatch_classes':[purple_class('monolith')]}
        data.update(changes);return data

    def test_classes_only_file_is_valid(self):
        data=self.file();self.assertIs(ch.validate(data),data)
        data=self.file();del data['hints'];ch.validate(data)
        ch.validate(self.file(hints=[{'id':'a','type':'missing_wall','bbox_pt':[0,0,1,1]}]))

    def test_empty_hints_without_classes_is_still_error(self):
        with self.assertRaises(ValueError):ch.validate({'schema':ch.SCHEMA,'page':1,'hints':[]})
        with self.assertRaises(ValueError):ch.validate({'schema':ch.SCHEMA,'page':1,'hints':[],'hatch_classes':[]})

    def test_bad_classes(self):
        good=self.file()
        def mutate(fn):
            data=copy.deepcopy(good);fn(data['hatch_classes'][0]);return data
        bad=[mutate(lambda c:c.update({'class':'wall'})),mutate(lambda c:c.update(color=[0,0])),mutate(lambda c:c.update(color=[0,0,2])),
             mutate(lambda c:c.update(pen_pt=0)),mutate(lambda c:c.update(angle_deg=180)),mutate(lambda c:c.update(pitch_pt=-1)),
             mutate(lambda c:c.update(extra=1)),mutate(lambda c:c.update(signature_id=5)),mutate(lambda c:c.pop('class')),
             self.file(hatch_classes=[purple_class('monolith')]*21),self.file(hatch_classes='нет')]
        for data in bad:
            with self.assertRaises(ValueError)as caught:ch.validate(data)
            self.assertTrue(str(caught.exception).startswith(ch.ERROR_PREFIX))


if __name__=='__main__':unittest.main()
