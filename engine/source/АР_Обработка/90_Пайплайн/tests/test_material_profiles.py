import sys
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import material_profiles as mp

SCALE=35.0
ROTATED_SIZE=(600,400)


def rotated_page():
    doc=fitz.open();page=doc.new_page(width=ROTATED_SIZE[0],height=ROTATED_SIZE[1]);page.set_rotation(90)
    return doc,page


def fill(x,y,w,h,gray):
    return {'type':'f','fill':(gray,gray,gray),'rect':fitz.Rect(x,y,x+w,y+h),'items':[]}


def stroke(x,y,w,h,gray):
    return {'type':'s','color':(gray,gray,gray),'rect':fitz.Rect(x,y,x+w,y+h),'items':[]}


def word(x,y,text):
    return (x,y,x+8,y+5,text,0,0,0)


def sheet_like_page_9(shafts=30,walls=15,labels=True,shaft_size=7.0):
    """Dark monolith fills, small labelled .754 shafts (raw page space, page rotated 90 degrees)."""
    drawings=[fill(20+i*12,300,3,40,.5)for i in range(walls)]
    words=[];names=['ОВ','ВК','ВВ','ЭОМ','КДУ','ДУ','ПД','К2','гвс/хвс','ОВ']
    for i in range(shafts):
        x,y=20+i*15,100
        drawings.append(fill(x,y,shaft_size,shaft_size,.754))
        if labels:words.append(word(x+1,y+1,names[i%len(names)]))
    return drawings,words


class MaterialProfilesTests(unittest.TestCase):
    def setUp(self):
        self.doc,self.page=rotated_page()
        self.crop=fitz.Rect(self.page.rect)

    def tearDown(self):
        self.doc.close()

    def test_template_loads_and_default_keeps_legacy_constants(self):
        template=mp.load_template()
        self.assertEqual(template['default_profile'],'gray753-monolith-v1')
        legacy=mp.profile_by_id('gray753-monolith-v1',template)
        self.assertEqual(legacy['monolith_fill_gray'],[.753])
        self.assertEqual(legacy['masonry_hatch_gray'],[.408])
        self.assertEqual(legacy['concrete_hatch_gray'],[.306])
        self.assertEqual(legacy['alternate_boundary_gray'],[.668])
        self.assertEqual(legacy['shaft_fill_gray'],[])
        self.assertEqual(legacy['masonry_acceptance'],{'min_area_mm2':3000,'min_effective_width_mm':35,'min_hatch_lines':2,
                                                      'min_hatch_density':.002,'min_boundary_fraction':.45,'max_effective_width_mm':None})
        dark=mp.profile_by_id('dark-monolith-shaft754-v1',template)
        self.assertEqual(dark['monolith_fill_gray'],[.5])
        self.assertEqual(dark['shaft_fill_gray'],[.753])
        self.assertTrue(mp.is_gray_in((.5,.5,.5),dark['masonry_hatch_gray']))
        self.assertTrue(mp.is_gray_in((.492,.492,.492),[.5]),'0.492 and 0.5 hatches are one gray within the tolerance')
        self.assertIn('ОВ',dark['shaft_labels'])
        # Sparse dotted block hatching (density 0.001-0.0018 on sheet 9) passes; wide rooms with a few strokes do not.
        self.assertEqual((dark['masonry_acceptance']['min_hatch_density'],dark['masonry_acceptance']['max_effective_width_mm']),(.0009,300))

    def test_acceptance_extras_belong_to_the_built_in_default_profile_only(self):
        template=mp.load_template()
        extras=mp.acceptance_extras(mp.default_profile(template),template)
        self.assertEqual(extras['thin_faces']['min_face_width_pt'],.23)
        self.assertEqual((extras['thin_faces']['min_density_ratio'],extras['thin_faces']['min_effective_width_mm'],
                          extras['thin_faces']['max_effective_width_mm'],extras['thin_faces']['max_minor_direction_share']),(.66,60,300,.2))
        self.assertEqual((extras['thin_faces']['max_halftone_boundary_fraction'],extras['thin_faces']['min_diagonal_fraction']),(.2,.4))
        self.assertEqual((extras['sparse_hatch']['min_area_mm2'],extras['sparse_hatch']['max_density_ratio']),(50000,.57))
        self.assertEqual(extras['hatch_density_reference']['min_underlays'],20)
        self.assertEqual((extras['massive_monolith']['min_area_mm2'],extras['massive_monolith']['min_inscribed_square_mm']),(4000000,1500))
        self.assertEqual((extras['monolith_without_hatch']['min_area_mm2'],extras['monolith_without_hatch']['max_density_ratio'],
                          extras['monolith_without_hatch']['max_share']),(50000,.3,.25))
        self.assertEqual((extras['split_columns']['max_side_mm'],extras['split_columns']['min_masonry_share_of_rest'],extras['split_columns']['min_outline_support']),(900,.95,.9))
        # Another convention and an operator profile keep exactly their masonry_acceptance block.
        self.assertEqual(mp.acceptance_extras(mp.profile_by_id('dark-monolith-shaft754-v1',template),template),{})
        self.assertEqual(mp.acceptance_extras({'id':'operator:x@v1'},template),{})
        # The strict field set of masonry_acceptance (operator profiles) is unchanged.
        self.assertEqual(set(mp.default_profile(template)['masonry_acceptance']),set(mp.ACCEPTANCE_FIELDS))

    def test_template_rejects_unknown_profile_or_incomplete_rule_in_acceptance_extras(self):
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'t.json'
            template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
            for mutate in(lambda t:t['acceptance_extras'].update(missing={}),
                          lambda t:t['acceptance_extras']['gray753-monolith-v1']['sparse_hatch'].pop('min_area_mm2'),
                          lambda t:t['acceptance_extras']['gray753-monolith-v1']['thin_faces'].update(min_density_ratio='0.66'),
                          lambda t:t['acceptance_extras']['gray753-monolith-v1']['hatch_density_reference'].pop('min_underlays')):
                broken=json.loads(json.dumps(template));mutate(broken)
                path.write_text(json.dumps(broken),encoding='utf-8')
                with self.assertRaises(ValueError):mp.load_template(path)
            trimmed=json.loads(json.dumps(template));trimmed.pop('acceptance_extras')
            path.write_text(json.dumps(trimmed),encoding='utf-8')
            self.assertEqual(mp.acceptance_extras(mp.default_profile(mp.load_template(path)),mp.load_template(path)),{})

    def test_template_rejects_missing_default_and_bad_fields(self):
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'t.json'
            template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
            for mutate in(lambda t:t.update(default_profile='missing'),lambda t:t['profiles'][0].pop('monolith_fill_gray'),
                          lambda t:t['profiles'][0]['masonry_acceptance'].pop('min_area_mm2')):
                broken=json.loads(json.dumps(template));mutate(broken)
                path.write_text(json.dumps(broken),encoding='utf-8')
                with self.assertRaises(ValueError):mp.load_template(path)

    def test_sheet_like_page_9_selects_dark_profile(self):
        drawings,words=sheet_like_page_9()
        profile,evidence=mp.select_profile(drawings,words,self.page,self.crop,SCALE)
        self.assertEqual(profile['id'],'dark-monolith-shaft754-v1')
        counts=evidence['candidates']['dark-monolith-shaft754-v1']
        self.assertEqual((counts['shaft_fills'],counts['shaft_labeled_fills'],counts['monolith_fills']),(30,30,15))
        self.assertTrue(counts['size_checked'])

    def test_scale_unknown_skips_only_the_size_rule(self):
        drawings,words=sheet_like_page_9(shaft_size=60)
        self.assertEqual(mp.select_profile(drawings,words,self.page,self.crop,SCALE)[0]['id'],'gray753-monolith-v1')
        profile,evidence=mp.select_profile(drawings,words,self.page,self.crop,None)
        self.assertEqual(profile['id'],'dark-monolith-shaft754-v1')
        self.assertFalse(evidence['candidates'][profile['id']]['size_checked'])

    def test_gray753_walls_with_408_hatch_and_no_labels_select_default(self):
        drawings=[fill(20+i*40,100,30,6,.753)for i in range(20)]
        drawings+=[stroke(20+i*5,200,3,3,.408)for i in range(40)]
        profile,evidence=mp.select_profile(drawings,[],self.page,self.crop,SCALE)
        self.assertEqual(profile['id'],'gray753-monolith-v1')
        self.assertTrue(evidence['default'])
        failed=evidence['candidates']['dark-monolith-shaft754-v1']['failed_rules']
        self.assertIn('forbidden_masonry_hatch_gray',failed)
        self.assertIn('min_monolith_fills',failed)

    def test_each_rule_blocks_the_dark_profile_alone(self):
        drawings,words=sheet_like_page_9()
        cases={'shaft_label_fraction':sheet_like_page_9(labels=False),
               'min_monolith_fills':(drawings[-30:],words),
               'forbidden_masonry_hatch_gray':(drawings+[stroke(30,30,5,5,.408)],words),
               'shaft_small_fraction':(drawings+[fill(20+i*12,200,60,60,.754)for i in range(40)],words)}
        for rule,(case_drawings,case_words)in cases.items():
            with self.subTest(rule=rule):
                profile,evidence=mp.select_profile(case_drawings,case_words,self.page,self.crop,SCALE)
                self.assertEqual(profile['id'],'gray753-monolith-v1')
                self.assertIn(rule,evidence['candidates']['dark-monolith-shaft754-v1']['failed_rules'])

    def test_crop_is_in_displayed_space_and_labels_follow_the_rotation(self):
        drawings,words=sheet_like_page_9()
        # Page rotated by 90: the raw point (x,y) is displayed at (H-y,x). A crop in displayed space that holds the
        # shafts (raw y=100 -> displayed x=300) must not be applied to raw coordinates.
        shafts_crop=fitz.Rect(290,0,320,600)
        _,evidence=mp.select_profile(drawings,words,self.page,shafts_crop,SCALE)
        counts=evidence['candidates']['dark-monolith-shaft754-v1']
        self.assertEqual((counts['shaft_fills'],counts['shaft_labeled_fills'],counts['monolith_fills']),(30,30,0))
        far_crop=fitz.Rect(0,0,100,100)
        _,evidence=mp.select_profile(drawings,words,self.page,far_crop,SCALE)
        self.assertEqual(evidence['candidates']['dark-monolith-shaft754-v1']['shaft_fills'],0)

    def test_shaft_labels_are_the_service_marks_touching_the_fill(self):
        profile=mp.profile_by_id('dark-monolith-shaft754-v1')
        words=[word(101,101,'ВК'),word(101,101,'гвс/хвс'),word(101,101,'кор'),word(300,300,'ОВ')]
        displayed=fitz.Rect(100,100,107,107)*self.page.rotation_matrix
        self.assertEqual(mp.shaft_labels(tuple(displayed),words,self.page,profile),['ВК','гвс/хвс'])
        self.assertEqual(mp.shaft_labels(tuple(displayed),words,self.page,mp.default_profile()),[])

    def test_profile_recorded_in_data_summary_is_read_back(self):
        self.assertEqual(mp.profile_for_data({'summary':{}})['id'],'gray753-monolith-v1')
        data={'summary':{'material_profile':{'id':'dark-monolith-shaft754-v1','evidence':{}}}}
        self.assertEqual(mp.profile_for_data(data)['id'],'dark-monolith-shaft754-v1')


class AnalyzeShaftTests(unittest.TestCase):
    """plan_layers.analyze on a small synthetic rotated sheet: shafts are not monolith and not facade candidates."""
    def build_pdf(self,folder,monolith_gray,shaft_gray):
        doc=fitz.open();page=doc.new_page(width=600,height=400);page.set_rotation(90)
        for i in range(12):
            page.draw_rect(fitz.Rect(40+i*20,100,43+i*20,140),color=None,fill=(monolith_gray,)*3)
        for i in range(10):
            rect=fitz.Rect(40+i*25,200,47+i*25,207)
            page.draw_rect(rect,color=None,fill=(shaft_gray,)*3);page.insert_text((rect.x0+.5,rect.y0+5),'OV',fontsize=4)
        for i in range(6):page.draw_line((40,300+i*10),(300,300+i*10),color=(0,0,0),width=.5)
        path=Path(folder)/'sheet.pdf';doc.save(path);doc.close();return path

    def run_analyze(self,path,labels):
        import pipeline,plan_layers
        template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
        for profile in template['profiles']:
            if profile['shaft_labels']:profile['shaft_labels']=labels
        crop=[0,0,400,600]
        context={'pdf_page':1,'printed_sheet':'1','crop_pdf_display_pt':crop,'plan_title':'synthetic',
                 'calibration':{'mm_per_pdf_point':35.0,'status':'dimension_checks_passed'},'cladding_reference_color':[.9,.9,.9]}
        with patch.object(pipeline,'source',lambda:path),patch.object(mp,'load_template',lambda path=mp.TEMPLATE,t=template:t):
            return plan_layers.analyze(False,view_context=context,window_bays=[],persist=False)

    def test_dark_profile_keeps_shafts_out_of_monolith_and_opaque(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,.5,.754),['OV'])
        summary=data['summary']
        self.assertEqual(summary['material_profile']['id'],'dark-monolith-shaft754-v1')
        self.assertEqual((len(data['monolith']),summary['monolith_source_fills'],summary['shaft_fills'],len(data['shafts'])),(12,12,10,10))
        monolith_paths={row['source_path']for row in data['monolith']}
        self.assertFalse(monolith_paths&{row['source_path']for row in data['shafts']})
        self.assertTrue(all(row['labels']==['OV']for row in data['shafts']))
        self.assertTrue(all(max(row['fill'])<.6 for row in data['monolith']))
        self.assertEqual(data['cladding_reference'],[],'dark monolith fills must not become cladding references')

    def test_default_profile_has_no_shafts_and_keeps_gray753_monolith(self):
        with tempfile.TemporaryDirectory()as folder:
            data=self.run_analyze(self.build_pdf(folder,.753,.753),['OV'])
        self.assertEqual(data['summary']['material_profile']['id'],'gray753-monolith-v1')
        self.assertEqual((len(data['monolith']),len(data['shafts']),data['summary']['shaft_fills']),(22,0,0))


if __name__=='__main__':
    unittest.main()
