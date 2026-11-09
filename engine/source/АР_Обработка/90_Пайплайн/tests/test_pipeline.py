import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline as p


class GeometryTests(unittest.TestCase):
    def test_rotated_pdf_coordinates_roundtrip(self):
        for rotation in (0, 90, 180, 270):
            doc = p.fitz.open()
            page = doc.new_page(width=1000, height=700)
            page.set_rotation(rotation)
            point = p.fitz.Point(123.25, 456.75)
            restored = point * page.rotation_matrix * page.derotation_matrix
            self.assertLess(abs(point - restored), .0001)

    def test_zero_width_line_bounds_are_not_lost(self):
        self.assertTrue(p.overlaps(p.fitz.Rect(0,0,100,100), p.fitz.Rect(30,10,30,90)))
        self.assertFalse(p.overlaps(p.fitz.Rect(0,0,100,100), p.fitz.Rect(130,10,130,90)))

    def test_detached_narrow_facade_is_included(self):
        doc = p.fitz.open()
        page = doc.new_page(width=1000, height=700)
        drawings = [{'rect':p.fitz.Rect(100+i,100,400,500), 'width':.66, 'color':(0,0,0)} for i in range(10)]
        drawings.append({'rect':p.fitz.Rect(460,100,460,500), 'width':.66, 'color':(0,0,0)})
        region = p.detect_regions(page, drawings)[0]
        self.assertGreaterEqual(region['core'][2], 460)
        self.assertGreater(region['crop'][2], 460)

    def test_scale_is_fitted_separately_from_holdouts(self):
        doc = p.fitz.open()
        page = doc.new_page(width=2500, height=2500)
        scale = 100 * 25.4 / 72
        drawings, spans = [], []
        for n,(axis,value) in enumerate([('x',4000),('x',6000),('x',8000),('y',5000),('y',7000),('y',9000)]):
            offset = 100 + n*150
            length = value/scale
            if axis == 'x':
                a,b = p.fitz.Point(100,offset),p.fitz.Point(100+length,offset)
                bbox = [100+length/2-8,offset-8,100+length/2+8,offset-2]
            else:
                a,b = p.fitz.Point(offset,100),p.fitz.Point(offset,100+length)
                bbox = [offset-8,100+length/2-8,offset-2,100+length/2+8]
            drawings.append({'rect':p.fitz.Rect(a,b),'color':(0,0,0),'width':.24,'items':[('l',a,b)]})
            spans.append({'text':str(value),'bbox':bbox,'angle':0 if axis=='x' else 90})
        result = p.calibrate(page,drawings,page.rect,spans,[100])
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertAlmostEqual(result['mm_per_pdf_point'],scale,delta=1e-5)
        self.assertEqual(sum(c['role']=='held_out' for c in result['controls']),3)
        self.assertFalse(result['release_allowed'])
        wrong = p.calibrate(page,drawings,page.rect,spans,[200])
        self.assertNotEqual(wrong['status'],'dimension_checks_passed')

    def test_typical_floors_do_not_become_duplicate_views(self):
        self.assertEqual(p.levels_of('План типовых 3, 4, 5, 7 этажей на отм. +12,300'),[3,4,5,7])
        self.assertEqual(p.levels_of('План типовых этажей 4, 5, 6 на отм. +15,700'),[4,5,6])

    def test_unapproved_image_cannot_be_submitted(self):
        import tempfile
        from unittest.mock import patch
        import model_runner
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work') as temporary:
            root=Path(temporary)
            image=root/'01_Реестр/Миниатюры/p050.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'synthetic approval-test payload; not a drawing')
            with patch.object(model_runner,'ROOT',root),patch.object(model_runner.shutil,'which',return_value='unused-codex'),patch.object(model_runner.subprocess,'run') as submit:
                with self.assertRaises(PermissionError):
                    model_runner.review('gpt-6-luna',[50],timeout=1)
                submit.assert_not_called()

    def test_fragmented_door_template_survives_rotation_and_mirror(self):
        import math
        import numpy as np
        from door_detector import Element,detect
        radius=800
        arc=[(radius*math.cos(a),radius*math.sin(a)) for a in np.linspace(0,math.pi/2,13)]
        corners=[(20,-20),(780,-20),(780,20),(20,20),(20,-20)]
        for angle in (0,37,90,173,270):
            for mirror in (1,-1):
                theta=math.radians(angle)
                rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
                def transform(points):
                    return [tuple(rotation@np.array([x*mirror,y])+np.array([12000,-10000])) for x,y in points]
                elements=[Element(0,0,transform(arc),False)]
                elements.extend(Element(n+1,0,transform([a,b]),False) for n,(a,b) in enumerate(zip(corners,corners[1:])))
                elements.append(Element(99,0,transform([(-200,-20),(1200,-20)]),False))
                doors=detect(elements)
                self.assertEqual(len(doors),1,(angle,mirror))
                self.assertEqual(doors[0]['status'],'arc_and_leaf_geometrically_matched',(angle,mirror))
                self.assertEqual(len(doors[0]['components']),5)
                self.assertNotIn([99,0],[c['source'] for c in doors[0]['components']])

    def test_parallel_wall_lines_without_leaf_caps_are_rejected(self):
        import math
        import numpy as np
        from door_detector import Element,detect
        elements=[Element(0,0,[(800*math.cos(a),800*math.sin(a)) for a in np.linspace(0,math.pi/2,13)],False),
                  Element(1,0,[(20,-20),(780,-20)],False),Element(2,0,[(20,20),(780,20)],False)]
        doors=detect(elements)
        self.assertEqual(doors[0]['status'],'arc_without_confirmed_leaf')

    def test_window_profile_template_excludes_host_wall_and_duplicates(self):
        from door_detector import Element
        from window_pilot import detect
        scale=50
        bay={'id':'test','axis':'y','region_pdf_pt':[94.6,106,97.2,200]}
        def element(n,points):
            return Element(n,0,[(x*scale,-y*scale) for x,y in points],False)
        elements=[element(1,[(95,107),(95,199)]),element(2,[(96,107),(96,199)]),
                  element(3,[(95,107),(96,107)]),element(4,[(95,199),(96,199)]),
                  element(5,[(95,107),(95,199)]),element(99,[(100,106),(100,200)]),
                  element(100,[(94,150),(99,150)])]
        result=detect([bay],elements,scale)[0]
        self.assertEqual(result['status'],'profile_template_matched')
        self.assertEqual(len(result['parts']),4)
        sources=[s[0] for part in result['parts'] for s in part['source_parts']]
        self.assertNotIn(99,sources)
        self.assertNotIn(100,sources)
        self.assertIn(5,sources)
        weak=detect([dict(id='weak',axis='y',region_pdf_pt=[94.6,106,97.2,200])],[elements[0]],scale)[0]
        self.assertEqual(weak['status'],'profile_needs_review')

    def test_batch_is_blocked_while_pilot_active(self):
        with self.assertRaisesRegex(RuntimeError,'Batch processing is paused'):
            p.process([69])

    def test_two_meeting_leaves_form_one_opening(self):
        from door_detector import group_openings
        first={'id':'DOOR_LEAF_044','leaf_source':[1,0],'center_mm':[0,0],'radius_mm':800,
               'endpoints_mm':[[800,0],[0,800]]}
        second={'id':'DOOR_LEAF_045','leaf_source':[2,0],'center_mm':[1200,0],'radius_mm':400,
                'endpoints_mm':[[800,0],[1200,400]]}
        openings=group_openings([first,second])
        self.assertEqual(len(openings),1)
        self.assertEqual(openings[0]['kind'],'double_leaf')
        self.assertEqual(first['partner_leaf_ids'],['DOOR_LEAF_045'])
        second=dict(second,center_mm=[1280,0])
        self.assertEqual(len(group_openings([dict(first),second])),2)

    def test_window_junction_spans_insulation_but_rejects_crossing_gridline(self):
        from door_detector import Element
        from window_pilot import detect
        scale=50
        def element(n,points):
            return Element(n,0,[(x*scale,-y*scale) for x,y in points],False)
        bay={'id':'test','side':'left','host_plane_pdf_pt':100,'axis':'y','region_pdf_pt':[94.6,106,97.2,200]}
        elements=[element(1,[(95,107),(95,199)]),element(2,[(96,107),(96,199)]),
                  element(3,[(95,107),(96,107)]),element(4,[(95,199),(96,199)]),
                  element(10,[(96.4,105.2),(100,105.2)]),element(11,[(96.4,106.2),(100,106.2)]),
                  element(12,[(96.4,199.2),(100,199.2)]),element(13,[(96.4,200.2),(100,200.2)]),
                  element(99,[(90,199.2),(108,199.2)])]
        result=detect([bay],elements,scale)[0]
        self.assertEqual(result['status'],'profile_template_matched')
        sources={tuple(s) for part in result['parts'] for s in part['source_parts']}
        self.assertIn((12,0),sources)
        self.assertNotIn((99,0),sources)
        self.assertGreater(result['attachment_profile_parts'],0)
        self.assertAlmostEqual(result['region_pdf_pt'][1],106.2)
        self.assertAlmostEqual(result['region_pdf_pt'][3],199.2)

    def test_periodic_lamella_bars_are_not_windows(self):
        from door_detector import Element
        from window_pilot import detect
        scale=50
        bay={'id':'screen','side':'left','host_plane_pdf_pt':100,'axis':'y','region_pdf_pt':[94.6,106,97.2,206]}
        elements=[]
        for index in range(12):
            y=110+index*8
            for offset in (0,1.8):
                elements.append(Element(len(elements)+1,0,[(94*scale,-(y+offset)*scale),(99.5*scale,-(y+offset)*scale)],False))
        result=detect([bay],elements,scale)[0]
        self.assertEqual(result['status'],'lamella_screen_candidate')
        self.assertFalse(result['is_window'])

    def test_shared_window_profile_is_not_exported_twice(self):
        from window_pilot import normalize_physical_parts
        from shapely.geometry import LineString
        bays=[{'id':'A','status':'profile_template_matched','parts':[
            {'points_pdf_pt':[(0,0),(10,0)],'source_parts':[[1,0]],'role':'frame_profile'}]},
            {'id':'B','status':'profile_template_matched','parts':[
            {'points_pdf_pt':[(5,0),(15,0)],'source_parts':[[2,0]],'role':'attachment_profile'}]}]
        normalize_physical_parts(bays)
        unique={tuple(part['points_pdf_pt']):part for bay in bays for part in bay['parts']}
        self.assertEqual(len(unique),3)
        self.assertAlmostEqual(sum(LineString(points).length for points in unique),15)
        self.assertTrue(any(part['shared_owner_ids']==['A','B'] for part in unique.values()))

    def test_opaque_infill_bridge_keeps_both_full_depth_profiles(self):
        from window_pilot import frame_bridges
        rows=[{'coordinate_mm':1200,'source_parts':[[1,0]]},
              {'coordinate_mm':1600,'source_parts':[[2,0]]}]
        bridges=frame_bridges(rows,{'support_before_pdf_pt':[1300,1500]},1)
        self.assertEqual(len(bridges),1)
        self.assertEqual((bridges[0]['lo_mm'],bridges[0]['hi_mm']),(1200,1600))

    def test_combined_plan_retains_unselected_source_stroke(self):
        from integrate_windows import remaining_strokes
        from shapely.geometry import LineString
        from shapely.ops import unary_union
        source=LineString([(0,0),(10,0)])
        selected=LineString([(3,0),(7,0)])
        rest=remaining_strokes(source,[selected])
        self.assertEqual(len(rest),2)
        self.assertLess(source.hausdorff_distance(unary_union(rest+[selected])),.005)
        with self.assertRaises(ValueError):
            remaining_strokes(source,[LineString([(3,1),(7,1)])])

    def test_partial_window_screen_overlap_is_a_shared_review_junction(self):
        from window_pilot import normalize_physical_parts
        bays=[{'id':'window','status':'profile_template_matched','parts':[
                  {'points_pdf_pt':[(0,0),(10,0)],'source_parts':[[1,0]],'role':'attachment_profile'}]},
              {'id':'screen','status':'lamella_screen_candidate','parts':[
                  {'points_pdf_pt':[(5,0),(15,0)],'source_parts':[[2,0]],'role':'lamella_screen'}]}]
        normalize_physical_parts(bays)
        for bay in bays:
            shared=[q for q in bay['parts'] if q['physical_role']=='shared_window_screen_junction']
            self.assertEqual(len(shared),1)
            self.assertEqual(shared[0]['shared_owner_ids'],['screen','window'])
            self.assertEqual(shared[0]['source_parts'],[[1,0],[2,0]])
            self.assertEqual(sorted(x for x,y in shared[0]['points_pdf_pt']),[5,10])
        self.assertTrue(any(q['physical_role']=='attachment_profile' for q in bays[0]['parts']))
        self.assertTrue(any(q['physical_role']=='lamella_screen' for q in bays[1]['parts']))


if __name__ == '__main__':
    unittest.main()
