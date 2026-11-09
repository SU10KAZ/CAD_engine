import sys
import json
import unittest
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plan_layers import pdf_fill_region,balanced_cross_hatch,StrokeIndex
from shapely.geometry import Polygon,LineString


class PlanLayerTests(unittest.TestCase):
    def test_crossing_source_fill_is_split_by_winding_without_new_edges(self):
        source=[(0,0),(10,10),(0,10),(10,0),(0,0)]
        for even_odd in(False,True):
            g=pdf_fill_region([source],even_odd)
            self.assertAlmostEqual(g.area,50)
            self.assertTrue(g.is_valid)
            self.assertLess(g.boundary.difference(LineString(source).buffer(1e-8)).length,1e-6)

    def test_retraced_source_path_respects_fill_rule_and_room_hole(self):
        outer=[(0,0),(10,0),(10,10),(0,10),(0,0)]
        double=outer+outer[1:]
        hole=[(3,3),(3,7),(7,7),(7,3),(3,3)]
        self.assertAlmostEqual(pdf_fill_region([double,hole]).area,100)
        self.assertAlmostEqual(pdf_fill_region([double,hole],even_odd=True).area,16)
        self.assertAlmostEqual(pdf_fill_region([outer+[(0,5),(0,0)],hole]).area,84)

    def test_real_wide_opening_doors_keep_leaf_and_reject_adjacent_wall(self):
        from door_detector import Element,detect
        template=json.loads((Path(__file__).resolve().parents[1]/'templates/door-wide-opening-v1.json').read_text(encoding='utf-8'))
        fixtures=json.loads((Path(__file__).parent/'fixtures/wide_doors.json').read_text(encoding='utf-8'))
        for fixture in fixtures:
            for angle,mirror in [(0,1),(37,-1),(173,1)]:
                a=math.radians(angle)
                def transform(points):
                    return [(x*mirror*math.cos(a)-y*math.sin(a)+2000,x*mirror*math.sin(a)+y*math.cos(a)-7000)for x,y in points]
                elements=[Element(q['source_path'],q['part'],transform(q['points']),q['closed'])for q in fixture['elements']]
                elements.append(Element(999999,0,transform([(-200,0),(1200,0)]),False))
                self.assertEqual(detect(elements),[])
                found=detect(elements,circle_template=template,id_start=66)
                self.assertEqual(len(found),1)
                self.assertEqual(found[0]['id'],'DOOR_LEAF_066')
                self.assertEqual(found[0]['status'],'arc_and_leaf_geometrically_matched')
                self.assertAlmostEqual(found[0]['sweep_deg'],170,delta=.01)
                self.assertNotIn([999999,0],[c['source']for c in found[0]['components']])

    def test_compound_fill_preserves_room_holes_and_fill_rule(self):
        outer=[(0,0),(10,0),(10,10),(0,10),(0,0)]
        inner=[(3,3),(7,3),(7,7),(3,7),(3,3)]
        self.assertAlmostEqual(pdf_fill_region([outer,inner]).area,100)
        self.assertAlmostEqual(pdf_fill_region([outer,inner[::-1]]).area,84)
        self.assertAlmostEqual(pdf_fill_region([outer,inner],even_odd=True).area,84)

    def test_crosses_distinguish_insulation_from_lining_texture(self):
        fixtures=json.loads((Path(__file__).parent/'fixtures/hatch_patterns.json').read_text(encoding='utf-8'))
        for fixture in fixtures:
            for dx,dy in [(0,0),(1200,-700)]:
                lines=[{'points':[(x+dx,y+dy)for x,y in item['points']]}for item in fixture['lines']]
                self.assertEqual(balanced_cross_hatch(lines,1),fixture['expected_insulation_pattern'])

    def test_source_stroke_clipping_does_not_bridge_a_material_hole(self):
        index=StrokeIndex([{'source_path':8,'part':2,'points':[(0,5),(10,5)]}])
        region=Polygon([(0,0),(10,0),(10,10),(0,10)],holes=[[(4,4),(6,4),(6,6),(4,6)]])
        pieces=index.clips(region)
        self.assertEqual(len(pieces),2)
        self.assertEqual({item['source_path']for item in pieces},{8})
        self.assertAlmostEqual(sum(LineString(item['points']).length for item in pieces),8)
        self.assertEqual(sorted([tuple(item['points'][0]),tuple(item['points'][-1])]for item in pieces),
                         [[(0.0,5.0),(4.0,5.0)],[(6.0,5.0),(10.0,5.0)]])


if __name__=='__main__':unittest.main()
