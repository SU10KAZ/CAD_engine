"""Door leaf drawn with a wider pen than the swing arc, split into collinear pieces, hinge up to 105 mm (sheet "Капельский", page 9)."""
import sys
import math
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import door_detector as dd
import material_profiles as mp
import style_samples as ss

SCALE=35.3528
ARC_PEN=.28
LEAF_PEN=.51
HINGE=(100.0,100.0)
RADIUS_MM=800
THICKNESS_MM=40


def pt(mm):return mm/SCALE


def arc_points(hinge=HINGE,radius_mm=RADIUS_MM,steps=16):
    r=pt(radius_mm)
    return [(hinge[0]+r*math.cos(math.pi/2*i/steps),hinge[1]+r*math.sin(math.pi/2*i/steps))for i in range(steps+1)]


def side(across_mm,start_mm,end_mm,hinge=HINGE):
    return ((hinge[0]+pt(start_mm),hinge[1]+pt(across_mm)),(hinge[0]+pt(end_mm),hinge[1]+pt(across_mm)))


def cap(along_mm,hinge=HINGE):
    return ((hinge[0]+pt(along_mm),hinge[1]),(hinge[0]+pt(along_mm),hinge[1]+pt(THICKNESS_MM)))


def build(arc=True,leaf=(),leaf_pen=LEAF_PEN,hinge=HINGE):
    doc=fitz.open();page=doc.new_page(width=400,height=400)
    if arc:page.draw_polyline(arc_points(hinge),color=(0,0,0),width=ARC_PEN)
    for a,b in leaf:page.draw_line(a,b,color=(0,0,0),width=leaf_pen)
    return doc,page


def run(arc=True,leaf=(),leaf_pen=LEAF_PEN,profile=None):
    doc,page=build(arc,leaf,leaf_pen)
    try:
        elements=dd.extract_elements(page,page.get_drawings(),fitz.Rect(0,0,400,400),SCALE,profile or mp.default_profile())
        return elements,dd.detect(elements)
    finally:doc.close()


def plain_leaf(start=0,end=RADIUS_MM):
    return [side(0,start,end),side(THICKNESS_MM,start,end),cap(start),cap(end)]


class DoorLeafPenTests(unittest.TestCase):
    def test_default_profile_pen_is_not_widened(self):
        self.assertEqual(mp.default_profile()['door_pen_max_width'],.4)

    def test_leaf_with_a_wider_pen_next_to_the_arc_is_a_door(self):
        elements,doors=run(leaf=plain_leaf())
        self.assertEqual(len(doors),1)
        self.assertEqual(doors[0]['status'],'arc_and_leaf_geometrically_matched')
        self.assertEqual(doors[0]['leaf_geometry']['method'],'parallel_sides_and_end_closure')
        self.assertEqual(sum(e.leaf_only for e in elements),4)
        self.assertEqual(len(doors[0]['leaf_sources']),4)

    def test_wide_strokes_are_never_arcs(self):
        elements,doors=run(arc=False,leaf=plain_leaf())
        wide=fitz.open();page=wide.new_page(width=400,height=400)
        page.draw_polyline(arc_points(),color=(0,0,0),width=LEAF_PEN)
        found=dd.extract_elements(page,page.get_drawings(),fitz.Rect(0,0,400,400),SCALE,mp.default_profile())
        self.assertEqual((elements,doors,found),([],[],[]),'no arc of the regular pen: nothing is a candidate')

    def test_wide_strokes_far_from_an_arc_are_not_taken(self):
        doc,page=build()
        page.draw_line((300,300),(300+pt(600),300),color=(0,0,0),width=LEAF_PEN)
        try:
            elements=dd.extract_elements(page,page.get_drawings(),fitz.Rect(0,0,400,400),SCALE,mp.default_profile())
        finally:doc.close()
        self.assertEqual([e for e in elements if e.leaf_only],[])

    def test_wall_lines_of_the_wide_pen_without_an_arc_are_not_a_door(self):
        walls=[side(0,0,RADIUS_MM),side(THICKNESS_MM,0,RADIUS_MM),side(300,0,RADIUS_MM)]
        elements,doors=run(arc=False,leaf=walls)
        self.assertEqual((elements,doors),([],[]))

    def test_wide_pen_beyond_the_leaf_limit_is_not_taken(self):
        elements,doors=run(leaf=plain_leaf(),leaf_pen=.7)
        self.assertEqual([d for d in doors if d['leaf_source']],[])

    def test_leaf_sides_in_collinear_pieces_are_one_door(self):
        # Sides start at 50 mm and 100 mm, the caps stand at the real ends 0 and 800 mm: only merged pieces reach the end caps.
        leaf=[side(0,50,300),side(0,300,520),side(0,500,RADIUS_MM),side(0,0,50),
              side(THICKNESS_MM,100,420),side(THICKNESS_MM,420,RADIUS_MM),side(THICKNESS_MM,0,100),cap(0),cap(RADIUS_MM)]
        elements,doors=run(leaf=leaf)
        self.assertEqual(len(doors),1)
        self.assertEqual(doors[0]['status'],'arc_and_leaf_geometrically_matched')
        self.assertGreaterEqual(len(doors[0]['leaf_sources']),9)
        self.assertAlmostEqual(doors[0]['leaf_geometry']['hinge_offset_mm'],0,delta=2)

    def test_pieces_with_a_gap_are_not_merged(self):
        leaf=[side(0,0,300),side(0,400,RADIUS_MM),side(THICKNESS_MM,0,RADIUS_MM),cap(0),cap(RADIUS_MM)]
        elements,doors=run(leaf=leaf)
        self.assertEqual([d for d in doors if d['leaf_source']],[])

    def test_hinge_start_up_to_105_mm_is_a_door(self):
        self.assertEqual(dd.LEAF['hinge_start_max_mm'],105)
        for start,expected in((102,1),(108,0)):
            leaf=[side(0,start,RADIUS_MM),side(THICKNESS_MM,start,RADIUS_MM),cap(start),cap(RADIUS_MM)]
            elements,doors=run(leaf=leaf)
            self.assertEqual(len([d for d in doors if d['leaf_source']]),expected,f'start {start}')

    def test_single_piece_sides_keep_the_established_match(self):
        elements,doors=run(leaf=plain_leaf())
        self.assertAlmostEqual(doors[0]['leaf_geometry']['thickness_mm'],THICKNESS_MM,delta=1)
        self.assertNotIn('merged',doors[0]['leaf_geometry'].get('method',''))


class SampleDoorLeafPenTests(unittest.TestCase):
    def sample(self,leaf):
        doc,page=build(leaf=leaf)
        try:
            sheet=ss.Sheet(page);middle=arc_points()[8]
            return ss._sample_door(sheet,*middle)
        finally:doc.close()

    def test_sample_takes_the_leaf_pen_next_to_the_arc_pen(self):
        row=self.sample(plain_leaf())
        self.assertEqual((row['pen'],row['leaf_pen']),(round(ARC_PEN,3),LEAF_PEN))

    def test_sample_without_leaf_strokes_has_no_leaf_pen(self):
        self.assertIsNone(self.sample([])['leaf_pen'])

    def test_wall_line_longer_than_the_radius_is_not_a_leaf(self):
        wall=[side(-10,-3000,3000)]
        self.assertIsNone(self.sample(wall)['leaf_pen'])


if __name__=='__main__':unittest.main()
