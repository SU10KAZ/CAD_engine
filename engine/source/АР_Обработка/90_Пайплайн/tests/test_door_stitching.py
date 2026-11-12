"""Swing arcs exported as one-segment 0.48 pt paths on a coarse vertex grid (sheet "Остров 14", page 9)."""
import sys
import json
import math
import unittest
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import door_detector as dd
import material_profiles as mp

SCALE=35.3528
GRID=.12
PEN=.48
DARK='dark-monolith-shaft754-v1'
HINGE=(100.0,100.0)


def snap(point):
    return (round(point[0]/GRID)*GRID,round(point[1]/GRID)*GRID)


def swing_strokes(tilt_deg,radius_mm=800,segments=9,leaf_thickness_mm=40):
    """Quarter arc of 9 one-segment strokes and a leaf of 4 separate strokes, every vertex rounded to the source grid."""
    tilt=math.radians(tilt_deg);ux,uy=math.cos(tilt),math.sin(tilt);vx,vy=-uy,ux

    def at(along,across):
        return HINGE[0]+along*ux+across*vx,HINGE[1]+along*uy+across*vy

    thickness=leaf_thickness_mm/SCALE;RADIUS_PT=radius_mm/SCALE
    arc=[at(RADIUS_PT*math.cos(math.pi/2*i/segments),RADIUS_PT*math.sin(math.pi/2*i/segments))for i in range(segments+1)]
    corners=[at(0,0),at(RADIUS_PT,0),at(RADIUS_PT,thickness),at(0,thickness)]
    lines=[(arc[i],arc[i+1])for i in range(segments)]
    lines+=[(corners[i],corners[(i+1)%4])for i in range(4)]
    return [(snap(a),snap(b))for a,b in lines]


def build_page(lines,width=PEN):
    doc=fitz.open();page=doc.new_page(width=400,height=400)
    for a,b in lines:page.draw_line(a,b,color=(0,0,0),width=width)
    return doc,page


def profile(profile_id=DARK,**changes):
    return {**mp.profile_by_id(profile_id),**changes}


def doors_for(lines,settings,width=PEN):
    doc,page=build_page(lines,width)
    try:
        elements=dd.extract_elements(page,page.get_drawings(),fitz.Rect(0,0,400,400),SCALE,settings)
        return [row for row in dd.detect(elements)if row['leaf_source']],elements
    finally:doc.close()


class DoorStitchingTests(unittest.TestCase):
    def test_fragmented_arc_with_separate_leaf_strokes_is_one_door_in_dark_profile(self):
        doors,elements=doors_for(swing_strokes(7),profile())
        self.assertEqual(len(doors),1)
        door=doors[0]
        self.assertAlmostEqual(door['radius_mm'],800,delta=15)
        stitched=[e for e in elements if e.fragments]
        self.assertEqual(len(stitched),1)
        self.assertEqual(len(stitched[0].fragments),9,'nine source segments of the arc are joined')
        self.assertEqual(len(stitched[0].parts),9)
        self.assertEqual(door['status'],'arc_and_leaf_geometrically_matched')
        self.assertEqual(door['leaf_geometry']['method'],'parallel_sides_and_end_closure')

    def test_default_profile_does_not_take_the_0_48_pen(self):
        for settings in(None,profile('gray753-monolith-v1')):
            doors,elements=doors_for(swing_strokes(7),settings)
            self.assertEqual(elements,[],'0.48 pt strokes are beyond the 0.4 pen limit')
            self.assertEqual(doors,[])

    def test_each_dark_profile_setting_is_needed(self):
        # A 500 mm leaf: its grid-rounded arc misses the strict 1.5 mm fit, and its tilted sides miss the 2.5 mm parallelism.
        lines=swing_strokes(3,500)
        self.assertEqual(len(doors_for(lines,profile())[0]),1)
        self.assertEqual(doors_for(lines,profile(door_pen_max_width=.4))[0],[],'pen limit')
        self.assertEqual(doors_for(lines,profile(door_stitch_segments=False))[0],[],'no stitching, no arc')
        self.assertEqual(doors_for(lines,profile(door_grid_tolerance=False))[0],[],'no grid tolerance, arc and leaf are rejected')

    def test_grid_tolerance_is_only_added_with_a_found_grid(self):
        doors,elements=doors_for(swing_strokes(3,500),profile())
        arc=[e for e in elements if e.fragments][0]
        self.assertAlmostEqual(arc.grid_quantum_mm,GRID*SCALE,places=2)
        self.assertAlmostEqual(dd.grid_allowance_mm(arc),GRID*math.sqrt(2)/2*SCALE,places=2)
        self.assertGreater(doors[0]['grid_allowance_mm'],2.9)
        self.assertIn('grid_tolerance_added_mm',doors[0])
        plain=dd.Element(1,0,arc.points,False)
        self.assertEqual(dd.grid_allowance_mm(plain),0.0)
        self.assertIsNone(dd.circle_arc(plain),'without a known grid the strict tolerance is unchanged')

    def test_arc_fragments_stay_separate_source_parts_for_door_lines(self):
        _,elements=doors_for(swing_strokes(7),profile())
        arc=[e for e in elements if e.fragments][0]
        keys=[key for key,_ in arc.fragments]
        self.assertEqual(len(set(keys)),9)
        self.assertEqual(arc.key,keys[0])
        for key,points in arc.fragments:self.assertEqual(len(points),2)

    def test_leaf_strokes_are_not_stitched(self):
        _,elements=doors_for(swing_strokes(7),profile())
        self.assertEqual(len([e for e in elements if not e.fragments]),4,'4 leaf strokes stay as exported')


def segment(n,a,b):
    return dd.Element(n,0,[a,b],False)


class StitchCurvesTests(unittest.TestCase):
    CURVE=[(0,0),(100,0),(200,30),(290,90),(360,170)]

    def curve(self,start=0):
        return [segment(start+i,self.CURVE[i],self.CURVE[i+1])for i in range(4)]

    def test_smooth_chain_joins_through_degree_two_nodes(self):
        joined=dd.stitch_curves(self.curve(),1.0)
        self.assertEqual(len(joined),1)
        self.assertEqual(joined[0].points,self.CURVE)
        self.assertEqual(joined[0].parts,((0,0),(1,0),(2,0),(3,0)))

    def test_tee_junction_is_not_stitched(self):
        elements=self.curve()+[segment(9,(100,0),(100,-80))]
        joined=dd.stitch_curves(elements,1.0)
        # Node (100, 0) has three ends: nothing may cross it.
        for element in joined:
            keys={key[0]for key in element.parts}
            self.assertFalse({0,1}<=keys,'a chain crossing the tee node')
        self.assertIn(9,[e.source_path for e in joined])

    def test_sharp_corner_is_not_stitched(self):
        corner=[segment(0,(0,0),(100,0)),segment(1,(100,0),(100,100)),segment(2,(100,100),(0,100)),segment(3,(0,100),(0,0.05))]
        joined=dd.stitch_curves(corner,1.0)
        self.assertEqual(len(joined),4)
        self.assertTrue(all(not e.fragments for e in joined))

    def test_straight_run_is_left_as_exported(self):
        run=[segment(i,(i*100,0),(i*100+100,0))for i in range(5)]
        self.assertEqual(len(dd.stitch_curves(run,1.0)),5)

    def test_nodes_join_within_the_grid_step_only(self):
        near=self.curve();near[1]=segment(1,(100+0.1*1.0,0),(200,30))
        self.assertEqual(len(dd.stitch_curves(near,1.0)),1)
        far=self.curve();far[1]=segment(1,(100+0.4*1.0,0),(200,30))
        self.assertEqual(len(dd.stitch_curves(far,1.0)),4,'a gap of 0.4 pt is wider than the stitch tolerance 0.15 pt')

    def test_clipped_and_closed_elements_are_never_stitched(self):
        elements=self.curve();elements[2]=dd.Element(2,0,[(200,30),(290,90)],False,{'clip':True})
        self.assertEqual(len(dd.stitch_curves(elements,1.0)),4)
        ring=dd.Element(7,0,[(0,0),(10,0),(10,10),(0,0)],True)
        self.assertEqual(dd.stitch_curves([ring],1.0),[ring])


class ProfileSettingsTests(unittest.TestCase):
    def test_door_settings_come_from_the_profile(self):
        template=mp.load_template()
        self.assertEqual(mp.door_settings(mp.profile_by_id(DARK,template)),(.5,True,True))
        self.assertEqual(mp.door_settings(mp.profile_by_id('gray753-monolith-v1',template)),(.4,False,False))
        self.assertEqual(mp.door_settings(None),(.4,False,False))

    def test_template_rejects_bad_door_fields(self):
        template=json.loads(mp.TEMPLATE.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'t.json'
            for mutate in(lambda t:t['profiles'][0].pop('door_pen_max_width'),lambda t:t['profiles'][0].update(door_pen_max_width=0),
                          lambda t:t['profiles'][1].update(door_stitch_segments='yes'),lambda t:t['profiles'][1].pop('door_grid_tolerance')):
                broken=json.loads(json.dumps(template));mutate(broken);path.write_text(json.dumps(broken),encoding='utf-8')
                with self.assertRaises(ValueError):mp.load_template(path)


if __name__=='__main__':unittest.main()
