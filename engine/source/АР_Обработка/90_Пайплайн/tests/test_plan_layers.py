import sys
import json
import unittest
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plan_layers import (pdf_fill_region,balanced_cross_hatch,StrokeIndex,diagonal_direction_share,select_insulation,
    sparse_underlay,sparse_hatch_applies,sampled_uncovered_area,reference_hatch_density,diagonal_length_fraction,monolith_from_concrete_hatch,thin_face_candidate,cross_hatch,uncovered_area,restore_split_columns,halftone_face_stroke,buffered_strokes)
from shapely.geometry import Polygon,LineString,box,mapping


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


def one_way_hatch(x0,x1,y0,y1,step=80,marks=True):
    """Block masonry of a strip: 45-degree strokes of one direction and small triangle marks with sides off 45 degrees."""
    width=x1-x0;lines=[];y=y0-width
    while y<y1:
        lines.append({'source_path':1,'part':len(lines),'points':[(x0,y),(x1,y+width)]});y+=step
    if marks:
        y=y0+60
        while y<y1-60:
            cx=x0+width/2
            lines.append({'source_path':2,'part':len(lines),'points':[(cx-20,y),(cx+20,y),(cx,y-45),(cx-20,y)]});y+=300
    return lines


def crossed_hatch(x0,x1,y0,y1,step=120):
    width=x1-x0;lines=[];y=y0-width
    while y<y1:
        lines.append({'source_path':3,'part':len(lines),'points':[(x0,y),(x1,y+width)]})
        lines.append({'source_path':4,'part':len(lines),'points':[(x1,y),(x0,y+width)]});y+=step
    return lines


class MasonryAcceptanceExtrasTests(unittest.TestCase):
    THIN={'min_face_width_pt':.23,'min_density_ratio':.66,'min_effective_width_mm':60,'max_effective_width_mm':300,'max_minor_direction_share':.2,
          'max_halftone_boundary_fraction':.2,'min_diagonal_fraction':.4}
    SPARSE={'min_area_mm2':50000,'max_density_ratio':.57,'max_share':.1}
    REFERENCE={'min_underlays':20}
    ACCEPTANCE={'min_area_mm2':3000,'min_effective_width_mm':35,'min_hatch_lines':2,'min_hatch_density':.002,'min_boundary_fraction':.45,'max_effective_width_mm':None}

    def test_diagonal_direction_share_separates_cross_hatch_from_one_way_hatch(self):
        self.assertAlmostEqual(diagonal_direction_share(crossed_hatch(0,200,0,2000),1),.5,delta=.02)
        self.assertEqual(diagonal_direction_share(one_way_hatch(0,200,0,2000),1),0)
        # No 45-degree stroke at all: nothing to judge.
        self.assertIsNone(diagonal_direction_share([{'points':[(0,0),(100,0)]},{'points':[(0,0),(10,100)]}],1))
        # Metric: at 2 mm per point a 20 pt stroke is 40 mm long and counts, a 10 pt stroke (20 mm) does not.
        self.assertEqual(diagonal_direction_share([[(0,0),(20,20)],[(0,0),(-10,10)]],2),0)

    def test_underlay_beside_a_panel_is_insulation_only_with_hatch_of_both_directions(self):
        wall=box(0,0,200,2000);panel=[{'geometry':mapping(box(210,0,310,2000))}]
        def chosen(lines):
            fills=[{'source_path':7,'fill':[1,1,1],'geometry':mapping(wall)}]
            return select_insulation(fills,panel,StrokeIndex(lines),1)
        # Block masonry of a shaft wall beside the dark wedge of the shaft: one hatch direction and triangle marks.
        masonry=one_way_hatch(0,200,0,2000)
        self.assertTrue(cross_hatch(masonry,1),'the weak test alone still takes the marks for a cross hatch')
        self.assertEqual(chosen(masonry),[])
        # Insulation beside a cladding strip: crossed diagonals.
        found=chosen(crossed_hatch(0,200,0,2000))
        self.assertEqual(len(found),1);self.assertEqual(found[0]['source_path'],7)
        # Without a panel nearby only the balanced cross hatch of an internal wall is insulation, as before.
        fills=[{'source_path':7,'fill':[1,1,1],'geometry':mapping(wall)}]
        self.assertEqual(select_insulation(fills,[],StrokeIndex(masonry),1),[])

    def test_large_underlay_with_sparse_hatch_is_not_a_wall(self):
        # A 1:200 sheet, masonry hatch 0.0122 mm per mm2. An opening in a monolith wall with a few hatch strokes:
        # 0.18 m2 at 0.0056 mm of hatch per mm2.
        self.assertTrue(sparse_underlay(180000,.0056,.0122,self.SPARSE))
        # The masonry hatch of the sheet and small leftovers stay as they were; no rule or no reference, no change.
        self.assertFalse(sparse_underlay(180000,.0095,.0122,self.SPARSE))
        self.assertFalse(sparse_underlay(12000,.004,.0122,self.SPARSE))
        self.assertFalse(sparse_underlay(180000,.0056,.0122,None))
        self.assertFalse(sparse_underlay(180000,.0056,None,self.SPARSE))
        # A 1:300 sheet of the same project: the same paper hatch is 0.0065-0.0084 mm per mm2 in building millimetres,
        # every wall of it is far above 0.57 of its own reference.
        self.assertFalse(sparse_underlay(180000,.0065,.0069,self.SPARSE))
        self.assertTrue(sparse_underlay(180000,.0035,.0069,self.SPARSE))

    def test_sparse_rule_is_off_on_a_sheet_with_a_second_sparser_masonry_hatch(self):
        brick=[(200000,.0122,True)]*40
        # One opening with a few strokes among forty walls: the rule stays and catches it.
        rule,record=sparse_hatch_applies(brick+[(180000,.0056,False)],.0122,self.SPARSE)
        self.assertEqual(rule,self.SPARSE);self.assertTrue(record['applied']);self.assertEqual(record['sparse_underlays'],1)
        # Aerated blocks drawn with a hatch half as dense beside brick: ten walls of forty, all accepted by the profile.
        rule,record=sparse_hatch_applies(brick+[(200000,.006,True)]*10,.0122,self.SPARSE)
        self.assertIsNone(rule);self.assertFalse(record['applied']);self.assertEqual(record['sparse_underlays'],10)
        # A sheet without sparse underlays, no reference or no rule: nothing to record.
        self.assertEqual(sparse_hatch_applies(brick,.0122,self.SPARSE),(self.SPARSE,None))
        self.assertEqual(sparse_hatch_applies(brick,None,self.SPARSE),(None,None))

    def test_reference_hatch_density_is_the_median_of_accepted_underlays(self):
        self.assertAlmostEqual(reference_hatch_density([.012]*10+[.0125]*11,self.REFERENCE),.0125)
        self.assertAlmostEqual(reference_hatch_density([.01]*10+[.014]*10,self.REFERENCE),.012)
        # Too few accepted underlays to know the hatch of the sheet, or no rule: no reference.
        self.assertIsNone(reference_hatch_density([.012]*19,self.REFERENCE))
        self.assertIsNone(reference_hatch_density([.012]*30,None))

    def test_thin_pen_faces_count_only_for_a_wall_with_the_full_one_way_masonry_hatch(self):
        wall=one_way_hatch(0,200,0,2000);area=200*2000;length=sum(LineString(q['points']).length for q in wall)
        effective=2*area/(2*(200+2000));density=length/area
        self.assertGreater(density,.008)
        self.assertTrue(thin_face_candidate(area,effective,density,.0122,wall,1,self.ACCEPTANCE,self.THIN))
        # Cross-hatched bits of insulation at the facade.
        crossed=crossed_hatch(0,200,0,2000)
        self.assertFalse(thin_face_candidate(area,effective,density,.0122,crossed,1,self.ACCEPTANCE,self.THIN))
        # A 50 mm layer, a wide hatched field (roof slope), a sparse hatch, a tiny scrap, the rule switched off.
        self.assertFalse(thin_face_candidate(area,49,density,.0122,wall,1,self.ACCEPTANCE,self.THIN))
        self.assertFalse(thin_face_candidate(8e6,1169,density,.0122,wall,1,self.ACCEPTANCE,self.THIN))
        self.assertFalse(thin_face_candidate(area,effective,.0056,.0122,wall,1,self.ACCEPTANCE,self.THIN))
        self.assertFalse(thin_face_candidate(2000,effective,density,.0122,wall,1,self.ACCEPTANCE,self.THIN))
        self.assertFalse(thin_face_candidate(area,effective,density,.0122,wall,1,self.ACCEPTANCE,None))
        # No reference hatch on the sheet: the rule is off. A sheet with a sparser hatch (1:300) takes a sparser wall.
        self.assertFalse(thin_face_candidate(area,effective,density,None,wall,1,self.ACCEPTANCE,self.THIN))
        self.assertTrue(thin_face_candidate(area,effective,.0065,.0069,wall,1,self.ACCEPTANCE,self.THIN))
        # A stone pattern: polygons whose edges are mostly not 45-degree diagonals, a few happen to be (one direction).
        stones=[{'points':[(x,0),(x+60,0),(x+90,30),(x+60,100),(x,100),(x,0)]}for x in range(0,1900,100)]
        self.assertLess(diagonal_length_fraction(stones,1),.4)
        self.assertFalse(thin_face_candidate(area,effective,density,.0122,stones,1,self.ACCEPTANCE,self.THIN))
        self.assertGreater(diagonal_length_fraction(wall,1),.8)

    def test_uncovered_area_in_chunks_equals_one_buffer_of_all_strokes(self):
        from shapely.ops import unary_union
        region=box(0,0,6000,3000).difference(box(2000,1000,2600,1500))
        strokes=[LineString(q['points'])for q in crossed_hatch(0,200,0,2800)+crossed_hatch(900,1100,300,3000)+crossed_hatch(4000,5200,0,1500)]
        expected=region.difference(unary_union(strokes).buffer(300)).area
        self.assertGreater(expected,1e6)
        for chunk in(1,7,1500):
            self.assertAlmostEqual(uncovered_area(region,strokes,300,0,chunk),expected,delta=expected*1e-9)
        # A region fully within reach of the ink: the early exit returns an area not above the limit.
        strip=box(0,0,200,2800);inner=[LineString(q['points'])for q in crossed_hatch(0,200,0,2800)]
        self.assertLessEqual(uncovered_area(strip,inner,300,1,chunk=3),1)
        self.assertEqual(uncovered_area(strip,[],300,1),strip.area)

    def test_stroke_set_that_geos_cannot_buffer_at_once_is_buffered_in_halves(self):
        import plan_layers
        from unittest.mock import patch
        from shapely.errors import GEOSException
        from shapely.ops import unary_union as real_union
        strokes=[LineString(q['points'])for q in crossed_hatch(0,200,0,2800)];expected=real_union(strokes).buffer(300)
        def limited(items):
            # Stands for std::bad_alloc on a large set of strokes: more than four line strings at once fail.
            items=list(items)
            if len(items)>4 and all(q.geom_type=='LineString'for q in items):raise GEOSException('std::bad_alloc')
            return real_union(items)
        with patch.object(plan_layers,'unary_union',side_effect=limited):
            got=buffered_strokes(strokes,300)
            self.assertAlmostEqual(got.symmetric_difference(expected).area,0,delta=expected.area*1e-9)
            region=box(0,0,3000,2800);self.assertAlmostEqual(uncovered_area(region,strokes,300,0),region.difference(expected).area,delta=1)
        # Many strokes: a region half of which is far from any stroke is rejected by the grid sample, at once and above
        # the limit; a covered region still gets its exact area.
        many=[LineString([(x,0),(x,3000)])for x in range(0,3204,2)]
        with patch.object(plan_layers,'buffered_strokes',side_effect=AssertionError('the exact area is not needed')):
            self.assertGreater(uncovered_area(box(0,0,3000,6000),many,300,1000),10*1000)
        self.assertEqual(uncovered_area(box(0,0,3000,2800),many,300,1000),0)
        # The sample is a lower bound: strokes 2 x 300 mm apart leave nothing farther than 300 mm, the bound is 0.
        apart=[LineString([(x,0),(x,3000)])for x in range(0,3000*600,600)][:1601]
        self.assertEqual(sampled_uncovered_area(box(0,0,3000,3000),apart,300)[1],0)
        missing,bound=sampled_uncovered_area(box(0,0,3000,6000),many,300)
        from shapely.ops import unary_union as union_all_lines
        exact=box(0,0,3000,6000).difference(union_all_lines(many).buffer(300)).area
        self.assertGreater(missing,0);self.assertLessEqual(bound,exact)
        with patch.object(plan_layers,'unary_union',side_effect=GEOSException('std::bad_alloc')):
            self.assertTrue(buffered_strokes(strokes[:1],300).is_empty)

    SPLIT={'min_side_mm':150,'max_side_mm':900,'max_fill_ratio':.93,'min_masonry_share_of_rest':.95,'min_outline_support':.9,'min_masonry_left_mm2':3000}

    def outline(self,rectangle):
        pts=list(rectangle.exterior.coords)
        return StrokeIndex([{'source_path':900+i,'part':0,'points':[a,b]}for i,(a,b)in enumerate(zip(pts,pts[1:]))])

    def test_column_cut_by_a_wall_drawn_over_it_gets_its_whole_outline_back(self):
        from shapely.geometry import shape
        from shapely.ops import unary_union
        # A 400 x 400 column: the grey fill is two 100 x 400 strips, a 200 mm wall runs through between them.
        column=box(1000,1000,1400,1400);wall=box(0,1100,3000,1300)
        concrete=[{'source_path':5,'geometry':mapping(unary_union([box(1000,1000,1400,1100),box(1000,1300,1400,1400)]))},
                  {'source_path':6,'geometry':mapping(box(2000,0,2250,900))}];source_row=concrete[0]
        masonry=[{'source_path':7,'geometry':mapping(wall),'hatch_lines':[]},{'source_path':8,'geometry':mapping(box(1100,1300,1300,1340)),'hatch_lines':[]}]
        restored=restore_split_columns(concrete,masonry,self.outline(column),1,self.SPLIT)
        self.assertEqual([q['source_path']for q in restored],[5]);self.assertEqual(restored[0]['sides_mm'],[400.0,400.0])
        self.assertAlmostEqual(shape(concrete[0]['geometry']).area,400*400,delta=1);self.assertTrue(concrete[0]['column_outline_restored'])
        self.assertAlmostEqual(shape(concrete[0]['source_fill_geometry']).area,2*100*400,delta=1)
        self.assertAlmostEqual(shape(concrete[1]['geometry']).area,250*900,delta=1);self.assertNotIn('column_outline_restored',concrete[1])
        # The source fill row (shared with the list of all fills of the sheet) is not changed: the column is a new row.
        self.assertIsNot(concrete[0],source_row);self.assertNotIn('column_outline_restored',source_row)
        self.assertAlmostEqual(shape(source_row['geometry']).area,2*100*400,delta=1)
        # The wall is cut by the column and stays as two pieces; a masonry scrap wholly inside the column is dropped.
        self.assertEqual([q['source_path']for q in masonry],[7]);left=shape(masonry[0]['geometry'])
        self.assertAlmostEqual(left.area,wall.area-200*400,delta=1);self.assertTrue(left.intersection(column).area<1)
        self.assertTrue(masonry[0]['cut_by_restored_column'])

    def test_column_is_not_restored_without_the_whole_outline_the_masonry_inside_or_the_rule(self):
        from shapely.geometry import shape
        from shapely.ops import unary_union
        column=box(1000,1000,1400,1400);split=unary_union([box(1000,1000,1400,1100),box(1000,1300,1400,1400)])
        def run(fill=split,wall=box(0,1100,3000,1300),index=None,rule=None):
            concrete=[{'source_path':5,'geometry':mapping(fill)}];masonry=[{'source_path':7,'geometry':mapping(wall),'hatch_lines':[]}]
            found=restore_split_columns(concrete,masonry,index or self.outline(column),1,self.SPLIT if rule is None else rule)
            return found,shape(concrete[0]['geometry']).area,shape(masonry[0]['geometry']).area
        self.assertEqual(len(run()[0]),1)
        # Two separate monolith pieces with a wall between them and no outline of a whole column around.
        open_outline=StrokeIndex([{'source_path':1,'part':0,'points':[(1000,1000),(1400,1000)]},{'source_path':2,'part':0,'points':[(1000,1400),(1400,1400)]}])
        self.assertEqual(run(index=open_outline),([],split.area,3000*200))
        # An L-shaped pylon: the rest of its rectangle is a room, not masonry.
        pylon=unary_union([box(1000,1000,1400,1100),box(1000,1000,1100,1400)])
        self.assertEqual(run(fill=pylon,wall=box(0,5000,3000,5200),index=self.outline(column))[0],[])
        # A whole column, a large wall block, the rule switched off.
        self.assertEqual(run(fill=column)[0],[])
        big=unary_union([box(0,0,2000,400),box(0,800,2000,1200)])
        self.assertEqual(run(fill=big,wall=box(-500,400,2500,800),index=self.outline(box(0,0,2000,1200)))[0],[])
        self.assertEqual(run(rule={})[0],[])

    def test_column_half_under_a_wall_is_found_by_its_concrete_hatch(self):
        from shapely.geometry import shape
        # A 450 x 400 column: the grey fill is only the lower half, a 200 mm wall underlay covers the upper half;
        # the concrete hatch of the column runs over the whole column.
        column=box(1000,1000,1450,1400);wall=box(0,1000,3000,1200)
        hatch=StrokeIndex([{'source_path':300+i,'part':0,'points':[(1000+x,1000),(1000+x+400,1400)]if x<50 else[(1000+x,1000),(1450,1450-x)]}
                           for i,x in enumerate((0,150,300))])
        def run(index=hatch,fill=box(1000,1200,1450,1400)):
            concrete=[{'source_path':5,'geometry':mapping(fill)}];masonry=[{'source_path':7,'geometry':mapping(wall),'hatch_lines':[]}]
            return restore_split_columns(concrete,masonry,self.outline(column),1,self.SPLIT,index),concrete,masonry
        found,concrete,masonry=run()
        self.assertEqual(len(found),1);self.assertEqual(found[0]['sides_mm'],[400.0,450.0]);self.assertTrue(found[0]['outline_from_concrete_hatch'])
        self.assertAlmostEqual(shape(concrete[0]['geometry']).area,450*400,delta=1)
        self.assertAlmostEqual(shape(masonry[0]['geometry']).area,3000*200-450*200,delta=1)
        # Without the concrete hatch the half is a whole rectangle of its own: nothing to restore, as before.
        self.assertEqual(run(index=None)[0],[])
        self.assertEqual(run(index=StrokeIndex([{'source_path':1,'part':0,'points':[(1000,1200),(1200,1400)]}]))[0],[])

    HATCH_MONOLITH={'min_contour_width_pt':.5,'cluster_radius_mm':400,'min_area_mm2':5000,'max_area_mm2':2000000,
                    'max_effective_width_mm':450,'min_density_ratio':.5,'min_reference_fills':5}

    def test_monolith_from_concrete_hatch_stays_inside_the_view_frame(self):
        from shapely.geometry import shape
        from shapely.ops import unary_union
        # A 200 mm wall from 0 to 5000 mm, the frame of the view at x = 3000: its grey fill is cut by the frame, its hatch
        # strokes and face contours run on, a cross wall closes the face at 5000.
        view=box(-10000,-10000,3000,10000);wall=box(0,0,5000,200)
        fills=[{'source_path':1,'geometry':mapping(wall.intersection(view)),'concrete_hatch_density':.01}]
        fills+=[{'source_path':10+i,'geometry':mapping(box(-5000+i*600,5000,-4600+i*600,5400)),'concrete_hatch_density':.01}for i in range(6)]
        hatch=StrokeIndex([{'source_path':500,'part':k,'points':[(x,0),(x+200,200)]}for k,x in enumerate(range(0,4800,100))])
        contours=[LineString([(0,0),(5000,0)]),LineString([(0,200),(5000,200)]),LineString([(0,0),(0,200)]),LineString([(5000,-500),(5000,700)])]
        claimed=unary_union([shape(q['geometry'])for q in fills])
        unbounded=monolith_from_concrete_hatch(fills,claimed,hatch,contours,1,self.HATCH_MONOLITH)
        self.assertGreater(sum(shape(r['geometry']).difference(view).area for r in unbounded),1e5,'without the frame the part beyond it is taken')
        self.assertEqual(monolith_from_concrete_hatch(fills,claimed,hatch,contours,1,self.HATCH_MONOLITH,view),[])
        # A wall inside the frame whose fill is missing is still found, and cut by the frame where it crosses it.
        gap=[q for q in fills if q['source_path']!=1]
        found=monolith_from_concrete_hatch(gap,unary_union([shape(q['geometry'])for q in gap]),hatch,contours,1,self.HATCH_MONOLITH,view)
        self.assertEqual(len(found),1);self.assertAlmostEqual(shape(found[0]['geometry']).area,3000*200,delta=1)

    def test_wall_drawn_by_concrete_hatch_between_thick_contours_becomes_monolith(self):
        from shapely.geometry import shape
        from shapely.ops import unary_union
        # Six ordinary monolith fills give the concrete hatch of the sheet (0.01 mm per mm2).
        concrete=[{'source_path':10+i,'geometry':mapping(box(5000+i*1000,5000,5400+i*1000,5400)),'concrete_hatch_density':.01}for i in range(6)]
        # A 200 mm wall of 3000 mm between thick contours: its grey fill is missing, only the concrete hatch is printed.
        wall=box(0,0,3000,200)
        contours=[LineString(c)for c in([(0,0),(3000,0)],[(0,200),(3000,200)],[(0,0),(0,200)],[(3000,0),(3000,200)])]
        strokes=[{'source_path':500,'part':k,'points':[(x,0),(x+200,200)]}for k,x in enumerate(range(0,2800,141))]
        def run(hatch=strokes,lines=contours,rule=self.HATCH_MONOLITH,fills=concrete,claimed=None):
            return monolith_from_concrete_hatch(fills,claimed or unary_union([shape(q['geometry'])for q in fills]),StrokeIndex(hatch)if hatch else None,lines,1,rule)
        rows=run()
        self.assertEqual(len(rows),1);self.assertAlmostEqual(shape(rows[0]['geometry']).area,wall.area,delta=1)
        self.assertTrue(rows[0]['restored_from_concrete_hatch']);self.assertEqual(rows[0]['source_path'],500)
        # Part of the wall already taken by masonry stays masonry.
        taken=unary_union([*[shape(q['geometry'])for q in concrete],box(0,0,1000,200)])
        self.assertAlmostEqual(shape(run(claimed=taken)[0]['geometry']).area,2000*200,delta=1)
        # A sparse hatch (two strokes), a room-wide face, no concrete hatch, too few hatched fills, no rule: nothing.
        self.assertEqual(run(hatch=strokes[:2]),[])
        room=[LineString(c)for c in([(0,0),(3000,0)],[(0,3000),(3000,3000)],[(0,0),(0,3000)],[(3000,0),(3000,3000)])]
        self.assertEqual(run(lines=room),[])
        self.assertEqual(run(hatch=[]),[])
        self.assertEqual(run(fills=concrete[:4]),[])
        self.assertEqual(run(rule=None),[])
        # The hatch inside the monolith fills is not a reason to look for anything.
        inside=[{'source_path':600,'part':0,'points':[(5000,5000),(5400,5400)]}]
        self.assertEqual(run(hatch=inside),[])

    def test_grey_wall_face_pen_marks_a_half_tone_underlay_of_another_level(self):
        solid=(None,'[] 0','[ ] 0')
        for dashes in solid:self.assertTrue(halftone_face_stroke((.498,.498,.498),.51,dashes))
        self.assertTrue(halftone_face_stroke((.831,.831,.831),.28,None))
        # Black wall faces, a coloured line, a white mask edge, a thin furniture pen, a wide frame, a dashed axis, no stroke.
        for color,width,dashes in(((0,0,0),.51,None),((0,.5,.75),.51,None),((1,1,1),.51,None),((.831,.831,.831),.24,None),
                                  ((.498,.498,.498),1.4,None),((.498,.498,.498),.51,'[3 1] 0'),(None,.51,None)):
            self.assertFalse(halftone_face_stroke(color,width,dashes),(color,width,dashes))
        # A wall of the underlay: grey faces all round and a thin black grid axis along one long face give the thin-pen
        # index exactly half of the boundary; the grey pen on the boundary is what tells it from a wall of this level.
        region=box(0,0,2000,200)
        grey=StrokeIndex([{'source_path':i,'part':0,'points':[a,b]}for i,(a,b)in enumerate(zip(region.exterior.coords,list(region.exterior.coords)[1:]))])
        axis=StrokeIndex([{'source_path':9,'part':0,'points':[(-500,0),(2500,0)]},{'source_path':10,'part':0,'points':[(0,0),(0,200)]}])
        self.assertGreaterEqual(axis.support(region.boundary,.004)/region.length,.45)
        self.assertGreaterEqual(grey.support(region.boundary,.004)/region.length,self.THIN['max_halftone_boundary_fraction'])

    def test_thin_strokes_support_the_boundary_only_through_the_wider_index(self):
        region=box(0,0,200,2000)
        faces=[{'source_path':1,'part':0,'points':[(0,0),(0,2000)]},{'source_path':2,'part':0,'points':[(200,0),(200,2000)]}]
        ends=[{'source_path':3,'part':0,'points':[(0,0),(200,0)]},{'source_path':4,'part':0,'points':[(0,2000),(200,2000)]}]
        normal=StrokeIndex(ends);with_thin=StrokeIndex(ends+faces)
        self.assertLess(normal.support(region.boundary,.004)/region.length,.45)
        self.assertGreaterEqual(with_thin.support(region.boundary,.004)/region.length,.99)



class AnalyzeC112CoreTests(unittest.TestCase):
    def test_c112_core_with_crossed_hatch_is_the_core_and_not_insulation(self):
        """plan_layers.analyze on a synthetic sheet (10 mm per point): a 50 mm core with a crossed hatch and the six board
        interfaces of C112 is taken as insulation by the hatch alone; once the stack is found it is the core only."""
        import tempfile
        from unittest.mock import patch
        import pymupdf as fitz
        import pipeline,plan_layers
        with tempfile.TemporaryDirectory()as folder:
            doc=fitz.open();page=doc.new_page(width=400,height=300)
            for i in range(12):page.draw_rect(fitz.Rect(20+i*25,20,24+i*25,40),color=None,fill=(.753,)*3)
            page.draw_rect(fitz.Rect(100,150,300,155),color=None,fill=(1,1,1))
            for y in(147.5,148.75,150,155,156.25,157.5):page.draw_line((100,y),(300,y),color=(0,0,0),width=.1)
            for x in range(102,296,4):
                page.draw_line((x,150),(x+5,155),color=(.408,)*3,width=.1);page.draw_line((x+5,150),(x,155),color=(.408,)*3,width=.1)
            path=Path(folder)/'sheet.pdf';doc.save(path);doc.close()
            context={'pdf_page':1,'printed_sheet':'1','crop_pdf_display_pt':[0,0,400,300],'plan_title':'synthetic',
                     'calibration':{'mm_per_pdf_point':10.0,'status':'dimension_checks_passed'},'cladding_reference_color':[.9,.9,.9]}
            with patch.object(pipeline,'source',lambda:path):
                data=plan_layers.analyze(False,view_context=context,window_bays=[],persist=False)
        self.assertEqual(len(data['compound_stacks']),1)
        core=data['compound_stacks'][0]['source_fill']
        self.assertNotIn(core,{row['source_path']for row in data['insulation']})
        self.assertNotIn(core,{row['source_path']for row in data['masonry']})

if __name__=='__main__':unittest.main()
