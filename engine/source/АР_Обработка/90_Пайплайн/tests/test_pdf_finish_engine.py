import sys
import math
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import Polygon,LineString,shape,mapping
from shapely.ops import unary_union
from plan_layers import StrokeIndex
from pdf_finish_engine import PDFContext,detect_stacks,recognize


def stroke(id,points,closed=False):
    return {'source_path':id,'part':0,'points':points,'closed':closed}


def transform(points,angle=0,mirror=1,scale=1):
    a=math.radians(angle)
    return [((mirror*x*math.cos(a)-y*math.sin(a)+12000)/scale,
             (mirror*x*math.sin(a)+y*math.cos(a)-9000)/scale)for x,y in points]


class PDFFinishTests(unittest.TestCase):
    def test_fragmented_compound_stack_survives_rotation_mirror_and_pdf_scale(self):
        for angle,mirror,scale in[(0,1,1),(37,-1,70.5),(91,1,35.3),(173,-1,2)]:
            tr=lambda pts:transform(pts,angle,mirror,scale)
            fills=[{'source_path':9001,'geometry':mapping(Polygon(tr([(0,0),(2000,0),(2000,50),(0,50)])))}]
            lines=[]
            for i,y in enumerate((-25,-12.5,0,50,62.5,75)):
                lines.extend([stroke(10+i*2,tr([(0,y),(1000,y)])),stroke(11+i*2,tr([(1000,y),(2000,y)]))])
            hatch=StrokeIndex([stroke(90,tr([(100,0),(150,50)])),stroke(91,tr([(400,0),(450,50)]))])
            found,keys=detect_stacks(fills,hatch,PDFContext(lines,[],scale),scale)
            self.assertEqual(len(found),1,(angle,mirror,scale))
            self.assertEqual([b['role']for b in found[0]['bands']],['board','board','frame_zone','board','board'])
            self.assertIsNone(found[0]['infill_material'])
            self.assertEqual(len(keys),12)
            bands=[shape(b['geometry'])for b in found[0]['bands']]
            self.assertAlmostEqual(sum(b.area for b in bands),unary_union(bands).area,places=5)

    def test_missing_board_interface_does_not_turn_a_50mm_band_into_c112(self):
        fills=[{'source_path':301,'geometry':mapping(Polygon([(0,0),(2000,0),(2000,50),(0,50)]))}]
        lines=[stroke(i,[(0,y),(2000,y)])for i,y in enumerate((-25,0,50,62.5,75))]
        hatch=StrokeIndex([stroke(90,[(100,0),(150,50)]),stroke(91,[(400,0),(450,50)])])
        self.assertEqual(detect_stacks(fills,hatch,PDFContext(lines,[],1),1)[0],[])

    def test_c112_core_split_at_a_corner_is_stacked_where_all_six_interfaces_are_drawn(self):
        # A white 50 mm core of 1030 mm: at the corner of an L stack the three outer interfaces stop 75 mm short.
        for angle,mirror,scale in[(0,1,1),(37,-1,70.5),(91,1,35.3)]:
            tr=lambda pts:transform(pts,angle,mirror,scale)
            fills=[{'source_path':9002,'geometry':mapping(Polygon(tr([(0,0),(1030,0),(1030,50),(0,50)])))}]
            lines=[stroke(20+i,tr([(0,y),(955 if y<0 else 1030,y)]))for i,y in enumerate((-25,-12.5,0,50,62.5,75))]
            hatch=StrokeIndex([stroke(90+x,tr([(x,0),(x+50,50)]))for x in range(100,1000,150)])
            found,keys=detect_stacks(fills,hatch,PDFContext(lines,[],scale),scale)
            self.assertEqual([round(q['length_mm'])for q in found],[955],(angle,mirror,scale))
            span=found[0]['core_span_mm'];self.assertAlmostEqual(span[1]-span[0],955,delta=.5);self.assertAlmostEqual(found[0]['core_length_mm'],1030,delta=.5)
            zone=next(shape(b['geometry'])for b in found[0]['bands']if b['role']=='frame_zone')
            self.assertAlmostEqual(zone.area*scale*scale,50*955,delta=1)

    def test_core_with_c112_on_a_small_part_keeps_its_former_classification(self):
        # A core of 2475 mm through a door of 810 mm (970 + 695 mm of boards, 0.67 of the core): not a C112 fill.
        fills=[{'source_path':9002,'geometry':mapping(Polygon([(0,0),(2475,0),(2475,50),(0,50)]))}]
        lines=[stroke(20+i*3+k,[(a,y),(b,y)])for i,y in enumerate((-25,-12.5,0,50,62.5,75))for k,(a,b)in enumerate(((0,970),(1780,2475)))]
        hatch=StrokeIndex([stroke(90+x,[(x,0),(x+50,50)])for x in range(100,2400,150)])
        self.assertEqual(detect_stacks(fills,hatch,PDFContext(lines,[],1),1),([],set()))

    def test_one_fill_with_two_cores_on_both_sides_of_a_door_gives_two_stacks(self):
        # One source path, two subpaths: cores of 965 and 700 mm, a door of 810 mm between them.
        for angle,mirror in[(0,1),(91,-1)]:
            tr=lambda pts:transform(pts,angle,mirror)
            cores=[Polygon(tr([(0,0),(965,0),(965,50),(0,50)])),Polygon(tr([(1775,0),(2475,0),(2475,50),(1775,50)]))]
            fills=[{'source_path':9004,'geometry':mapping(unary_union(cores))}]
            lines=[stroke(20+i*2+k,tr([(a,y),(b,y)]))for i,y in enumerate((-25,-12.5,0,50,62.5,75))for k,(a,b)in enumerate(((0,965),(1775,2475)))]
            hatch=StrokeIndex([stroke(90+x,tr([(x,0),(x+50,50)]))for x in range(100,2400,150)])
            found,keys=detect_stacks(fills,hatch,PDFContext(lines,[],1),1)
            self.assertEqual(sorted(round(q['length_mm'])for q in found),[700,965],(angle,mirror))
            self.assertEqual(sorted(q['source_fill_part']for q in found),[0,1])
            self.assertEqual(len(keys),12)
            # A fill whose other part is not a core (a masonry underlay of 200 mm) is not taken as C112 at all.
            mixed=[{'source_path':9005,'geometry':mapping(unary_union([cores[0],Polygon(tr([(1775,-75),(2475,-75),(2475,125),(1775,125)]))]))}]
            self.assertEqual(detect_stacks(mixed,hatch,PDFContext(lines,[],1),1),([],set()))

    def test_split_core_keeps_only_runs_of_minimum_length_and_complete_interfaces(self):
        fills=[{'source_path':9003,'geometry':mapping(Polygon([(0,0),(2475,0),(2475,50),(0,50)]))}]
        hatch=StrokeIndex([stroke(90,[(x,0),(x+50,50)])for x in range(100,2400,150)])
        # The run behind the door is 400 mm: shorter than a C112 stack may be.
        lines=[stroke(30+i,[(0,y),(1500,y)])for i,y in enumerate((-25,-12.5,0,50,62.5,75))]+\
              [stroke(40+i,[(2075,y),(2475,y)])for i,y in enumerate((-25,-12.5,0,50,62.5,75))]
        # 1500 + nothing of 2475 mm is 0.61 of the core: the fill is not a C112 fill.
        self.assertEqual(detect_stacks(fills,hatch,PDFContext(lines,[],1),1)[0],[])
        # One board interface missing over the last 200 mm: the stack is where all six are drawn (0.92 of the core).
        lines=[stroke(50+i,[(0,y),(2475,y)])for i,y in enumerate((-25,-12.5,0,50,62.5))]+[stroke(60,[(0,75),(2275,75)])]
        self.assertEqual([round(q['length_mm'])for q in detect_stacks(fills,hatch,PDFContext(lines,[],1),1)[0]],[2275])
        # Over 1200 mm only (0.48 of the core): not C112, the fill stays what it was.
        lines=lines[:5]+[stroke(60,[(0,75),(1200,75)])]
        self.assertEqual(detect_stacks(fills,hatch,PDFContext(lines,[],1),1)[0],[])
        # Small gaps of path fragmentation (four of 40 mm on one interface) do not split a run and count as drawn there.
        broken=[stroke(61+k,[(a,75),(b,75)])for k,(a,b)in enumerate(((0,400),(440,900),(940,1400),(1440,1800),(1840,2275)))]
        self.assertEqual([round(q['length_mm'])for q in detect_stacks(fills,hatch,PDFContext(lines[:5]+broken,[],1),1)[0]],[2275])
        # A 50 mm band that never has six interfaces stays outside C112, as before.
        lines=[stroke(70+i,[(0,y),(2475,y)])for i,y in enumerate((-25,0,50,62.5,75))]
        self.assertEqual(detect_stacks(fills,hatch,PDFContext(lines,[],1),1)[0],[])

    def test_finish_requires_source_junctions_and_never_overlaps_host(self):
        for angle,mirror in[(0,1),(37,-1),(173,1)]:
            tr=lambda pts:transform(pts,angle,mirror)
            host=Polygon(tr([(0,0),(1000,0),(1000,100),(0,100)]))
            row=stroke(10,tr([(0,-20),(1000,-20)]));row['gap_mm']=20
            lines=[row,stroke(11,tr([(0,-20),(0,0)])),stroke(12,tr([(1000,-20),(1000,0)]))]
            found=recognize([],StrokeIndex([]),lines,host,[row],[],1)
            self.assertEqual(found['counts'],{'plaster_20':1})
            self.assertAlmostEqual(shape(found['plaster'][0]['geometry']).intersection(host).area,0)
            rejected=recognize([],StrokeIndex([]),[row],host,[row],[],1)
            self.assertEqual(rejected['counts'],{'unresolved':1})

    def test_room_identifier_frame_is_not_a_finish(self):
        frame=stroke(10,[(0,0),(1000,0),(1000,600),(0,600),(0,0)],True)
        context=PDFContext([frame],[{'text':'1-2/3','bbox':[400,200,600,400]}],1)
        self.assertIn((10,0),context.tag_keys)
        self.assertNotIn((10,0),PDFContext([frame],[{'text':'Без отделки','bbox':[400,200,600,400]}],1).tag_keys)

    def test_manual_dash_sequence_is_detected_after_rotation(self):
        intervals=[(0,3000),(3400,3500),(3900,6900),(7300,7400),(7800,10800)]
        for angle,mirror in[(0,1),(37,-1),(91,1)]:
            lines=[stroke(i+10,transform([(a,0),(b,0)],angle,mirror))for i,(a,b)in enumerate(intervals)]
            context=PDFContext(lines,[],1)
            self.assertIsNotNone(context.axis_dash((12,0)))
            self.assertIsNone(PDFContext([lines[2]],[],1).axis_dash((12,0)))

    def test_lift_exclusion_requires_both_label_and_paired_profile(self):
        lines=[stroke(1,[(0,0),(1700,0)]),stroke(2,[(0,20),(1700,20)])]
        label={'text':'Лф-1.2','bbox':[600,300,1100,600]}
        self.assertIsNotNone(PDFContext(lines,[label],1).lift_profile((1,0)))
        self.assertIsNone(PDFContext(lines,[],1).lift_profile((1,0)))
        self.assertIsNone(PDFContext(lines[:1],[label],1).lift_profile((1,0)))
        host=Polygon([(0,20),(1700,20),(1700,100),(0,100)])
        self.assertIsNone(PDFContext(lines,[label],1).lift_profile((1,0),host))

    def test_finish_can_terminate_at_a_recognized_pdf_door_opening(self):
        row=stroke(10,[(0,-20),(1000,-20)]);row['gap_mm']=20
        lines=[row,stroke(11,[(0,-20),(0,0)])]
        host=Polygon([(0,0),(1000,0),(1000,100),(0,100)])
        self.assertEqual(recognize([],StrokeIndex([]),lines,host,[row],[],1)['counts'],{'unresolved':1})
        result=recognize([],StrokeIndex([]),lines,host,[row],[],1,
                         door_hinges=[{'point_mm':[1100,0],'door_id':'test-door','arc_source':[99,0]}])
        self.assertEqual(result['counts'],{'plaster_20':1})


if __name__=='__main__':unittest.main()
