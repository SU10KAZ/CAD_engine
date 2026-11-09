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
