import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,Polygon,mapping
from shapely.ops import unary_union
from shapely.affinity import rotate,translate,scale as affine
from black_hatched_underlays import detect as walls
from door_detector import Element,detect
from gate_detector import detect as gates


class ParkingConventionTests(unittest.TestCase):
    def test_white_wall_underlays_are_required_and_floor_hatches_cannot_create_walls(self):
        fills=[];strokes=[]
        for i in range(4):
            x=i*1000;g=box(x,0,x+250,3000);fills.append({'source_path':i,'geometry':mapping(g)})
            strokes.append({'source_path':100+i,'part':0,'points':list(g.exterior.coords),'closed':True})
            for j in range(15):
                extension=0 if i<3 else 30
                strokes.append({'source_path':1000+i*100+j,'part':0,'points':[(x-extension,100+j*170-extension),(x+250+extension,350+j*170+extension)],'closed':False})
        found,_=walls(fills,strokes,1,Polygon())
        self.assertEqual({q['source_path']for q in found},{0,1,2})
        self.assertTrue(all(q['nominal_width_mm']is None for q in found))
        self.assertEqual(walls([],strokes,1,Polygon())[0],[])

    def test_storage_leaf_can_have_source_frame_clearance_but_needs_two_hosts(self):
        r=800;arc=Element(1,0,[(r*math.cos(i*math.pi/40),r*math.sin(i*math.pi/40))for i in range(21)],False)
        leaf=Element(2,0,[(45,0),(800,0)],False)
        host=unary_union([box(-40,-40,-10,40),box(-40,810,40,850)])
        result=detect([arc,leaf],linear_leaf_hosts=host)[0]
        self.assertEqual(result['leaf_source'],[2,0]);self.assertIsNone(result['leaf_geometry']['thickness_mm'])
        self.assertEqual(result['leaf_geometry']['template_id'],'door-linear-frame-clearance-v1')
        self.assertIsNone(detect([arc,leaf],linear_leaf_hosts=Polygon())[0]['leaf_source'])

    def test_door_gap_in_continuous_white_wipeout_is_not_wall_material(self):
        fills=[];strokes=[]
        for i in range(3):
            x=i*1000;g=box(x,0,x+250,3000);fills.append({'source_path':i,'geometry':mapping(g)})
            for start,end in((0,1000),(1800,3000)):
                outline=box(x,start,x+250,end)
                strokes.append({'source_path':100+i*10+start,'part':0,'points':list(outline.exterior.coords),'closed':True})
                for y in range(start+30,end-250,120):
                    strokes.append({'source_path':1000+i*100+y,'part':0,'points':[(x,y),(x+250,y+250)],'closed':False})
        found,_=walls(fills,strokes,1,Polygon())
        self.assertEqual(len(found),3)
        for row in found:
            g=__import__('shapely.geometry',fromlist=['shape']).shape(row['geometry'])
            x=row['source_path']*1000
            self.assertEqual(g.intersection(box(x,1000,x+250,1800)).area,0)
            self.assertAlmostEqual(g.area,250*2200)

    def test_paired_gate_keeps_closed_and_single_line_leaves_under_rotation_and_mirror(self):
        for angle,mirror in((0,1),(37,-1),(112,1)):
            tr=lambda g:translate(rotate(affine(g,xfact=mirror,yfact=1,origin=(0,0)),angle,origin=(0,0)),10000,12000)
            def tx(pt):
                from shapely.geometry import Point
                return tuple(tr(Point(pt)).coords[0])
            r=2400
            first=Element(1,0,[tx((r*math.cos(i*math.pi/40),r*math.sin(i*math.pi/40)))for i in range(21)],False)
            last=Element(2,0,[tx((4800-r*math.cos(i*math.pi/40),r*math.sin(i*math.pi/40)))for i in range(21)],False)
            leaves=[Element(3,0,[tx((0,0)),tx((0,r))],False),Element(4,0,[tx(p)for p in[(4780,0),(4820,0),(4820,r),(4780,r),(4780,0)]],True)]
            host=unary_union([tr(box(-100,-100,-10,100)),tr(box(4810,-100,4900,100))])
            found,groups=gates([first,last,*leaves],host)
            self.assertEqual(len(found),2);self.assertEqual(len(groups),1)
            self.assertEqual(groups[0]['kind'],'double_leaf')
            self.assertEqual(gates([first,last],host),([],[]))
            self.assertEqual(gates([first,last,*leaves],Polygon()),([],[]))


if __name__=='__main__':unittest.main()
