import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from shapely.geometry import box,Polygon,mapping,shape
from shapely.affinity import rotate,scale as affine
from shapely.ops import unary_union
from source_hatched_cells_global import detect as cells
from door_supported_partitions import detect as partitions
from door_detector import Element,leaf_match,assembled_polyline_leaf


class ParkingCoverageTests(unittest.TestCase):
    def test_two_open_l_paths_require_an_actual_closed_leaf_boundary(self):
        arc={'center_mm':[0,0],'radius_mm':700,'endpoints_mm':[[700,0],[0,700]]}
        a=Element(1,0,[(0,-18),(700,-18),(700,18)],False)
        b=Element(2,0,[(700,18),(0,18),(0,-18)],False)
        found=assembled_polyline_leaf([a,b],arc)
        self.assertIsNotNone(found)
        self.assertFalse(found[2]['invented_closing_edges'])
        self.assertEqual({q.key for q in found[1]},{a.key,b.key})
        broken=Element(2,0,[(700,18),(0,18)],False)
        self.assertIsNone(assembled_polyline_leaf([a,broken],arc))

    def test_closed_leaf_axis_does_not_depend_on_endpoint_radius_sample(self):
        for angle,mirror in((0,1),(37,-1),(129,1)):
            def tx(pt):
                a=math.radians(angle);x,y=pt;x*=mirror
                return[x*math.cos(a)-y*math.sin(a),x*math.sin(a)+y*math.cos(a)]
            # A sampled circle endpoint has radius slightly below the median;
            # its axis must be normalized before measuring angular agreement.
            direction=np.array([math.cos(.008),math.sin(.008)])
            arc={'center_mm':tx((0,0)),'radius_mm':934,'endpoints_mm':[tx(direction*932.7),tx((0,934))]}
            polygon=box(-7,-4,933,34);pts=[tx(q)for q in polygon.exterior.coords]
            leaf=Element(1,0,pts,True);found=leaf_match(leaf,arc,source_axis_fallback=True)
            self.assertIsNotNone(found);self.assertAlmostEqual(found['thickness_mm'],38,places=5)
            unrelated=Element(2,0,[tx(q)for q in box(150,-4,1090,34).exterior.coords],True)
            self.assertIsNone(leaf_match(unrelated,arc,source_axis_fallback=True))

    def test_walls_inside_one_large_white_mask_keep_material_and_exclude_grey_car_ink(self):
        underlay={'source_path':1,'geometry':mapping(box(0,0,10000,10000))};strokes=[];hosts=[]
        for i in range(4):
            x=i*2000;wall=box(x,0,x+250,3000);color=(0,0,0)if i<3 else(.668,.668,.668)
            hosts.append(box(x,-500,x+250,0))
            strokes.append({'source_path':10+i,'part':0,'points':list(wall.exterior.coords),'closed':True,'color':color})
            for j in range(12):strokes.append({'source_path':100+i*100+j,'part':0,'points':[(x,100+j*200),(x+250,350+j*200)],'closed':False,'color':color})
        rows,_=cells([underlay],strokes,1,unary_union(hosts));g=unary_union([shape(q['geometry'])for q in rows])
        self.assertAlmostEqual(g.area,3*250*3000)
        self.assertEqual(g.intersection(box(6000,0,6250,3000)).area,0)
        self.assertTrue(all(q['parent_was_broad_wipeout']for q in rows))

    def test_two_structure_contacts_support_unhatched_wall_but_stair_flight_is_not_wall(self):
        wall=box(0,0,3000,125);host=unary_union([box(-500,0,0,125),box(3000,0,3500,125)])
        strokes=[{'source_path':1,'part':0,'points':list(wall.exterior.coords),'width_pdf_pt':.24}]
        rows,_=partitions(strokes,1,host,[]);self.assertEqual(len(rows),1)
        self.assertTrue(rows[0]['two_independent_structure_contacts'])
        stair=[{'source_path':10+i,'part':0,'points':list(box(0,i*250,1200,(i+1)*250).exterior.coords),'width_pdf_pt':.24}for i in range(12)]
        sides=unary_union([box(-250,0,0,3000),box(1200,0,1450,3000)])
        self.assertEqual(partitions(stair,1,sides,[])[0],[])
        self.assertEqual(partitions(strokes,1,Polygon(),[])[0],[])


if __name__=='__main__':unittest.main()
