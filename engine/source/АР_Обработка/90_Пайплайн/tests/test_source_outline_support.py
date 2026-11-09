import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import LineString,box,mapping,shape,Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from source_outline_support import coverage
from native_hatched_regions import detect

class SourceSupportTests(unittest.TestCase):
    def test_local_stroke_buffer_coverage_matches_global_union_at_crossings_and_caps(self):
        lines=[LineString([(0,0),(100,0)]),LineString([(50,-30),(50,50)]),LineString([(10,1),(90,1)])]
        boundary=box(0,0,100,30).boundary;tol=.2
        expected=boundary.intersection(unary_union(lines).buffer(tol)).length/boundary.length
        self.assertAlmostEqual(coverage(boundary,STRtree(lines),lines,tol,{}),expected,places=12)
    def test_native_material_keeps_a_source_door_gap_and_rejects_car_ink(self):
        g=unary_union([box(0,0,200,1000),box(0,1800,200,3000)])
        underlay={'source_path':1,'geometry':mapping(g)}
        outlines=[{'source_path':2,'part':i,'points':list(q.exterior.coords),'color':[0,0,0]}for i,q in enumerate(g.geoms)]
        hatches=[{'source_path':10+i,'part':0,'points':[(0,y),(200,y+200)],'color':[0,0,0]}for i,y in enumerate([100,350,600,1900,2150,2400,2650])]
        found,_=detect([underlay],outlines+hatches,1,Polygon())
        self.assertEqual(len(found),1);self.assertTrue(shape(found[0]['geometry']).equals(g))
        grey=[{**q,'color':[.668,.668,.668]}for q in hatches]
        self.assertEqual(detect([underlay],outlines+grey,1,Polygon())[0],[])

if __name__=='__main__':unittest.main()
