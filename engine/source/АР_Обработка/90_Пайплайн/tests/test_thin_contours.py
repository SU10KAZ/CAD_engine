import sys
import time
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plan_layers import StrokeIndex,thin_contour_candidates
from shapely.geometry import LineString,box
from shapely.ops import unary_union

SCALE=10.0
# One wall: 120 x 30 pt (1200 x 300 mm); neighbours every 150 pt on both axes.
WALL_LENGTH,WALL_WIDTH,PITCH=120.0,30.0,150.0


def walls(columns,rows):
    return [box(PITCH*i,PITCH*j,PITCH*i+WALL_LENGTH,PITCH*j+WALL_WIDTH)for i in range(columns)for j in range(rows)]


def outside_strokes(columns,rows,gap_pt):
    """One source stroke parallel to the lower long face of every wall, gap_pt away from it."""
    return [{'points':[(PITCH*i,PITCH*j-gap_pt),(PITCH*i+WALL_LENGTH,PITCH*j-gap_pt)],'source_path':i*rows+j,'part':0}
            for i in range(columns)for j in range(rows)]


def reference(wall_region,items,scale):
    """The original definition: every candidate is tested against the whole shrunk wall region."""
    from verify_dwg import canonical_line
    import math
    from plan_layers import polygon_parts
    out=[];seen=set();edges=[]
    for region in polygon_parts(wall_region):
        for ring in [region.exterior,*region.interiors]:
            pts=list(ring.coords)
            for a,b in zip(pts,pts[1:]):
                if math.dist(a,b)*scale<400:continue
                if abs(a[0]-b[0])*scale<.2 or abs(a[1]-b[1])*scale<.2:edges.append((a,b))
    for a,b in edges:
        axis=0 if abs(a[0]-b[0])>=abs(a[1]-b[1])else 1;normal=1-axis
        lo,hi=sorted((a[axis],b[axis]));face=(a[normal]+b[normal])/2
        for item in items:
            if not LineString([a,b]).buffer(41/scale).intersects(LineString(item['points'])):continue
            for first,second in zip(item['points'],item['points'][1:]):
                if abs(first[normal]-second[normal])*scale>.2:continue
                value=(first[normal]+second[normal])/2;gap=abs(value-face)*scale
                start,end=max(lo,min(first[axis],second[axis])),min(hi,max(first[axis],second[axis]))
                if not 4<=gap<=40 or(end-start)*scale<400:continue
                points=([(start,value),(end,value)]if axis==0 else[(value,start),(value,end)])
                line=LineString(points)
                if line.intersection(wall_region.buffer(-.0001)).length>line.length*.1:continue
                key=canonical_line([(x*scale,y*scale)for x,y in points])
                if key in seen:continue
                seen.add(key);out.append({'points':points,'gap_mm':gap,'source_path':item['source_path'],'part':item['part'],
                    'material':'unidentified','assign_as_plaster':False})
    return out


def keyed(rows):
    return sorted((row['source_path'],row['part'],tuple(map(tuple,row['points'])),round(row['gap_mm'],6))for row in rows)


class ThinContourTests(unittest.TestCase):
    def test_matches_whole_region_definition(self):
        parts=walls(4,3)
        # A stroke that runs inside the neighbouring wall is not a free contour; one at 60 mm is too far.
        extra=[{'points':[(150.0,-1.5+150.0*0),(270.0,-1.5)],'source_path':900,'part':0},
               {'points':[(0.0,PITCH-6.0),(120.0,PITCH-6.0)],'source_path':901,'part':0}]
        parts.append(box(0,PITCH-WALL_WIDTH+25.0,WALL_LENGTH,PITCH-WALL_WIDTH+25.0+3.0))
        region=unary_union(parts)
        items=outside_strokes(4,3,2.0)+extra
        found=thin_contour_candidates(region,StrokeIndex(items),SCALE)
        self.assertTrue(found)
        self.assertEqual(keyed(found),keyed(reference(region,items,SCALE)))

    def test_stroke_inside_wall_is_rejected_and_free_stroke_kept(self):
        region=unary_union(walls(1,1)+[box(0,-6.0,WALL_LENGTH,-1.0)])
        free={'points':[(0.0,-2.0),(WALL_LENGTH,-2.0)],'source_path':1,'part':0}
        found=thin_contour_candidates(region,StrokeIndex([free]),SCALE)
        # The neighbour strip covers the whole stroke, so nothing is left; without it the stroke is a candidate.
        self.assertEqual(found,[])
        found=thin_contour_candidates(unary_union(walls(1,1)),StrokeIndex([free]),SCALE)
        self.assertEqual([row['source_path']for row in found],[1])
        self.assertAlmostEqual(found[0]['gap_mm'],20.0)

    def test_large_plan_is_fast(self):
        columns=rows=48
        region=unary_union(walls(columns,rows))
        items=outside_strokes(columns,rows,2.0)
        started=time.monotonic()
        found=thin_contour_candidates(region,StrokeIndex(items),SCALE)
        elapsed=time.monotonic()-started
        self.assertEqual(len(found),columns*rows)
        # Testing every candidate against the whole region took minutes here.
        self.assertLess(elapsed,20.0)


if __name__=='__main__':
    unittest.main()
