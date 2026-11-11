import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shapely.geometry import box,shape
from hatched_face_strips import detect,RULES

BLACK=(0,0,0)


def stroke(points,sid,color=BLACK,dashes=None):
    return {'source_path':sid,'part':0,'points':[tuple(q)for q in points],'color':color,'dashes':dashes}


def tilted_wall(angle,width=250,length=3000,step=150,count=None,reach=True):
    """Two long faces at the given angle and 45-degree (to the sheet) strokes between them; ends are open."""
    a=math.radians(angle);u=(math.cos(a),math.sin(a));n=(-u[1],u[0])
    face=lambda offset:stroke([(offset*n[0],offset*n[1]),(length*u[0]+offset*n[0],length*u[1]+offset*n[1])],1+(offset>0))
    d=(math.sqrt(.5),math.sqrt(.5));t=width/(d[0]*n[0]+d[1]*n[1])
    rows=[face(0),face(width)];k=count or int((length-1800)//step)
    for i in range(k):
        start=(u[0]*(900+i*step),u[1]*(900+i*step));end=(start[0]+d[0]*t,start[1]+d[1]*t)
        rows.append(stroke([start,end if reach else (start[0]+d[0]*t*.4,start[1]+d[1]*t*.4)],10+i))
    return rows


class HatchedFaceStripsTests(unittest.TestCase):
    def test_tilted_wall_with_open_ends_is_one_strip(self):
        for angle in(18,63,153):
            rows=tilted_wall(angle);result,variant=detect(rows,1,box(0,0,0,0))
            self.assertEqual(len(result),1,angle)
            row=result[0];self.assertAlmostEqual(row['measured_short_side_mm'],250,delta=.5)
            self.assertAlmostEqual(row['strip_angle_deg'],angle,delta=.1)
            along=[x*math.cos(math.radians(angle))+y*math.sin(math.radians(angle))for r in rows[2:]for x,y in r['points']]
            self.assertAlmostEqual(row['strip_length_mm'],max(along)-min(along),delta=1)
            self.assertAlmostEqual(shape(row['geometry']).area,250*row['strip_length_mm'],delta=1)
            self.assertEqual(len(row['hatch_lines']),len(rows)-2)
            self.assertFalse(row['quantity_release_allowed']);self.assertEqual(variant['candidates'],1)

    def test_parallel_lines_without_hatching_give_nothing(self):
        result,_=detect(tilted_wall(18)[:2],1,box(0,0,0,0));self.assertEqual(result,[])

    def test_strokes_must_run_from_face_to_face(self):
        self.assertEqual(detect(tilted_wall(18,reach=False),1,box(0,0,0,0))[0],[])

    def test_too_few_strokes_or_wrong_width_give_nothing(self):
        self.assertEqual(detect(tilted_wall(18,count=2),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(tilted_wall(18,width=400),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(tilted_wall(18,width=40),1,box(0,0,0,0))[0],[])

    def test_sparse_hatching_is_not_a_wall(self):
        self.assertEqual(detect(tilted_wall(18,step=1500,length=9000),1,box(0,0,0,0))[0],[])

    def test_coloured_dashed_and_skipped_strokes_are_ignored(self):
        grey=[{**r,'color':(.668,.668,.668)}for r in tilted_wall(18)];self.assertEqual(detect(grey,1,box(0,0,0,0))[0],[])
        dashed=[{**r,'dashes':'[3] 0'}for r in tilted_wall(18)];self.assertEqual(detect(dashed,1,box(0,0,0,0))[0],[])
        rows=tilted_wall(18);skip={r['source_path']for r in rows};self.assertEqual(detect(rows,1,box(0,0,0,0),skip)[0],[])

    def test_excluded_material_is_removed_from_the_strip(self):
        rows=tilted_wall(18);full=shape(detect(rows,1,box(0,0,0,0))[0][0]['geometry'])
        self.assertEqual(detect(rows,1,full.buffer(10))[0],[])
        half=box(-1e4,-1e4,1e4,1e4).intersection(full.buffer(1)).intersection(box(-1e4,-1e4,full.centroid.x,1e4))
        result=detect(rows,1,half)[0];self.assertEqual(len(result),1)
        self.assertLess(shape(result[0]['geometry']).area,full.area*.7)

    def test_hatch_angle_is_a_template_parameter(self):
        rows=tilted_wall(18);self.assertEqual(len(detect(rows,1,box(0,0,0,0),rules={**RULES,'hatch_angle_deg':30})[0]),0)
        self.assertEqual(len(detect(rows,1,box(0,0,0,0),rules={**RULES,'hatch_angle_deg':45})[0]),1)

    def test_scale_converts_to_millimetres(self):
        rows=[{**r,'points':[(x/2,y/2)for x,y in r['points']]}for r in tilted_wall(18)]
        result,_=detect(rows,2,box(0,0,0,0));self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['measured_short_side_mm'],250,delta=.5)


if __name__=='__main__':unittest.main()
