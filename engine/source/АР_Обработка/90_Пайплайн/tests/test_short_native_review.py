import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import copy, gzip, json, math, sys, unittest, hashlib
from pathlib import Path
from short_native_review import detect
from shapely.geometry import box, mapping, shape
from shapely.affinity import scale as scale_shape, translate

def fill(sid,g,color=1):
    return {'source_path':sid,'fill':[color]*3,'geometry':mapping(g)}

def line(sid,pts,closed=False,part=0):
    return {'source_path':sid,'part':part,'points':pts,'closed':closed,'width_pdf_pt':.5}

def example():
    g=box(0,0,100,500)
    host=box(-50,-200,150,0)
    fills=[fill(1,g),fill(2,host,.753)]
    strokes=[line(10,list(g.exterior.coords),True),line(9,list(host.exterior.coords),True),
             line(11,[(0,100),(100,200)]),line(12,[(0,300),(100,400)])]
    return fills,strokes

class Synthetic(unittest.TestCase):
    def test_positive_geometry_is_exact_native_component(self):
        f,s=example();before=copy.deepcopy((f,s));r,d=detect(f,s,1)
        self.assertEqual(len(r),1)
        self.assertEqual(shape(r[0]['geometry']).symmetric_difference(shape(f[0]['geometry'])).area,0)
        self.assertEqual((f,s),before)
        self.assertIsNone(r[0]['material']);self.assertFalse(r[0]['quantity_release_allowed'])

    def test_unhatched_door_leaf_or_mask_is_not_material(self):
        f,s=example();self.assertEqual(detect(f,s[:1],1)[0],[])

    def test_no_independent_host_is_rejected(self):
        f,s=example();self.assertEqual(detect(f[:1],s,1)[0],[])

    def test_gray_fill_without_its_independent_closed_ink_outline_is_rejected(self):
        f,s=example();s.pop(1);self.assertEqual(detect(f,s,1)[0],[])

    def test_only_bbox_host_proximity_is_rejected(self):
        f,s=example();f[1]=fill(2,box(500,-200,600,0),.753)
        self.assertEqual(detect(f,s,1)[0],[])

    def test_missing_cap_is_not_completed(self):
        f,s=example();s[0]=line(10,[(0,0),(0,500),(100,500),(100,0)])
        self.assertEqual(detect(f,s,1)[0],[])

    def test_separate_edges_do_not_replace_an_explicit_native_closed_contour(self):
        f,s=example();pts=list(shape(f[0]['geometry']).exterior.coords)
        s=[line(100+j,[a,b])for j,(a,b)in enumerate(zip(pts,pts[1:]))]+s[1:]
        self.assertEqual(detect(f,s,1)[0],[])

    def test_larger_enclosing_contour_does_not_prove_target_outline(self):
        f,s=example();s[0]=line(10,list(box(-1,-1,101,501).exterior.coords),True)
        self.assertEqual(detect(f,s,1)[0],[])

    def test_doorway_gap_is_not_filled(self):
        f,s=example();s=[line(20,[(0,0),(0,90)]),line(21,[(0,410),(0,500)]),
                         line(22,[(100,0),(100,90)]),line(23,[(100,410),(100,500)]),
                         line(24,[(0,0),(100,0)]),line(25,[(0,500),(100,500)]),*s[1:]]
        self.assertEqual(detect(f,s,1)[0],[])

    def test_coincident_duplicates_are_not_two_independent_hatches(self):
        f,s=example();s[-1]=line(13,s[-2]['points'])
        self.assertEqual(detect(f,s,1)[0],[])

    def test_same_native_part_fragments_are_not_independent(self):
        f,s=example();s[-1]['source_path']=s[-2]['source_path']
        self.assertEqual(detect(f,s,1)[0],[])

    def test_sampled_arcs_are_not_independent_diagonals(self):
        f,s=example();s=s[:2]
        for j,y in enumerate((100,300)):
            s.append(line(30+j,[(50+50*math.cos(t),y+50*math.sin(t))for t in (0,.2,.4,.6,.8,1,1.2,1.4)]))
        self.assertEqual(detect(f,s,1)[0],[])

    def test_crossed_insulation_is_not_partition(self):
        f,s=example()
        for j,y in enumerate((90,100,110,290,300,310)):
            s.append(line(50+j,[(0,y+100),(100,y)]))
        self.assertEqual(detect(f,s,1)[0],[])

    def test_room_size_wipeout_is_rejected(self):
        f,s=example();f[0]=fill(1,box(0,0,1000,5000));s[0]=line(10,list(box(0,0,1000,5000).exterior.coords),True)
        self.assertEqual(detect(f,s,1)[0],[])

    def test_positive_scale_required(self):
        f,s=example()
        for v in (0,-1,float('nan')):
            with self.assertRaises(ValueError):detect(f,s,v)

    def test_translation_and_unit_scaling_do_not_change_source_selection(self):
        f,s=example()
        for q in f:q['geometry']=mapping(translate(scale_shape(shape(q['geometry']),xfact=.01,yfact=.01,origin=(0,0)),xoff=400,yoff=700))
        for q in s:
            q['points']=[(x*.01+400,y*.01+700)for x,y in q['points']]
            q['width_pdf_pt']*=.01
        r,d=detect(f,s,100);self.assertEqual([q['source_path']for q in r],[1])


if __name__=="__main__":unittest.main()
