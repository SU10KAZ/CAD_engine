import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
"""Shared-peer and native-cycle negatives, without plan images."""
import copy,json,math,unittest
from shared_native_review import detect,ink_proof,missing_stats
from short_native_review import Evidence
from shapely.geometry import box,shape,mapping,LineString

def fill(sid,g,color=1):return {'source_path':sid,'fill':[color]*3,'geometry':mapping(g)}
def line(sid,points):return {'source_path':sid,'part':0,'points':points,'closed':points[0]==points[-1],'width_pdf_pt':.1}

def shared_example():
    f=[fill(1,box(0,0,100,200)),fill(2,box(100,0,200,1200))]
    s=[line(10,[(100,0),(0,0),(0,200),(100,200)]),
       line(20,[(100,200),(100,1200),(200,1200),(200,0),(100,0)]),
       line(11,[(0,50),(100,150)])]
    s +=[line(30+j,[(100,y),(200,y+100)])for j,y in enumerate((100,500,900))]
    return f,s

def cycle_example():
    f=[fill(1,box(0,0,100,120)),fill(2,box(-100,-200,200,0),.753)]
    s=[line(10,[(0,0),(100,0),(100,120)]),line(11,[(100,120),(0,120)]),
       line(12,[(0,120),(0,0)]),line(13,[(0,10),(100,110)])]
    return f,s

def has(rows,sid=1):return any(q['source_path']==sid for q in rows)

class SharedNegatives(unittest.TestCase):
    def test_positive_shared_peer_is_exact_native(self):
        f,s=shared_example();before=copy.deepcopy((f,s));rows,d=detect(f,s,1)
        self.assertTrue(has(rows));q=next(q for q in rows if q['source_path']==1)
        self.assertEqual(shape(q['geometry']).symmetric_difference(shape(f[0]['geometry'])).area,0)
        self.assertEqual((f,s),before)
        self.assertEqual(q['proofs'][0]['peer_source_path'],2)
        self.assertGreater(q['proofs'][0]['newly_supported_candidate_boundary_mm'],100)
        self.assertFalse(q['quantity_release_allowed']);self.assertIsNone(q['material'])

    def test_shared_peer_absent(self):
        f,s=shared_example();self.assertFalse(has(detect(f[:1],s,1)[0]))

    def test_shared_peer_unconfirmed_no_own_hatch(self):
        f,s=shared_example();self.assertFalse(has(detect(f,s[:3],1)[0]))

    def test_gap_between_source_fills(self):
        f,s=shared_example();f[1]=fill(2,box(100.1,0,200.1,1200))
        for q in s:
            if q['source_path']>=20:q['points']=[(x+.1,y)for x,y in q['points']]
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_only_point_touch(self):
        f,s=shared_example();f[1]=fill(2,box(100,200,200,1400))
        for q in s:
            if q['source_path']>=20:q['points']=[(x,y+200)for x,y in q['points']]
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_different_native_hatch_family(self):
        f,s=shared_example()
        for q in s:
            if q['source_path']>=30:q['points']=[(x,2*q['points'][0][1]+100-y)for x,y in q['points']]
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_peer_missing_external_cap_removed_to_fixed_point(self):
        f,s=shared_example();s[1]=line(20,[(100,200),(100,1200)])
        rows,d=detect(f,s,1);self.assertFalse(has(rows))
        self.assertTrue(d['native_network']['removed_unsupported_nodes'])

    def test_same_hatch_part_not_independent_peer_confirmation(self):
        f,s=shared_example()
        for q in s:
            if q['source_path']>=30:q['source_path']=30
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_door_curve_veto(self):
        f,s=shared_example();s.append(line(100,[(-150+250*math.cos(t),100+250*math.sin(t))for t in (-.35,-.2,0,.2,.35)]))
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_explicit_lift_domain_veto(self):
        f,s=shared_example();f.append(fill(100,box(-1000,-1000,1000,1000)))
        spans=[{'text':'Лф-8','bbox':[10,10,20,20]}]
        self.assertFalse(has(detect(f,s,1,spans)[0]))

    def test_crossed_insulation_veto(self):
        f,s=shared_example();s +=[line(100+j,[(0,y+100),(100,y)])for j,y in enumerate((40,50,60))]
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_broad_floor_mask_not_peer(self):
        f,s=shared_example();f[1]=fill(2,box(100,0,2000,1200))
        self.assertFalse(has(detect(f,s,1)[0]))

    def test_dense_diagonal_hatch_is_not_independent_boundary_ink(self):
        g=box(0,0,100,200);strokes=[]
        for j,k in enumerate(range(-200,101,10)):
            cut=LineString([(-100,-100-k),(300,300-k)]).intersection(g)
            if cut.geom_type=='LineString'and cut.length>0:
                row=line(300+j,list(cut.coords));row['width_pdf_pt']=28;strokes.append(row)
        ev=Evidence(strokes,1);support,refs=ink_proof(g.boundary,ev)
        self.assertLess(missing_stats(g.boundary,support,1)[1],.01)

    def test_actual_three_part_cycle_with_gray_host(self):
        f,s=cycle_example();rows,d=detect(f,s,1)
        self.assertTrue(has(rows));q=next(q for q in rows if q['source_path']==1)
        self.assertEqual(q['proofs'][0]['cycle']['kind'],'exact_closed_cycle_of_independent_native_parts')
        self.assertEqual(shape(q['geometry']).symmetric_difference(shape(f[0]['geometry'])).area,0)

    def test_cycle_missing_real_cap(self):
        f,s=cycle_example();s.pop(1);self.assertFalse(has(detect(f,s,1)[0]))

    def test_cycle_without_gray_host(self):
        f,s=cycle_example();self.assertFalse(has(detect(f[:1],s,1)[0]))

    def test_cycle_host_gap_not_bridged(self):
        f,s=cycle_example();f[1]=fill(2,box(-100,-200,200,-.1),.753)
        self.assertFalse(has(detect(f,s,1)[0]))


if __name__=="__main__":unittest.main()
