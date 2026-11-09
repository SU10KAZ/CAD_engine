import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from shapely.geometry import Polygon,box
from contour_walls import detect as detect_walls
from door_detector import Element,detect as detect_doors,group_openings
from shapely.ops import unary_union
from door_linear_leaf import LinearContext


class GraphicVariantTests(unittest.TestCase):
    def test_spatial_candidate_query_ignores_distant_sheet_geometry(self):
        local=Element(1,0,[(0,0),(800,0)],False)
        noise=[Element(1000+i,0,[(10000+i,20000),(10500+i,20000)],False)for i in range(1000)]
        context=LinearContext([local,*noise])
        self.assertEqual([q.key for q in context.radial((0,0),(800,0),5)],[(1,0)])

    def test_single_line_pair_keeps_both_leaves_after_first_source_is_assigned(self):
        first=Element(1,0,[(800*math.cos(i*math.pi/40),800*math.sin(i*math.pi/40))for i in range(21)],False)
        second=Element(3,0,[(1200-400*math.cos(i*math.pi/40),400*math.sin(i*math.pi/40))for i in range(21)],False)
        leaves=[Element(2,0,[(0,0),(0,800)],False),Element(4,0,[(1200,0),(1200,400)],False)]
        hosts=unary_union([box(-100,-100,-10,100),box(1210,-100,1300,100)])
        result=detect_doors([first,second,*leaves],linear_leaf_hosts=hosts)
        self.assertEqual(sum(q['leaf_source']is not None for q in result),2)
        self.assertEqual(len(group_openings(result)),1)

    def test_single_radial_leaf_needs_two_independent_host_contacts(self):
        radius=800
        arc=[(radius*math.cos(i*math.pi/40),radius*math.sin(i*math.pi/40))for i in range(21)]
        base=[Element(1,0,arc,False),Element(2,0,[(0,0),(800,0)],False)]
        self.assertIsNone(detect_doors(base,linear_leaf_hosts=Polygon())[0]['leaf_source'])
        jambs=[Element(3,0,[(-50,-80),(50,-80)],False),Element(4,0,[(-50,850),(50,850)],False)]
        for angle in (0,.73,math.pi/2):
            for mirror in (-1,1):
                def tx(pt):
                    x,y=pt;x*=mirror
                    return (1000+x*math.cos(angle)-y*math.sin(angle),-400+x*math.sin(angle)+y*math.cos(angle))
                transformed=[Element(e.source_path,0,[tx(q)for q in e.points],e.closed)for e in base+jambs]
                # Contacts are within the graphic frame offset; no thickness
                # or physical material is invented for the single leaf line.
                transformed[2]=Element(3,0,[tx((-50,-40)),tx((50,-40))],False)
                transformed[3]=Element(4,0,[tx((-50,840)),tx((50,840))],False)
                result=detect_doors(transformed,linear_leaf_hosts=Polygon())[0]
                self.assertEqual(result['leaf_source'],[2,0])
                self.assertIsNone(result['leaf_geometry']['thickness_mm'])

        boxes=[Element(10,0,[(-100,-60),(100,-60),(100,-40),(-100,-40),(-100,-60)],True),
               Element(11,0,[(-100,840),(100,840),(100,860),(-100,860),(-100,840)],True)]
        self.assertEqual(detect_doors(base+boxes,linear_leaf_hosts=Polygon())[0]['leaf_source'],[2,0])
        noisy=Element(2,0,[(0,2.2),(800,0)],False)
        self.assertEqual(detect_doors([base[0],noisy,*boxes],linear_leaf_hosts=Polygon())[0]['leaf_source'],[2,0])
        shifted=Element(2,0,[(0,8),(800,8)],False)
        self.assertIsNone(detect_doors([base[0],shifted,*boxes],linear_leaf_hosts=Polygon())[0]['leaf_source'])

    def test_closed_black_wall_keeps_source_boundary_and_rejects_unhatched_furniture(self):
        strokes=[]
        def line(sid,a,b):strokes.append({'source_path':sid,'part':0,'points':[a,b],'closed':False})
        for sid,(a,b)in enumerate(zip([(0,0),(1000,0),(1000,100),(0,100)],[(1000,0),(1000,100),(0,100),(0,0)])):
            line(sid,a,b)
        for i in range(12):line(20+i,(50+i*70,0),(100+i*70,50))
        # A second narrow rectangle without hatching is not a wall candidate.
        line(100,(0,300),(1000,300));line(101,(1000,300),(1000,400));line(102,(1000,400),(0,400));line(103,(0,400),(0,300))
        result,evidence=detect_walls(strokes,1,Polygon())
        self.assertEqual(len(result),1)
        self.assertEqual(len(result[0]['source_boundary_parts']),4)
        self.assertIsNone(result[0]['nominal_width_mm'])
        self.assertTrue(evidence['boundaries_are_source_ink'])
        self.assertEqual(detect_walls(strokes,1,box(0,0,1000,100))[0],[])


if __name__=='__main__':unittest.main()
