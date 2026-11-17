import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,LineString,Polygon,mapping,shape
from shapely.ops import unary_union
from shapely.affinity import rotate
from shapely import get_parts
from connected_hatched_regions import detect,max_gap


def row(g,sid,width=0,color=(0,0,0)):
    return {'source_path':sid,'part':0,'points':list(g.coords),'width_pdf_pt':width,'color':color}


def texture(g,start=100):
    x0,y0,x1,y1=g.bounds;rows=[]
    for k in range(int((x0+y0-100)/150),int((x1+y1+100)/150)+1):
        line=LineString([(k*150-y0+100,y0-100),(k*150-y1-100,y1+100)])
        for cut in get_parts(line.intersection(g)):
            if cut.geom_type=='LineString'and cut.length>10:rows.append(row(cut,start+len(rows)))
    return rows


class ConnectedRegionsTests(unittest.TestCase):
    def test_parallel_boundary_ink_in_one_parent_is_not_wall_texture(self):
        pieces=[box(0,y,1000,y+100)for y in(0,1000,2000)]
        g=unary_union(pieces);ink=[]
        for i,piece in enumerate(pieces):
            x0,y0,x1,y1=piece.bounds
            ink.extend([row(LineString(piece.exterior.coords),10+i),
                        row(LineString([(x0,y0),(x1,y0)]),100+i),
                        row(LineString([(x0,y1),(x1,y1)]),200+i)])
        self.assertEqual(detect([{'source_path':9,'geometry':mapping(g)}],ink,1,Polygon())[0],[])

    def test_l_wall_keeps_every_native_vertex_at_arbitrary_orientation(self):
        original=unary_union([box(0,0,3000,200),box(0,0,200,3000)])
        for angle in(0,37,129):
            g=rotate(original,angle,origin=(0,0))
            ink=[row(LineString(g.exterior.coords),1),*[{**q,'points':list(rotate(LineString(q['points']),angle,origin=(0,0)).coords)}for q in texture(original)]]
            result,_=detect([{'source_path':9,'geometry':mapping(g)}],ink,1,Polygon())
            self.assertEqual(len(result),1)
            self.assertTrue(shape(result[0]['geometry']).normalize().equals_exact(g.normalize(),1e-9))
            self.assertFalse(result[0]['quantity_release_allowed'])

    def test_real_stroke_width_is_proof_only(self):
        g=box(0,0,3000,200);outline=LineString([(-10,-10),(3010,-10),(3010,210),(-10,210),(-10,-10)])
        result,_=detect([{'source_path':9,'geometry':mapping(g)}],[row(outline,1,24),*texture(g)],1,Polygon())
        self.assertEqual(len(result),1);self.assertTrue(shape(result[0]['geometry']).normalize().equals_exact(g.normalize(),1e-9))

    def test_mutual_native_joint_needs_hatching_on_both_sides(self):
        a=box(0,0,3000,200);b=box(3000,0,6000,200)
        outline=LineString([(0,200),(0,0),(6000,0),(6000,200),(0,200)])
        fills=[{'source_path':9+i,'geometry':mapping(g)}for i,g in enumerate((a,b))]
        result,_=detect(fills,[row(outline,1),*texture(a),*texture(b,500)],1,Polygon())
        self.assertEqual(len(result),2)
        result,_=detect(fills,[row(outline,1),*texture(a)],1,Polygon())
        self.assertEqual(result,[])

    def test_doorway_in_white_mask_stays_empty_even_with_a_closed_outline(self):
        g=box(0,0,8000,200);door=box(3500,0,4500,200)
        walls=g.difference(door)
        result,_=detect([{'source_path':9,'geometry':mapping(g)}],
            [row(LineString(g.exterior.coords),1),*texture(walls)],1,Polygon())
        self.assertEqual(result,[])
        fills=[{'source_path':9+i,'geometry':mapping(q)}for i,q in enumerate(get_parts(walls))]
        ink=[row(LineString(q.exterior.coords),10+i)for i,q in enumerate(get_parts(walls))]+texture(walls)
        result,_=detect(fills,ink,1,Polygon())
        self.assertEqual(unary_union([shape(q['geometry'])for q in result]).intersection(door).area,0)

    def test_floor_lift_car_and_sampled_curves_are_not_hatched_walls(self):
        for g in(box(0,0,5000,5000),box(0,0,2100,2100)):
            self.assertEqual(detect([{'source_path':9,'geometry':mapping(g)}],
                [row(LineString(g.exterior.coords),1),*texture(g)],1,Polygon())[0],[])
        g=box(0,0,3000,200);grey=[{**q,'color':(.668,.668,.668)}for q in texture(g)]
        self.assertEqual(detect([{'source_path':9,'geometry':mapping(g)}],
            [row(LineString(g.exterior.coords),1),*grey],1,Polygon())[0],[])
        arcs=[row(LineString([(x+50*math.cos(t/20),100+50*math.sin(t/20))for t in range(100)]),i+10)for i,x in enumerate(range(100,2900,150))]
        self.assertEqual(detect([{'source_path':9,'geometry':mapping(g)}],
            [row(LineString(g.exterior.coords),1),*arcs],1,Polygon())[0],[])

    def test_maximum_gap_is_joined_across_native_ring_vertices(self):
        g=box(0,0,1000,200);support=LineString([(100,0),(0,0),(0,200),(900,200)]).buffer(.01)
        gap,fraction=max_gap(g.boundary,support,1)
        self.assertGreater(gap,1199);self.assertLess(fraction,1)

    def test_explicit_lift_tag_excludes_unhatched_equipment_enclosure(self):
        from door_supported_partitions import detect as unhatched
        outer=box(0,0,1800,2600);inner=box(200,200,1600,2400)
        material=unary_union([box(-500,0,0,200),box(1800,2400,2300,2600)])
        ink=[row(LineString(outer.exterior.coords),1,.24),row(LineString(inner.exterior.coords),2,.24)]
        labels=[{'text':'Лф-13','bbox':[600,1000,1000,1200]}]
        result,proof=unhatched(ink,1,material,[],labels)
        self.assertEqual(result,[]);self.assertEqual(len(proof['excluded_equipment_enclosures']),1)


    def test_lift_tag_in_the_opening_of_a_u_shaped_cell_excludes_the_shaft_space(self):
        # The free space behind a lift car: a U of 200 mm around the car, open towards the doors; the tag is in the U.
        from door_supported_partitions import detect as unhatched
        cell=box(0,0,1800,2600).difference(box(200,200,1600,2700))
        material=unary_union([box(-500,0,0,200),box(1800,2400,2300,2600),box(-500,2400,0,2600)])
        ink=[row(LineString(cell.exterior.coords),1,.24)]
        found,_=unhatched(ink,1,material,[],[])
        self.assertEqual(len(found),1,'without the tag the U is taken as a partition (as before)')
        labels=[{'text':'Лф-44','bbox':[600,1000,1000,1200]}]
        result,proof=unhatched(ink,1,material,[],labels)
        self.assertEqual(result,[])
        self.assertEqual(proof['excluded_equipment_enclosures'][0]['reason'],'unhatched_open_enclosure_hull_contains_explicit_native_lift_mark')
        # A tag of another shaft beside a straight partition does not remove the partition.
        wall=box(0,0,3000,200);host=unary_union([box(-500,0,0,200),box(3000,0,3500,200)])
        far=[{'text':'Лф-45','bbox':[1000,600,1400,800]}]
        self.assertEqual(len(unhatched([row(LineString(wall.exterior.coords),3,.24)],1,host,[],far)[0]),1)
        # An L partition outside the corner of a shaft: the tag of that shaft is in its hull, but the L does not wrap it.
        corner=box(0,0,3000,200).union(box(2800,0,3000,3000))
        host=unary_union([box(-500,0,0,200),box(2800,3000,3000,3500)])
        inside=[{'text':'Лф-46','bbox':[2000,800,2400,1000]}]
        self.assertEqual(len(unhatched([row(LineString(corner.exterior.coords),4,.24)],1,host,[],inside)[0]),1)

if __name__=='__main__':unittest.main()
