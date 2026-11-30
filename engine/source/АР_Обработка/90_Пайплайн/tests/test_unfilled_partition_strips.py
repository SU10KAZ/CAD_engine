import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shapely.geometry import Polygon,box,shape
from unfilled_partition_strips import detect,drop_closed_door_leaves,RULES

BLACK=(0,0,0);GREY=(.67,.67,.67)
SCALE=1.0  # fixtures are drawn in millimetres: one unit is one millimetre


def stroke(points,sid,color=BLACK,pen=.51,part=0):
    return {'source_path':sid,'part':part,'points':[tuple(q)for q in points],'color':color,'dashes':None,'width_pdf_pt':pen}


def ink(row):
    return {'points':row['points'],'color':row['color']}


def pair(x0,x1,y,width,sid,pen=.51,angle=0):
    """Two faces `width` apart, from x0 to x1, rotated by `angle` degrees about the origin."""
    a=math.radians(angle);cos,sin=math.cos(a),math.sin(a)
    turn=lambda x,yy:(x*cos-yy*sin,x*sin+yy*cos)
    return [stroke([turn(x0,y),turn(x1,y)],sid,pen=pen),stroke([turn(x0,y+width),turn(x1,y+width)],sid+1,pen=pen)]


def run(rows,extra_ink=(),fills=(),claimed=None,window_parts=()):
    return detect(rows,[ink(q)for q in(*rows,*extra_ink)],list(fills),SCALE,claimed if claimed is not None else Polygon(),window_parts)


WALL=box(-300,-2000,0,2000)  # a claimed wall the partition leans on


class UnfilledPartitionStrips(unittest.TestCase):
    def test_partition_touching_a_wall_is_masonry(self):
        rows,variant=run(pair(0,2000,0,80,1),claimed=WALL)
        self.assertEqual(len(rows),1)
        row=rows[0]
        self.assertEqual(row['nominal_width_mm'],80)
        self.assertAlmostEqual(row['measured_short_side_mm'],80,delta=.5)
        self.assertAlmostEqual(shape(row['geometry']).area,2000*80,delta=200)
        self.assertEqual(row['quantity_release_allowed'],False)
        self.assertEqual(variant['contact_ends'],{'material':1})
        self.assertAlmostEqual(variant['length_mm_by_thickness']['80'],2000,delta=1)

    def test_nominal_thicknesses(self):
        for width,nominal in((80,80),(100,100),(120,120),(65,None)):
            with self.subTest(width=width):
                rows,_=run(pair(0,2000,0,width,1),claimed=WALL)
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]['nominal_width_mm'],nominal)

    def test_free_standing_rectangle_is_not_a_wall(self):
        faces=pair(1000,1500,500,80,1)
        caps=[stroke([(1000,500),(1000,580)],3),stroke([(1500,500),(1500,580)],4)]
        rows,variant=run([*faces,*caps])
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'].get('no_contact'),1)

    def test_free_standing_long_pair_without_contact_is_rejected(self):
        rows,variant=run(pair(1000,3000,500,80,1))
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'].get('no_contact'),1)

    def test_short_strip_by_a_door_needs_one_end(self):
        self.assertEqual(len(run(pair(0,400,0,80,1),claimed=WALL)[0]),1)
        self.assertEqual(run(pair(1000,1400,0,80,1))[0],[])

    def test_chain_of_strips_leans_on_neighbour(self):
        """The second partition touches only the first, which touches the wall; black faces are not counted as contact here."""
        first=pair(0,2000,0,80,1)
        second=[stroke([(1000,80),(1000,2000)],10),stroke([(1080,80),(1080,2000)],11)]
        rules={**RULES,'contact_by_black_faces':False}
        rows,variant=detect([*first,*second],[ink(q)for q in(*first,*second)],[],SCALE,WALL,(),rules)
        self.assertEqual(len(rows),2)
        self.assertEqual(variant['contact_ends'],{'material':1,'strip':1})
        rows,_=detect(second,[ink(q)for q in second],[],SCALE,WALL,(),rules)
        self.assertEqual(rows,[])

    def test_perpendicular_black_face_is_contact(self):
        cross=[stroke([(0,-1500),(0,1500)],20)]
        rows,variant=run([*pair(0,2000,0,80,1),*cross])
        self.assertEqual(len(rows),1)
        self.assertEqual(variant['contact_ends'],{'black_face':1})

    def test_face_contact_can_be_switched_off(self):
        cross=[stroke([(0,-1500),(0,1500)],20)]
        rules={**RULES,'contact_by_black_faces':False}
        rows,_=detect([*pair(0,2000,0,80,1),*cross],[ink(q)for q in(*pair(0,2000,0,80,1),*cross)],[],SCALE,Polygon(),(),rules)
        self.assertEqual(rows,[])

    def test_diagonal_hatch_inside_is_another_detector(self):
        hatch=[stroke([(x,2),(x+76,78)],100+x,color=GREY,pen=.28)for x in range(100,1900,150)]
        rows,variant=run(pair(0,2000,0,80,1),extra_ink=hatch,claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'inner_hatch_ink':1})

    def test_window_with_inner_lines_and_grey_hatch_is_not_a_partition(self):
        inner=[stroke([(0,35),(2000,35)],30),stroke([(0,75),(2000,75)],31)]
        hatch=[stroke([(x,5),(x+100,105)],200+x,color=GREY,pen=.28)for x in range(100,1900,200)]
        rows,variant=run(pair(0,2000,0,110,1),extra_ink=[*inner,*hatch],claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'inner_black_ink':1})
        rows,_=run(pair(0,2000,0,110,1),extra_ink=hatch,claimed=WALL)
        self.assertEqual(rows,[])

    def test_grey_axis_in_the_middle_is_allowed(self):
        axis=[stroke([(-200,40),(2200,40)],40,color=GREY,pen=.24)]
        rows,_=run(pair(0,2000,0,80,1),extra_ink=axis,claimed=WALL)
        self.assertEqual(len(rows),1)

    def test_grey_line_off_centre_inside_is_rejected(self):
        line=[stroke([(300,12),(1500,12)],40,color=GREY,pen=.24)]
        rows,variant=run(pair(0,2000,0,80,1),extra_ink=line,claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'inner_parallel_ink':1})

    def test_grid_line_crossing_the_strip_is_ignored(self):
        grid=[stroke([(1000,-1500),(1000,1500)],50,color=GREY,pen=.24)]
        rows,_=run(pair(0,2000,0,80,1),extra_ink=grid,claimed=WALL)
        self.assertEqual(len(rows),1)

    def test_short_end_caps_do_not_matter(self):
        caps=[stroke([(1998,-5),(1998,85)],60),stroke([(2,-5),(2,85)],61)]
        rows,_=run(pair(0,2000,0,80,1),extra_ink=caps,claimed=WALL)
        self.assertEqual(len(rows),1)

    def test_pen_outside_the_wall_range_is_not_a_face(self):
        rows,variant=run(pair(0,2000,0,80,1,pen=.28),claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['face_lines'],0)
        rows,_=run([stroke([(0,0),(2000,0)],1,pen=.51),stroke([(0,80),(2000,80)],2,pen=.37)],claimed=WALL)
        self.assertEqual(rows,[])

    def test_two_pens_of_the_sheet_both_work(self):
        for pen in(.37,.51):
            with self.subTest(pen=pen):
                self.assertEqual(len(run(pair(0,2000,0,80,1,pen=pen),claimed=WALL)[0]),1)

    def test_grey_or_dashed_faces_are_not_faces(self):
        faces=pair(0,2000,0,80,1)
        faces[0]['color']=(.5,.5,.5)
        self.assertEqual(run(faces,claimed=WALL)[0],[])
        faces=pair(0,2000,0,80,1)
        faces[1]['dashes']='[3] 0'
        self.assertEqual(run(faces,claimed=WALL)[0],[])

    def test_thickness_outside_the_range(self):
        for width in(40,50,130,200):
            with self.subTest(width=width):
                self.assertEqual(run(pair(0,2000,0,width,1),claimed=WALL)[0],[])

    def test_overlap_shorter_than_minimum(self):
        self.assertEqual(run(pair(0,200,0,80,1),claimed=WALL)[0],[])

    def test_strip_on_claimed_material_is_not_added(self):
        wall=box(-300,-100,2300,200)
        rows,variant=run(pair(0,2000,0,80,1),claimed=wall)
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'overlaps_claimed':1})

    def test_only_unclaimed_part_is_kept(self):
        rows,_=run(pair(0,2000,0,80,1),claimed=WALL.union(box(1800,-100,2300,200)))
        self.assertEqual(len(rows),1)
        self.assertAlmostEqual(shape(rows[0]['geometry']).area,1800*80,delta=200)

    def test_filled_object_of_the_strip_shape_is_not_this_detector(self):
        rows,variant=run(pair(0,2000,0,80,1),fills=[box(0,0,2000,80)],claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'filled':1})

    def test_big_floor_fill_under_the_wall_does_not_cancel_it(self):
        rows,_=run(pair(0,2000,0,80,1),fills=[box(-5000,-5000,5000,5000)],claimed=WALL)
        self.assertEqual(len(rows),1)

    def test_window_profile_faces_are_skipped(self):
        rows,variant=run(pair(0,2000,0,80,1),claimed=WALL,window_parts=[(1,0),(2,0)])
        self.assertEqual(rows,[])
        self.assertEqual(variant['face_lines'],0)

    def test_tilted_partition(self):
        for angle in(30,90,135,179.9):
            with self.subTest(angle=angle):
                wall=box(-300,-300,300,300)
                rows,_=run(pair(0,2000,0,80,1,angle=angle),claimed=wall)
                self.assertEqual(len(rows),1)
                self.assertAlmostEqual(rows[0]['measured_short_side_mm'],80,delta=.5)
                self.assertAlmostEqual(rows[0]['strip_length_mm'],2000,delta=1)

    def test_pieces_of_a_face_are_merged(self):
        faces=[stroke([(0,0),(700,0)],1),stroke([(700,0),(2000,0)],2),stroke([(0,80),(1000,80)],3),stroke([(1000,80),(2000,80)],4)]
        rows,_=run(faces,claimed=WALL)
        self.assertEqual(len(rows),1)
        self.assertAlmostEqual(rows[0]['strip_length_mm'],2000,delta=1)

    def test_door_gap_gives_two_strips(self):
        faces=[*pair(0,1000,0,80,1),*pair(1900,3000,0,80,10)]
        rows,_=run(faces,claimed=WALL.union(box(3000,-2000,3300,2000)))
        self.assertEqual(len(rows),2)

    def test_black_cut_near_the_end_is_a_jamb(self):
        for at in(60,1940):
            with self.subTest(at=at):
                rows,_=run(pair(0,2000,0,80,1),extra_ink=[stroke([(at,-5),(at,85)],30)],claimed=WALL)
                self.assertEqual(len(rows),1)

    def test_black_cut_in_the_middle_is_a_third_face(self):
        rows,variant=run(pair(0,2000,0,80,1),extra_ink=[stroke([(1000,-5),(1000,85)],30)],claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'inner_black_ink':1})

    def test_long_black_line_across_the_end_zone_is_not_a_jamb(self):
        """A cut much longer than the strip is thick is a wall face crossing it, not a jamb."""
        rows,_=run(pair(0,2000,0,80,1),extra_ink=[stroke([(60,-500),(60,500)],30)],claimed=WALL)
        self.assertEqual(rows,[])

    def test_diagonal_black_line_near_the_end_is_not_a_jamb(self):
        rows,_=run(pair(0,2000,0,80,1),extra_ink=[stroke([(60,0),(100,80)],30)],claimed=WALL)
        self.assertEqual(rows,[])

    def test_closed_door_leaf_is_dropped_after_the_doors_are_known(self):
        rows,variant=run(pair(1000,2000,0,75,1),claimed=box(900,-2000,1000,2000))
        self.assertEqual(len(rows),1)
        door={'center_mm':[1000/SCALE,0],'endpoints_mm':[[2000/SCALE,0],[1000/SCALE,-1000/SCALE]],'radius_mm':1000}
        kept,dropped=drop_closed_door_leaves(rows,[door],SCALE,variant)
        self.assertEqual((kept,dropped),([],1))
        self.assertEqual(variant['rejected'],{'closed_door_leaf':1})
        self.assertEqual((variant['candidates'],variant['length_mm']),(0,0))

    def test_partition_along_a_door_is_kept(self):
        rows,variant=run(pair(1000,4000,0,75,1),claimed=box(900,-2000,1000,2000))
        door={'center_mm':[1000/SCALE,0],'endpoints_mm':[[2000/SCALE,0],[1000/SCALE,-1000/SCALE]],'radius_mm':1000}
        kept,dropped=drop_closed_door_leaves(rows,[door],SCALE,variant)
        self.assertEqual((len(kept),dropped),(1,0))
        self.assertEqual(drop_closed_door_leaves(rows,[],SCALE,variant)[1],0)

    def test_sheet_pen_outside_the_range_is_learned_from_the_material_faces(self):
        big=box(-300,-20000,0,20000)
        edge=[stroke([(0,-20000),(0,20000)],900,pen=.71),stroke([(-300,-20000),(-300,20000)],901,pen=.71)]
        faces=pair(0,2000,0,80,1,pen=.71)
        rows,variant=detect([*faces,*edge],[ink(q)for q in(*faces,*edge)],[],SCALE,big,())
        self.assertEqual(len(rows),1)
        self.assertEqual(variant['sheet_wall_pens_pt'],[.71])
        off={**RULES,'sheet_pen_statistics':False}
        self.assertEqual(detect([*faces,*edge],[ink(q)for q in(*faces,*edge)],[],SCALE,big,(),off)[0],[])
        # a small amount of material does not teach a pen
        rows,variant=run(faces,claimed=WALL)
        self.assertEqual((rows,variant['sheet_wall_pens_pt']),([],[]))

    def test_sheet_pen_needs_a_share_of_the_boundary(self):
        big=box(-300,-20000,0,20000)
        edge=[stroke([(0,-20000),(0,20000)],900,pen=.51),stroke([(-300,-20000),(-300,19000)],901,pen=.51),stroke([(-300,19000),(-300,20000)],902,pen=.9)]
        faces=pair(0,2000,0,80,1,pen=.9)
        rows,variant=detect([*faces,*edge],[ink(q)for q in(*faces,*edge)],[],SCALE,big,())
        self.assertEqual((rows,variant['sheet_wall_pens_pt']),([],[.51]))

    def test_gap_beside_a_wall_is_not_a_partition(self):
        """The second face of the strip is the edge of a claimed wall: a gap between a wall and a lining."""
        wall=box(-300,-2000,2300,0)
        rows,variant=run(pair(0,2000,0,80,1),claimed=wall.union(box(-300,-2000,0,2000)))
        self.assertEqual(rows,[])
        self.assertEqual(variant['rejected'],{'face_along_material':1})

    def test_partition_touching_a_wall_by_its_end_only_is_kept(self):
        rows,_=run(pair(0,2000,0,80,1),claimed=WALL)
        self.assertEqual(len(rows),1)


def pier(x0,x1,sid,y=0,width=80,pen=.51,cap_pen=None,near_cap=True,far_cap=True):
    """A rectangle drawn as separate lines: two faces and the caps at x0 and x1 (a pier beside a door jamb)."""
    cap_pen=pen if cap_pen is None else cap_pen
    rows=[stroke([(x0,y),(x1,y)],sid,pen=pen),stroke([(x0,y+width),(x1,y+width)],sid+1,pen=pen)]
    if near_cap:rows.append(stroke([(x0,y),(x0,y+width)],sid+2,pen=cap_pen))
    if far_cap:rows.append(stroke([(x1,y),(x1,y+width)],sid+3,pen=cap_pen))
    return rows


def short_rows(rows):
    return [q for q in rows if q['geometry_source']=='source_black_closed_short_rectangle_without_fill_or_hatch']


class ShortClosedStrips(unittest.TestCase):
    def test_closed_pier_leaning_on_a_wall_is_masonry(self):
        rows,variant=run(pier(0,115,1),claimed=WALL)
        self.assertEqual(len(short_rows(rows)),1)
        row=rows[0]
        self.assertEqual(row['nominal_width_mm'],80)
        self.assertAlmostEqual(row['strip_length_mm'],115,delta=.5)
        self.assertAlmostEqual(shape(row['geometry']).area,115*80,delta=100)
        self.assertEqual(sorted(q or ''for q in row['contact_ends']),['','material'])
        self.assertEqual(row['quantity_release_allowed'],False)
        self.assertEqual(variant['short_closed']['candidates'],1)
        self.assertAlmostEqual(variant['length_mm'],115,delta=.5)
        self.assertEqual(variant['face_pairs'],0)

    def test_pier_in_the_air_is_not_a_wall(self):
        rows,variant=run(pier(1000,1115,1))
        self.assertEqual(rows,[])
        self.assertEqual(variant['short_closed']['rejected'],{'no_contact':1})

    def test_unclosed_pier_is_rejected(self):
        """Three drawn sides: the far end has no cap and nothing to lean on."""
        rows,variant=run(pier(0,115,1,far_cap=False),claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['short_closed']['rejected'],{'no_contact':1})

    def test_cap_of_another_pen_does_not_close_the_pier(self):
        rows,_=run(pier(-300,-185,1,cap_pen=.28),claimed=WALL.union(box(0,-2000,300,2000)))
        self.assertEqual(rows,[])

    def test_hatched_pier_is_rejected(self):
        hatch=[stroke([(20,5),(60,75)],20,color=GREY,pen=.28),stroke([(50,5),(90,75)],21,color=GREY,pen=.28)]
        rows,variant=run(pier(0,115,1),extra_ink=hatch,claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['short_closed']['rejected'],{'inner_ink':1})

    def test_grid_axis_through_the_pier_is_allowed(self):
        axis=[stroke([(60,-1000),(60,1000)],30,color=GREY,pen=.28)]
        rows,_=run(pier(0,115,1),extra_ink=axis,claimed=WALL)
        self.assertEqual(len(short_rows(rows)),1)

    def test_filled_pier_is_rejected(self):
        rows,variant=run(pier(0,115,1),fills=[box(0,0,115,80)],claimed=WALL)
        self.assertEqual(rows,[])
        self.assertEqual(variant['short_closed']['rejected'],{'filled':1})

    def test_pier_over_claimed_material_is_rejected(self):
        rows,variant=run(pier(0,115,1),claimed=WALL.union(box(0,0,115,80)))
        self.assertEqual(rows,[])
        self.assertEqual(variant['short_closed']['rejected'],{'overlaps_claimed':1})

    def test_open_end_must_lean_on_a_structure(self):
        """A pier closed at one end only leans on the wall with its open end: an elbow of the wall."""
        rows,_=run(pier(0,115,1,near_cap=False),claimed=WALL)
        self.assertEqual(len(short_rows(rows)),1)
        self.assertEqual(sorted(q or ''for q in rows[0]['contact_ends']),['','material'])

    def test_length_range(self):
        for length,expected in((90,0),(100,1),(249,1),(250,0)):
            with self.subTest(length=length):
                rows,_=run(pier(0,length,1),claimed=WALL,)
                self.assertEqual(len(short_rows(rows)),expected)

    def test_thickness_range(self):
        for width,expected in((55,0),(65,1),(95,1),(100,0)):
            with self.subTest(width=width):
                rows,_=run(pier(0,115,1,width=width),claimed=WALL)
                self.assertEqual(len(short_rows(rows)),expected)

    def test_switch_returns_the_old_result(self):
        off={**RULES,'short_closed_enabled':False}
        faces=pier(0,115,1)
        rows,variant=detect(faces,[ink(q)for q in faces],[],SCALE,WALL,(),off)
        self.assertEqual(rows,[])
        self.assertNotIn('short_closed',variant)

    def test_long_strip_is_not_doubled(self):
        """A long partition with a seam in the middle stays one result of the main detector: pieces lie under it."""
        faces=pair(0,2000,0,80,1);seam=[stroke([(115,0),(115,80)],9)]
        rows,variant=run([*faces,*seam],claimed=WALL)
        self.assertEqual(len(rows),1)
        self.assertEqual(short_rows(rows),[])
        self.assertAlmostEqual(variant['length_mm'],2000,delta=1)


def outline(vertices,sid,gap=1.0,pen=.51,dx=0,dy=0):
    """Closed outline drawn as separate black lines; every line is shortened at both ends so a corner has a gap of `gap` mm."""
    rows=[]
    for i,(a,b)in enumerate(zip(vertices,vertices[1:]+vertices[:1])):
        length=math.dist(a,b);cut=gap/2/length
        p=(a[0]+(b[0]-a[0])*cut+dx,a[1]+(b[1]-a[1])*cut+dy);q=(b[0]-(b[0]-a[0])*cut+dx,b[1]-(b[1]-a[1])*cut+dy)
        rows.append(stroke([p,q],sid+i,pen=pen))
    return rows


ELL=[(0,0),(300,0),(300,80),(80,80),(80,300),(0,300)]  # a stepped jamb outline: arms 80 mm, area 41600 mm2


def polygon_rows(rows):
    return [q for q in rows if q['geometry_source']=='source_black_closed_stepped_outline_without_fill_or_hatch']


class SteppedOutlines(unittest.TestCase):
    def test_stepped_outline_at_a_wall_is_accepted_with_corner_gaps(self):
        for gap in(0.0,1.0,4.0):
            with self.subTest(gap=gap):
                rows,variant=run(outline(ELL,100,gap),claimed=WALL)
                found=polygon_rows(rows)
                self.assertEqual(len(found),1)
                self.assertAlmostEqual(shape(found[0]['geometry']).area,41600,delta=400)
                self.assertEqual(found[0]['contact_ends'][0],'material')
                self.assertEqual(found[0]['quantity_release_allowed'],False)
                self.assertEqual(variant['short_polygons']['candidates'],1)

    def test_free_standing_stepped_outline_is_furniture(self):
        rows,variant=run(outline(ELL,100,dx=5000,dy=500),claimed=WALL)
        self.assertEqual(polygon_rows(rows),[])
        self.assertEqual(variant['short_polygons']['rejected'],{'no_contact':1})

    def test_outline_leaning_on_an_accepted_strip_is_accepted(self):
        faces=pair(0,2000,2000,80,1)  # a long strip over the wall, touches the wall end
        rows,_=run([*faces,*outline(ELL,100,dx=0,dy=2080)],claimed=WALL)
        self.assertEqual(len(polygon_rows(rows)),1)

    def test_inner_ink_rejects_the_outline(self):
        hatch=[stroke([(20,20),(60,60)],30,color=GREY,pen=.28),stroke([(150,10),(190,70)],31,color=GREY,pen=.28)]
        rows,variant=run(outline(ELL,100),extra_ink=hatch,claimed=WALL)
        self.assertEqual(polygon_rows(rows),[])
        self.assertEqual(variant['short_polygons']['rejected'],{'inner_ink':1})

    def test_filled_outline_is_rejected(self):
        rows,variant=run(outline(ELL,100),fills=[Polygon(ELL)],claimed=WALL)
        self.assertEqual(polygon_rows(rows),[])
        self.assertEqual(variant['short_polygons']['rejected'],{'filled':1})

    def test_outline_over_claimed_material_is_rejected(self):
        rows,variant=run(outline(ELL,100),claimed=WALL.union(Polygon(ELL)))
        self.assertEqual(polygon_rows(rows),[])
        self.assertEqual(variant['short_polygons']['rejected'],{'overlaps_claimed':1})

    def test_slanted_corner_is_not_a_right_angled_outline(self):
        rows,variant=run(outline([(0,0),(300,0),(300,80),(140,80),(80,140),(80,300),(0,300)],100),claimed=WALL)
        self.assertEqual(polygon_rows(rows),[])
        self.assertEqual(variant['short_polygons']['rejected'],{'not_right_angled':1})

    def test_arms_wider_than_the_limit_are_rejected(self):
        wide=[(0,0),(300,0),(300,300),(300-260,300),(300-260,260),(0,260)]  # a stepped but fat blob: 260 mm arms
        rows,_=run(outline(wide,100),claimed=WALL)
        self.assertEqual(polygon_rows(rows),[])

    def test_rectangle_stays_on_the_short_closed_path(self):
        faces=pier(0,115,1)
        rows,variant=run(faces,claimed=WALL)
        self.assertEqual(polygon_rows(rows),[])
        self.assertEqual(len(short_rows(rows)),1)
        self.assertEqual(variant['short_polygons']['candidates'],0)

    def test_switch_returns_the_old_result(self):
        off={**RULES,'short_polygon_enabled':False}
        faces=outline(ELL,100)
        rows,variant=detect(faces,[ink(q)for q in faces],[],SCALE,WALL,(),off)
        self.assertEqual(rows,[])
        self.assertNotIn('short_polygons',variant)


if __name__=='__main__':unittest.main()
