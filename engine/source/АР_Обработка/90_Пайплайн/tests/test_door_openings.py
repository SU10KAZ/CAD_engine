import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from shapely.geometry import box,LineString,Point,Polygon,shape,mapping
from shapely.affinity import rotate,scale as affine_scale,translate
from shapely.ops import unary_union
from door_openings import opening_components,near_frame_target,beyond_frame_length,across_opening_length,clip_finish_surfaces,mm
from door_assemblies import build_door_assemblies,add_cad_door_blocks
from common_finish import complete_junctions


def fixture(angle=0,mirror=1,pdfscale=1):
    tr=lambda g:translate(rotate(affine_scale(g,xfact=mirror,yfact=1,origin=(0,0)),angle,origin=(0,0)),5000,7000)
    stored=lambda g:mapping(affine_scale(tr(g),xfact=1/pdfscale,yfact=1/pdfscale,origin=(0,0)))
    axis=list(affine_scale(tr(LineString([(60,100),(940,100)])),xfact=1/pdfscale,yfact=1/pdfscale,origin=(0,0)).coords)
    d={'summary':{'mm_per_pdf_point':pdfscale,'calibration_status':'needs_review'},
       'monolith':[{'geometry':stored(box(-300,0,0,250))},{'geometry':stored(box(1000,0,1300,250))}],
       'masonry':[],'plaster':[],'doors':[{'id':'left'},{'id':'right'}],'door_lines':[]}
    op={'opening_id':'DOOR_OPENING_999','kind':'double_leaf','leaf_ids':['left','right'],
        'axis_pdf':axis,'status':'two_pdf_jamb_profiles','jambs':[
            {'end':0,'geometry':stored(box(20,100,60,170)),'source_parts':[[1,0],[2,0],[3,0]]},
            {'end':1,'geometry':stored(box(940,100,980,170)),'source_parts':[[4,0],[5,0],[6,0]]}]}
    return d,op,tr,stored


class DoorOpeningTests(unittest.TestCase):
    def test_short_collinear_jamb_fragment_is_not_lost_under_rotation_and_mirror(self):
        for angle,mirror,scale in [(0,1,1),(37,-1,70.5),(112,1,35)]:
            data,op,tr,stored=fixture(angle,mirror,scale)
            fragmented=Polygon([(1000,0),(1300,0),(1300,250),(1000,250),(1000,238.48),(1000,0)])
            data['monolith'][1]['geometry']=stored(fragmented)
            found=opening_components(data,[op],scale)[0]['opening']
            self.assertEqual(found['status'],'two_pdf_jamb_faces')
            self.assertAlmostEqual(found['wall_depth_mm'],250,places=5)

    def test_collinear_t_junction_does_not_replace_the_matching_jamb_depth(self):
        data,op,tr,stored=fixture()
        data['masonry']=[{'geometry':stored(box(-300,-600,0,0))}]
        found=opening_components(data,[op],1)[0]['opening']
        self.assertEqual(found['status'],'two_pdf_jamb_faces')
        self.assertAlmostEqual(found['wall_depth_mm'],250,places=5)

    def test_genuinely_unequal_faces_are_not_forced_to_a_common_depth(self):
        data,op,tr,stored=fixture()
        data['monolith'][1]['geometry']=stored(box(1000,0,1300,200))
        found=opening_components(data,[op],1)[0]['opening']
        self.assertEqual(found['status'],'unequal_wall_faces_require_review')
        self.assertIsNone(found['geometry'])

    def test_opening_is_void_child_of_one_block_with_separate_rough_and_frame_widths(self):
        for angle,mirror,scale in[(0,1,1),(37,-1,70.5),(91,1,35.3)]:
            data,op,tr,stored=fixture(angle,mirror,scale)
            data['door_frames']=opening_components(data,[op],scale)
            opening=data['door_frames'][0]['opening']
            self.assertEqual(opening['status'],'two_pdf_jamb_faces')
            self.assertAlmostEqual(opening['rough_width_mm'],1000,places=5)
            self.assertAlmostEqual(opening['wall_depth_mm'],250,places=5)
            self.assertIsNone(opening['material']);self.assertFalse(opening['separate_quantity'])
            blocks=build_door_assemblies(data)
            self.assertEqual(blocks[0]['assembly_components'],['opening_void','frame','all_leaves'])
            self.assertAlmostEqual(blocks[0]['sizes']['frame_outer_width_mm_measured'],960,places=5)
            self.assertEqual(blocks[0]['quantity'],1)
            doc=p.ezdxf.new();doc.layers.new('DOORS');doc.appids.new('AR_PLAN_PASS')
            add_cad_door_blocks(doc,blocks,'DOORS',lambda pts:[(x*scale,y*scale)for x,y in pts])
            self.assertEqual(len(doc.modelspace()),1)
            children=list(list(doc.modelspace())[0].virtual_entities())
            self.assertEqual(sum(e.dxftype()=='HATCH'for e in children),2)
            outlines=[e for e in children if e.dxftype()=='LWPOLYLINE']
            self.assertEqual(len(outlines),1)
            self.assertIn('opening_void_boundary_not_material',[q.value for q in outlines[0].get_xdata('AR_PLAN_PASS')])
            self.assertFalse(doc.audit().errors)

    def test_opposite_rooms_stop_at_their_near_frame_faces_and_bend_at_the_jamb(self):
        for angle,mirror,scale in[(0,1,1),(37,-1,70.5),(91,1,35.3)]:
            data,op,tr,stored=fixture(angle,mirror,scale)
            frames=opening_components(data,[op],scale);op=frames[0]
            host=unary_union([mm(shape(q['geometry']),scale)for q in data['monolith']])
            domains=[box(-400,-400,1400,100),box(-400,170,1400,600)]
            rooms=[{'id':str(i),'topology_status':'single_public_room_cell','geometry':stored(q.difference(box(-300,0,0,250).union(box(1000,0,1300,250))))}for i,q in enumerate(domains)]
            paths,qa=complete_junctions(data,rooms,frames,host,scale)
            self.assertEqual(len(paths),4,(angle,mirror,qa))
            for row in paths:
                room=rooms[int(row['room_id'])];jamb=op['jambs'][row['jamb_end']]
                line=mm(shape(row['geometry']),scale);target=near_frame_target(op,jamb,mm(shape(room['geometry']),scale),scale)
                expected=tr(Point(20 if row['jamb_end']==0 else 980,100 if row['room_id']=='0'else 170))
                self.assertLess(Point(line.coords[-1]).distance(expected),.001)
                self.assertEqual(beyond_frame_length(line,target),0)
                self.assertEqual(across_opening_length(line,op,jamb,target,scale),0)
                self.assertGreaterEqual(len(line.simplify(.1).coords),3)
            low=rooms[0];target=near_frame_target(op,op['jambs'][0],mm(shape(low['geometry']),scale),scale)
            self.assertGreater(beyond_frame_length(tr(LineString([(0,0),(0,170)])),target),60)
            self.assertGreater(across_opening_length(tr(LineString([(20,100),(980,100)])),op,op['jambs'][0],target,scale),900)
            full=tr(LineString([(0,0),(0,250)]))
            clipped=clip_finish_surfaces(full,low,frames,scale)
            self.assertLessEqual(clipped.length,100.51)

    def test_unknown_second_jamb_does_not_invent_a_complete_opening(self):
        data,op,tr,stored=fixture();data['monolith']=data['monolith'][:1]
        opening=opening_components(data,[op],1)[0]['opening']
        self.assertIsNone(opening['geometry']);self.assertIsNone(opening['rough_width_mm'])
        self.assertEqual(len(opening['jamb_faces']),1)


if __name__=='__main__':unittest.main()
