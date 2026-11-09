import sys
import math
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import Polygon,LineString,Point,box,mapping,shape
from shapely.affinity import rotate,scale as scale_shape,translate
from construction_sequence import topological_order,door_execution_order,RULES,build_sequence,outline_order
from common_finish import extract_common_rooms,frame_at,boundary_route,complete_junctions
from pdf_finish_engine import PDFContext
from door_assemblies import build_door_assemblies,add_cad_door_blocks


def span(text,bbox):return {'text':text,'bbox':bbox,'origin':[bbox[0],bbox[3]],'size':10,'angle':0}


class ConstructionTests(unittest.TestCase):
    def test_dependency_errors_and_zone_specific_waterproofing(self):
        with self.assertRaises(ValueError):topological_order([{'id':'a','after':['b']},{'id':'b','after':['a']}])
        with self.assertRaises(ValueError):topological_order([{'id':'a','after':['missing']}])
        with self.assertRaises(ValueError):topological_order([{'id':'a'},{'id':'a'}])
        graph=build_sequence({})
        wet=graph['assemblies']['wet_floor_on_slab']['order']
        self.assertLess(wet.index('base_preparation'),wet.index('waterproofing'))
        self.assertNotIn('waterproofing',graph['assemblies']['common_wall']['order'])
        self.assertFalse(graph['wet_floor_evidence']['generated_geometry'])
        order=outline_order(['finish_returns','plaster','door_frames','monolith','masonry'])
        self.assertEqual(order,['monolith','masonry','door_frames','plaster','finish_returns'])
        with self.assertRaises(ValueError):outline_order(['unknown_new_material'])

    def test_frame_contact_does_not_force_one_installation_order(self):
        self.assertIsNone(door_execution_order()['order'])
        before=door_execution_order('concealed_before_substrate')['order']
        after=door_execution_order('ordinary_after_finish')['order']
        self.assertLess(before.index('frame_install'),before.index('finish'))
        self.assertGreater(after.index('frame_install'),after.index('finish'))
        self.assertFalse(RULES['contracts']['finish_at_door']['frame_is_finish_material'])

    def test_common_scope_requires_explication_heading_not_just_word_corridor(self):
        rows=[span('МОП',[1000,100,1020,110]),span('9-8.7',[1000,120,1030,130]),
              span('Коридор',[1050,120,1110,130]),span('12,50',[1130,120,1160,130]),
              span('9-8.7',[30,30,50,40]),span('1-1/2',[1000,200,1030,210]),
              span('Коридор',[1050,200,1110,210]),span('1-1/2',[60,60,80,70])]
        found=extract_common_rooms(rows,[0,0,100,100])
        self.assertEqual([q['id']for q in found],['9-8.7'])
        self.assertEqual(found[0]['scheduled_area_m2'],12.5)
        self.assertEqual(extract_common_rooms(rows[1:],[0,0,100,100]),[])

    def test_rebated_frame_keeps_notch_under_rotation_mirroring_and_scale(self):
        points=[(35,-70),(-15,-70),(-15,-50),(0,-50),(0,0),(35,0),(35,-70)]
        original=Polygon(points)
        for angle,mirror,pdfscale in[(0,1,1),(37,-1,70.5),(112,1,35)]:
            def tr(poly):return translate(rotate(scale_shape(poly,xfact=mirror,yfact=1,origin=(0,0)),angle,origin=(0,0)),5000,9000)
            frame=tr(original);uangle=math.radians(angle);u=(mirror*math.cos(uangle),mirror*math.sin(uangle))
            coords=list(frame.exterior.coords)
            strokes=[{'source_path':n,'part':0,'points':[[x/pdfscale,y/pdfscale]for x,y in(a,b)],'closed':False}
                     for n,(a,b)in enumerate(zip(coords,coords[1:]))]
            ct=PDFContext(strokes,[],pdfscale);found=frame_at((5000,9000),u,ct,set())
            self.assertIsNotNone(found)
            self.assertAlmostEqual(found['polygon'].symmetric_difference(frame).area,0,places=5)
            self.assertLess(found['polygon'].area,found['polygon'].minimum_rotated_rectangle.area)

    def test_finish_follows_host_corner_to_frame_without_filling_frame(self):
        host=Polygon([(0,0),(1000,0),(1000,300),(600,300),(600,100),(0,100)])
        frame=box(620,310,690,360);domain=box(0,100,1200,800).difference(host)
        rooms=[{'id':'public','topology_status':'single_public_room_cell','geometry':mapping(domain)}]
        op={'opening_id':'test','status':'two_pdf_jamb_profiles','axis_pdf':[(620,310),(620,700)],
            'jambs':[{'end':0,'geometry':mapping(frame),'source_parts':[[1,0],[2,0],[3,0]]}]}
        found,qa=complete_junctions({'plaster':[]},rooms,[op],host,1)
        self.assertTrue(found,qa)
        path=shape(found[0]['geometry'])
        self.assertLess(Point(path.coords[-1]).distance(frame.boundary),.01)
        self.assertEqual(path.intersection(frame.buffer(-.1)).length,0)
        self.assertEqual(path.intersection(host.buffer(-.1)).length,0)
        self.assertGreaterEqual(len(path.simplify(.1).coords),3)
        self.assertIsNone(found[0]['material']);self.assertIsNone(found[0]['thickness_mm'])
        self.assertFalse(found[0]['quantity_release_allowed'])

    def test_boundary_walk_preserves_start_and_finish_in_both_directions(self):
        poly=Polygon([(0,0),(1000,0),(1000,300),(600,300),(600,100),(0,100)])
        for start,finish in [(Point(200,100),Point(800,300)),(Point(800,300),Point(200,100))]:
            route=boundary_route(poly,start,finish)
            self.assertLess(Point(route.coords[0]).distance(start),.01)
            self.assertLess(Point(route.coords[-1]).distance(finish),.01)
            self.assertLess(route.difference(poly.boundary.buffer(.01)).length,.01)

    def test_unknown_frame_and_leaking_room_cannot_create_finish(self):
        room={'id':'public','topology_status':'single_public_room_cell','geometry':mapping(box(0,0,1000,1000))}
        op={'opening_id':'test','axis_pdf':[(400,100),(400,700)],'jambs':[],'status':'frame_incomplete_requires_review'}
        found,qa=complete_junctions({'plaster':[]},[room],[op],box(0,0,200,1000),1)
        self.assertEqual(found,[]);self.assertEqual(qa[0]['reason'],'frame_missing_no_guessed_finish')
        room['topology_status']='leaks_outside_or_private'
        self.assertEqual(complete_junctions({'plaster':[]},[room],[op],box(0,0,200,1000),1),([],[]))

    def test_double_door_is_one_cad_block_with_frame_and_two_leaves(self):
        d={'summary':{'mm_per_pdf_point':1,'calibration_status':'needs_review'},
           'doors':[{'id':'left'},{'id':'right'}],
           'door_lines':[{'opening_id':'DOOR_OPENING_999','points':[(0,0),(0,700)],'role':'leaf','source_path':1,'part':0},
                         {'opening_id':'DOOR_OPENING_999','points':[(1200,0),(1200,700)],'role':'leaf','source_path':2,'part':0}],
           'door_frames':[{'opening_id':'DOOR_OPENING_999','kind':'double_leaf','leaf_ids':['left','right'],
                'axis_pdf':[(0,0),(1200,0)],'status':'two_pdf_jamb_profiles','jambs':[
                   {'end':0,'geometry':mapping(box(-50,0,0,70))},
                   {'end':1,'geometry':mapping(box(1200,0,1250,70))}]}]}
        blocks=build_door_assemblies(d)
        self.assertEqual(len(blocks),1);self.assertEqual(blocks[0]['quantity'],1)
        self.assertEqual(blocks[0]['leaf_count'],2)
        self.assertFalse(blocks[0]['frame_is_separate_quantity'])
        self.assertEqual(blocks[0]['sizes']['frame_outer_width_mm_measured'],1300)
        self.assertIsNone(blocks[0]['sizes']['height_mm'])
        doc=pipeline.ezdxf.new();doc.appids.new('AR_PLAN_PASS');doc.layers.new('DOORS')
        add_cad_door_blocks(doc,blocks,'DOORS',lambda points:points)
        self.assertEqual(len(doc.modelspace()),1)
        ins=list(doc.modelspace())[0];self.assertEqual(ins.dxftype(),'INSERT')
        children=list(ins.virtual_entities())
        self.assertEqual(sum(e.dxftype()=='HATCH'for e in children),2)
        self.assertEqual(sum(e.dxftype()=='LINE'for e in children),2)
        self.assertFalse(doc.audit().errors)


if __name__=='__main__':unittest.main()
