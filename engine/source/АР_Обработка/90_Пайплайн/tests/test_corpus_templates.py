import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import Polygon,box
from shapely.ops import unary_union
from door_detector import Element,detect
from room_schedule import public_schedule,additional_public_rooms,validate_repeated_labels
from wall_fragments import supported_remainder


class CorpusTemplateTests(unittest.TestCase):
    def test_shared_source_cell_is_subdivided_once_for_multiple_room_labels(self):
        from architectural_geometry import room_domains
        from shapely.geometry import LineString
        from types import SimpleNamespace
        from unittest.mock import patch
        from shapely.ops import unary_union as union
        rooms=[{'id':id,'label_pdf':[x,5],'scheduled_area_m2':50}for id,x in(('1-3.1',2),('1-3.2',8))]
        source={'monolith':[],'masonry':[],'door_lines':[],
            '_plan_spans':[{'text':q['id'],'bbox':[q['label_pdf'][0]-.1,4.9,q['label_pdf'][0]+.1,5.1]}for q in rooms]}
        context=SimpleNamespace(items=[{'key':(1,0)}],lines=[LineString([(5000,0),(5000,10000)])],
            tag_keys=set(),raw={(1,0):{'width_pdf_pt':.5}})
        networks=[]
        def cached_union(values):
            if len(values)==1 and values[0].geom_type=='LineString':networks.append(values)
            return union(values)
        with patch('architectural_geometry.unary_union',side_effect=cached_union):
            room_domains(source,rooms,[],1000,[0,0,10,10],context,include_finishes=False)
        self.assertEqual(len(networks),1)
        self.assertAlmostEqual(rooms[0]['topology_area_m2'],49.995,places=3)
        self.assertAlmostEqual(rooms[1]['topology_area_m2'],49.995,places=3)
        self.assertEqual(rooms[0]['cell_label_ids'],['1-3.1'])
        self.assertEqual(rooms[1]['cell_label_ids'],['1-3.2'])

    def test_thin_furniture_stroke_does_not_generate_a_room_boundary(self):
        from architectural_geometry import room_domains
        from shapely.geometry import LineString
        from types import SimpleNamespace
        rooms=[{'id':id,'label_pdf':[x,5],'scheduled_area_m2':50}for id,x in(('1-3.1',2),('1-3.2',8))]
        source={'monolith':[],'masonry':[],'door_lines':[],
            '_plan_spans':[{'text':q['id'],'bbox':[q['label_pdf'][0]-.1,4.9,q['label_pdf'][0]+.1,5.1]}for q in rooms]}
        context=SimpleNamespace(items=[{'key':(1,0)}],lines=[LineString([(5000,0),(5000,10000)])],
            tag_keys=set(),raw={(1,0):{'width_pdf_pt':.24}})
        room_domains(source,rooms,[],1000,[0,0,10,10],context,include_finishes=False)
        self.assertEqual(rooms[0]['topology_area_m2'],100)
        self.assertEqual(rooms[0]['cell_label_ids'],['1-3.1','1-3.2'])

    def test_offset_leaf_has_two_source_caps_and_two_independent_hosts(self):
        for angle,mirror in((0,1),(.73,-1),(2.1,1)):
            def tx(point):
                x,y=point;x*=mirror
                return (1000+x*math.cos(angle)-y*math.sin(angle),-200+x*math.sin(angle)+y*math.cos(angle))
            arc=Element(1,0,[tx((1000*math.cos(i*math.pi/40),1000*math.sin(i*math.pi/40)))for i in range(21)],False)
            def tilt(point):
                x,y=point;a=math.radians(1)
                return tx((x*math.cos(a)-y*math.sin(a),x*math.sin(a)+y*math.cos(a)))
            corners=[(80,10),(920,10),(920,40),(80,40)]
            parts=[Element(10+i,0,[tilt(a),tilt(b)],False)for i,(a,b)in enumerate(zip(corners,corners[1:]+corners[:1]))]
            hosts=unary_union([Polygon([tx(p)for p in q.exterior.coords])for q in(box(-20,-20,20,20),box(-20,980,20,1020))])
            result=detect([arc,*parts],linear_leaf_hosts=hosts)[0]
            self.assertIsNotNone(result['leaf_source'])
            self.assertEqual(result['leaf_geometry']['template_id'],'door-offset-leaf-v1')
            self.assertEqual(len(result['leaf_sources']),4)
            self.assertIsNone(detect([arc,*parts[:-1]],linear_leaf_hosts=hosts)[0]['leaf_source'])
            self.assertIsNone(detect([arc,*parts],linear_leaf_hosts=Polygon())[0]['leaf_source'])

    def test_short_wall_remainder_needs_original_underlay_hatch_and_monolith_contact(self):
        source=box(0,0,1000,80);host=box(0,0,960,80);fragment=source.difference(host)
        args=(source,fragment,host,1,fragment.area,2*fragment.area/fragment.length,[1,2],.01,.95)
        self.assertIsNotNone(supported_remainder(*args))
        self.assertIsNone(supported_remainder(source,fragment,Polygon(),*args[3:]))
        self.assertIsNone(supported_remainder(*args[:-3],[],.01,.95))
        self.assertIsNone(supported_remainder(*args[:-1],.5))

    def test_explicit_public_schedule_supports_numeric_and_dashed_ids_and_stops_at_next_scope(self):
        def span(text,x,y,width=10):return {'text':text,'bbox':[x,y,x+width,y+6],'origin':[x,y+5]}
        rows=[span('МОП',200,0),span('57',205,15),span('Тамбур',230,15,35),span('5,20',280,15,20),
              span('1-3-2',202,28,20),span('Холл',230,28,25),span('7,80',280,28,20),
              span('Квартиры',200,40,40),span('1-1/1',202,53,20),span('Кухня',230,53,25),span('10,00',280,53,20),
              span('57',20,20),span('1-3-2',50,50,20)]
        parsed=public_schedule(rows,[0,0,100,100])
        self.assertEqual([q['id']for q in parsed],['57','1-3-2'])
        self.assertEqual(len(additional_public_rooms(rows,[0,0,100,100],[])),2)
        missing=[q for q in rows if not(q['text']=='57'and q['origin'][0]==20)]
        self.assertEqual(public_schedule(missing,[0,0,100,100])[0]['status'],'missing_plan_label')
        repeated=rows+[span('57',30,30)]
        self.assertEqual([q['id']for q in additional_public_rooms(repeated,[0,0,100,100],[])],['1-3-2'])

    def test_repeated_identifier_in_other_cell_stays_unresolved(self):
        from shapely.geometry import mapping
        room={'label_candidates_pdf':[[1,1],[11,11]],'geometry':mapping(box(0,0,2,2)),'topology_status':'single_public_room_cell'}
        validate_repeated_labels([room])
        self.assertEqual(room['topology_status'],'repeated_identifier_in_different_cells_requires_review')
        room['label_candidates_pdf']=[[1,1],[1.5,1.5]];validate_repeated_labels([room])
        self.assertTrue(room['repeated_labels_share_same_source_cell'])


if __name__=='__main__':unittest.main()
