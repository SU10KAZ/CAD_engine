import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,LineString,Point,mapping,shape
from shapely.affinity import rotate,scale as affine_scale,translate
from shapely.ops import unary_union
from pdf_finish_engine import PDFContext
from room_topology import detect_lift_portals,refine_public_rooms


def fixture(angle=0,mirror=1,pdfscale=1):
    tr=lambda g:translate(rotate(affine_scale(g,xfact=mirror,yfact=1,origin=(0,0)),angle,origin=(0,0)),10000,12000)
    pdf=lambda g:affine_scale(tr(g),xfact=1/pdfscale,yfact=1/pdfscale,origin=(0,0))
    walls=[box(0,0,4000,200),box(0,4800,4000,5000),box(0,0,200,5000),box(3800,0,4000,5000),
        box(200,2000,1400,2200),box(2600,2000,3800,2200)]
    host=unary_union(walls);cell=box(200,200,3800,4800).difference(host)
    label=list(pdf(Point(2000,3500)).coords)[0]
    data={'summary':{'mm_per_pdf_point':pdfscale},'monolith':[{'source_path':i,'geometry':mapping(pdf(q))}for i,q in enumerate(walls)],
        'masonry':[],'compound_boards':[],'compound_core':[],
        'common_rooms':[{'id':'1-3.1','name':'Лифтовой холл','label_pdf':label,'geometry':mapping(pdf(cell)),
            'topology_status':'multiple_public_rooms_require_review','scheduled_area_m2':9.72}]}
    strokes=[]
    for i,(a,b)in enumerate([((1400,2100),(2600,2100)),((1400,2080),(2600,2080))]):
        strokes.append({'source_path':100+i,'part':0,'points':list(pdf(LineString([a,b])).coords),'closed':False,'width_pdf_pt':.24})
    def span(text,rectangle):
        rect=pdf(rectangle)
        return {'text':text,'bbox':list(rect.bounds),'size':8,'origin':list(rect.centroid.coords)[0]}
    spans=[span('Лф-1',box(1800,1000,2200,1200)),span('1-3.1',box(1800,3400,2200,3600))]
    context=PDFContext(strokes,spans,pdfscale)
    return data,context,strokes,spans


class RoomTopologyTests(unittest.TestCase):
    def test_source_profiles_close_lift_void_under_rotation_mirror_and_scale(self):
        for angle,mirror,scale in ((0,1,1),(37,-1,70.5),(112,1,35)):
            data,context,strokes,spans=fixture(angle,mirror,scale)
            found=detect_lift_portals(data,context)
            self.assertEqual(len(found['portals']),1,(angle,mirror,found['diagnostics']))
            portal=found['portals'][0]
            self.assertAlmostEqual(portal['closure_span_mm'],1200,places=5)
            self.assertTrue(all(portal['wall_contacts']))
            self.assertIsNone(portal['material']);self.assertFalse(portal['separate_door_block_quantity'])
            rooms=refine_public_rooms(data,context,found['portals'])
            self.assertTrue(rooms[0]['source_geometry_checks_passed'])
            self.assertEqual(rooms[0]['lift_labels_in_cell'],[])
            self.assertFalse(rooms[0]['engineer_approved'])

    def test_identifier_and_two_source_profiles_are_required(self):
        data,context,strokes,spans=fixture()
        no_label=PDFContext(strokes,spans[1:],1)
        self.assertEqual(detect_lift_portals(data,no_label)['portals'],[])
        no_pair=PDFContext(strokes[:1],spans,1)
        self.assertEqual(detect_lift_portals(data,no_pair)['portals'],[])

    def test_both_source_profiles_can_be_fragmented_below_the_portal_length_threshold(self):
        data,context,strokes,spans=fixture(37,-1,70.5)
        fragmented=[]
        for row in strokes:
            line=LineString(row['points'])
            for index in range(4):
                first=line.interpolate(index/4,normalized=True);last=line.interpolate((index+1)/4,normalized=True)
                fragmented.append({**row,'source_path':len(fragmented)+1000,'points':[list(first.coords[0]),list(last.coords[0])]})
        context=PDFContext(fragmented,spans,70.5)
        result=detect_lift_portals(data,context)
        self.assertEqual(len(result['portals']),1,result['diagnostics'])
        self.assertGreaterEqual(len(result['portals'][0]['collinear_source_parts']),4)
        self.assertGreaterEqual(len(result['portals'][0]['paired_collinear_source_parts']),4)

    def test_private_room_tag_inside_candidate_shaft_blocks_closure(self):
        data,context,strokes,spans=fixture()
        spans.append({'text':'9-9.9','bbox':[11800,13000,12200,13200],'origin':[12000,13100],'size':8})
        context=PDFContext(strokes,spans,1)
        self.assertEqual(detect_lift_portals(data,context)['portals'],[])

    def test_preexisting_separate_vestibule_is_excluded_from_the_merged_source_cell(self):
        data,context,strokes,spans=fixture()
        vestibule=box(12600,12600,13500,13500)
        data['common_rooms'].append({'id':'1-3.2','name':'Тамбур','label_pdf':[13000,13000],
            'geometry':mapping(vestibule),'topology_status':'single_public_room_cell','scheduled_area_m2':.81})
        spans.append({'text':'1-3.2','bbox':[12900,12900,13100,13100],'origin':[13000,13000],'size':8})
        context=PDFContext(strokes,spans,1)
        result=detect_lift_portals(data,context)
        self.assertEqual(len(result['portals']),1,result['diagnostics'])
        room=refine_public_rooms(data,context,result['portals'])[0]
        self.assertIn('1-3.2',room['source_supported_other_room_exclusions'])
        self.assertEqual(shape(room['geometry']).intersection(vestibule).area,0)

    def test_scheduled_area_does_not_generate_or_select_the_room_boundary(self):
        data,context,strokes,spans=fixture()
        portals=detect_lift_portals(data,context)['portals']
        first=refine_public_rooms(data,context,portals)[0]
        data=copy.deepcopy(data);data['common_rooms'][0]['scheduled_area_m2']=50
        second=refine_public_rooms(data,context,portals)[0]
        self.assertEqual(shape(first['geometry']).symmetric_difference(shape(second['geometry'])).area,0)
        self.assertFalse(second['source_geometry_checks_passed'])
        self.assertFalse(second['area_was_used_to_generate_or_choose_boundary'])


if __name__=='__main__':unittest.main()
