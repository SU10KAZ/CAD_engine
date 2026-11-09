import sys,copy,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,LineString,mapping,shape
from architectural_geometry import room_domains
from pdf_finish_engine import PDFContext
from room_opening_topology import refine


def fixture():
    walls=[box(0,0,4000,200),box(0,4800,4000,5000),box(0,0,200,5000),box(3800,0,4000,5000),
           box(200,2000,1000,2200),box(3000,2000,3800,2200)]
    rooms=[{'id':'1-3.1','name':'Холл','label_pdf':[2000,1000],'scheduled_area_m2':6.48},
           {'id':'1-3.2','name':'Коридор','label_pdf':[2000,3500],'scheduled_area_m2':9.36}]
    spans=[{'text':r['id'],'bbox':[r['label_pdf'][0]-20,r['label_pdf'][1]-20,r['label_pdf'][0]+20,r['label_pdf'][1]+20],
            'origin':r['label_pdf'],'size':8}for r in rooms]
    strokes=[{'source_path':999,'part':0,'points':[(0,0),(4000,0)],'closed':False,'width_pdf_pt':.1}]
    ctx=PDFContext(strokes,spans,1)
    d={'summary':{'mm_per_pdf_point':1,'crop_pdf_display_pt':[-100,-100,4100,5100]},
       'monolith':[{'geometry':mapping(g),'source_path':i}for i,g in enumerate(walls)],'masonry':[],
       'compound_boards':[],'compound_core':[],'door_lines':[],
       'door_frames':[{'opening_id':'OP1','axis_pdf':[(1160,2100),(2840,2100)],'jambs':[],
         'opening':{'status':'two_pdf_jamb_faces','geometry':mapping(box(1000,2000,3000,2200))}}],
       'common_rooms':rooms,'_plan_spans':spans}
    room_domains(d,rooms,d['door_frames'],1,d['summary']['crop_pdf_display_pt'],ctx,include_finishes=False)
    return d,ctx


class RoomOpeningTopologyTests(unittest.TestCase):
    def test_real_opening_void_closes_frame_to_wall_gap_without_creating_material(self):
        d,ctx=fixture();self.assertTrue(all(r['topology_status']=='multiple_public_rooms_require_review'for r in d['common_rooms']))
        original=copy.deepcopy(d['monolith']);rows=refine(d,ctx,[])
        self.assertEqual(sum(r['source_geometry_checks_passed']for r in rows),2)
        self.assertEqual(d['monolith'],original)
        self.assertAlmostEqual(d['common_rooms'][0]['topology_area_m2'],6.48,delta=.01)
        self.assertAlmostEqual(d['common_rooms'][1]['topology_area_m2'],9.36,delta=.01)
        self.assertTrue(all(not r['engineer_approved']for r in rows))

    def test_area_changes_validation_but_never_fits_the_source_cell(self):
        d,ctx=fixture();first=refine(d,ctx,[])
        d,ctx=fixture();d['common_rooms'][0]['scheduled_area_m2']=100
        second=refine(d,ctx,[])
        self.assertTrue(shape(first[0]['geometry']).equals_exact(shape(second[0]['geometry']),1e-9))
        self.assertFalse(second[0]['source_geometry_checks_passed'])
        self.assertFalse(second[0]['area_was_used_to_generate_or_choose_boundary'])

    def test_previously_checked_room_is_not_recomputed(self):
        d,ctx=fixture();refine(d,ctx,[]);before=copy.deepcopy(d['common_rooms'])
        self.assertEqual(refine(d,ctx,[]),[]);self.assertEqual(d['common_rooms'],before)


if __name__=='__main__':unittest.main()
