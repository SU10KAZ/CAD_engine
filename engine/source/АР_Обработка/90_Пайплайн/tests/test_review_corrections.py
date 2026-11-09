import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,LineString,mapping,shape
from shapely.affinity import rotate
from pdf_finish_engine import PDFContext
from plaster_returns import recognize_short_returns
from facade_systems import classify_systems
from full_plan_pass import clean_cad_ring


class ReviewCorrectionTests(unittest.TestCase):
    def test_coincident_boolean_vertices_do_not_create_duplicate_hatch_corners(self):
        ring=[(0,0),(100,0),(100,20),(100+1e-9,20),(0,20),(0,0)]
        self.assertEqual(clean_cad_ring(ring),[(0,0),(100,0),(100,20),(0,20)])

    def test_short_plaster_return_needs_connected_seed_and_20mm_pdf_gap(self):
        for angle in(0,37):
            tr=lambda g:rotate(g,angle,origin=(0,0))
            host=tr(box(0,0,1000,100));seed=tr(box(0,-20,700,0))
            data={'monolith':[{'geometry':mapping(host)}],'masonry':[],
                  'plaster':[{'geometry':mapping(seed)}],'door_frames':[],'door_lines':[],
                  'finish_detection':{'classified':[]}}
            for gap,expected in((20,True),(15,False)):
                points=[[(700,-gap),(1000,-gap)],[(700,-gap),(700,0)],[(1000,-gap),(1000,0)]]
                rows=[{'source_path':n,'part':0,'points':list(tr(LineString(q)).coords),'closed':False}for n,q in enumerate(points)]
                found=recognize_short_returns(data,PDFContext(rows,[],1))
                self.assertEqual(bool(found),expected)
                for row in found:
                    self.assertEqual(shape(row['geometry']).intersection(host).area,0)
                    self.assertFalse(row['quantity_release_allowed'])
            data['plaster']=[{'geometry':mapping(tr(box(-1000,-20,-500,0)))}]
            rows=[{'source_path':n,'part':0,'points':list(tr(LineString(q)).coords),'closed':False}for n,q in enumerate(points)]
            self.assertEqual(recognize_short_returns(data,PDFContext(rows,[],1)),[])

    def test_cladding_contact_is_not_a_window_and_adjacent_real_door_is_kept(self):
        profile=lambda pts:{'points':pts,'source_parts':[[1,0]],'role':'frame_profile','owners':['bay']}
        data={'summary':{'mm_per_pdf_point':1},'cladding':[{'points':list(box(0,0,10,100).exterior.coords)}],
              'profiles':[profile([(10,10),(10,90)]),profile([(100,10),(100,90)])],'shared':[],
              'door_lines':[{'points':[(500,20),(500,80)],'door_id':'real','source_path':9}]}
        bay={'id':'screen','status':'lamella_screen_candidate','axis':'y','side':'left','host_plane_pdf_pt':0,
             'original_region_pdf_pt':[-5,0,-1,100],'support_before_pdf_pt':[-10,0],'support_after_pdf_pt':[100,110]}
        result=classify_systems(data,[bay])
        self.assertEqual(len(result['window_profiles']),1)
        self.assertEqual(len(result['facade_subsystem_profiles']),1)
        self.assertFalse(result['facade_subsystem_profiles'][0]['profile_type_confirmed'])
        self.assertEqual(result['facade_system_checks']['door_parts_in_lamella_band'],[])
        self.assertEqual(data['door_lines'][0]['door_id'],'real')
        data['door_lines'][0]['points']=[(-10,20),(-10,80)]
        self.assertEqual(len(classify_systems(data,[bay])['facade_system_checks']['door_parts_in_lamella_band']),1)


if __name__=='__main__':unittest.main()
