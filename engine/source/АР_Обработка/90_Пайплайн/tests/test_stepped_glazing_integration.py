import sys,copy,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from ground_floor_glazing import enrich_stepped

def fixture():
    data={'summary':{'mm_per_pdf_point':1},'window_profiles':[{'points':[[0,0],[5,0]],
        'source_parts':[[2,0]],'owners':['legacy']}],
        'source_stepped_glazing':{'bays':[{'status':'source_framed_glazing_candidate_requires_review',
            'support_contour_sources':[[[10,0]],[[11,0]]],
            'parts':[{'source_path':1,'part':0,'source_segment':0,'points':[[0,0],[10,0]],'role':'longitudinal_profile'},
                {'source_path':3,'part':0,'source_segment':0,'points':[[0,0],[10,0]],'role':'longitudinal_profile'}]}]}}
    strokes=[{'source_path':i,'part':0,'points':[[0,0],[10 if i!=2 else 5,0]]}for i in(1,2,3)]
    return data,strokes

class SteppedIntegrationTests(unittest.TestCase):
    def test_partial_existing_ink_preserves_tail_and_all_aliases_once(self):
        d,strokes=fixture();before=copy.deepcopy(d['window_profiles']);enrich_stepped(d,strokes)
        self.assertEqual(d['window_profiles'],before)
        self.assertEqual(len(d['stepped_glazing_profiles']),1)
        row=d['stepped_glazing_profiles'][0]
        self.assertEqual(row['points'],[[5.,0.],[10.,0.]])
        self.assertEqual({q['source_path']for q in row['source_references']},{1,3})
        self.assertEqual(len(d['stepped_glazing_interval_ownership']['covered_by_legacy']),1)
        self.assertEqual(d['stepped_glazing_interval_ownership']['checks']['length_error'],0)
    def test_fresh_source_is_required_for_nonempty_candidate(self):
        d,_=fixture()
        with self.assertRaises(ValueError):enrich_stepped(d)
    def test_subsystem_owns_shared_native_ink_without_reclassification(self):
        d,strokes=fixture()
        d['facade_subsystem_profiles']=[{'points':[[5,0],[7,0]],'source_parts':[[4,0]],'owners':['subsystem']}]
        strokes.append({'source_path':4,'part':0,'points':[[5,0],[7,0]]})
        before=copy.deepcopy(d['facade_subsystem_profiles']);enrich_stepped(d,strokes)
        self.assertEqual(d['facade_subsystem_profiles'],before)
        self.assertEqual(d['stepped_glazing_profiles'][0]['points'],[[7.,0.],[10.,0.]])
        self.assertEqual(len(d['stepped_glazing_interval_ownership']['covered_by_legacy']),2)
    def test_empty_supplement_does_not_change_existing_pilot_profiles(self):
        d,_=fixture();d['source_stepped_glazing']['bays']=[];before=copy.deepcopy(d['window_profiles'])
        enrich_stepped(d)
        self.assertEqual(d['window_profiles'],before);self.assertEqual(d['stepped_glazing_profiles'],[])

if __name__=='__main__':unittest.main()
