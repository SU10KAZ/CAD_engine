import sys
from pathlib import Path
CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(CODE))
import pipeline
sys.path.append(str(ROOT/'_work/doors28/walls'))

import unittest,copy,importlib.util
import architecture_source_retry as retry
class RetryProtectedFields(unittest.TestCase):
    def core(self):return {'summary':{'mm_per_pdf_point':105.8346458826491,'calibration_status':'needs_review','dataset_id':'old'},'masonry':[{'id':'keep'}],'door_assemblies':[{'id':'DOOR019'}],'architectural_source_candidates':[]}
    def test_review_delta_and_revision_ids_are_allowed(self):
        old=self.core();new=copy.deepcopy(old);new['architectural_source_candidates']=[{'id':'new-review-only'}];new['summary']['dataset_id']='new'
        self.assertEqual(retry.changed_protected_fields(old,new),[])
    def test_unrelated_door_change_is_detected(self):
        old=self.core();new=copy.deepcopy(old);new['door_assemblies'][0]['id']='wrong'
        self.assertEqual(retry.changed_protected_fields(old,new),['door_assemblies'])
    def test_scale_or_calibration_promotion_is_rejected(self):
        old=self.core();new=copy.deepcopy(old);new['summary']['mm_per_pdf_point']=105.82892184951926;new['summary']['calibration_status']='accepted'
        self.assertEqual(retry.changed_protected_fields(old,new),['summary.calibration_status','summary.mm_per_pdf_point'])
