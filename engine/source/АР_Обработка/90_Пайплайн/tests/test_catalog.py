import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from catalog_review import case_digest,validate_review,readiness
from element_catalog import classify_equipment,tread_count,POLICY


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.dataset={'id':'dataset','source_sha256':'a'*64}
        self.case={'id':'c1','class_id':'bath','source_sha256':'a'*64,'project_id':'first',
                   'scope':'selected_geometry','source_paths':[1],'bbox':[0,0,10,20],'template_digest':'v1'}
        self.case['digest']=case_digest(self.case)
        self.row={'case_id':'c1','case_digest':self.case['digest'],'decision':'accept','reviewer':'Fixture reviewer',
                  'checks':{'type':True,'boundary':True,'composition':True},'target_class':'','note':''}
        self.bundle={'schema':'ar-element-review-v1','dataset_id':'dataset','source_sha256':'a'*64,'decisions':[self.row]}

    def test_changed_geometry_invalidates_a_previous_confirmation(self):
        changed=copy.deepcopy(self.case);changed['bbox'][2]=11;changed['digest']=case_digest(changed)
        with self.assertRaises(ValueError):validate_review(self.bundle,self.dataset,[changed],{'bath'})
        self.assertEqual(len(validate_review(self.bundle,self.dataset,[self.case],{'bath'})),1)

    def test_image_or_occurrence_count_change_does_not_invalidate_geometry(self):
        changed={**self.case,'images':{'source':'new.png'},'variant_occurrences':100,'sequence':5}
        self.assertEqual(case_digest(changed),self.case['digest'])

    def test_context_cannot_confirm_whole_object_boundaries(self):
        context={**self.case,'scope':'context_only'};context['digest']=case_digest(context)
        self.row['case_digest']=context['digest']
        with self.assertRaises(ValueError):validate_review(self.bundle,self.dataset,[context],{'bath'})
        self.row['checks'].update(boundary=False,composition=False)
        self.assertEqual(len(validate_review(self.bundle,self.dataset,[context],{'bath'})),1)

    def test_import_rejects_duplicate_and_unknown_decisions(self):
        self.bundle['decisions'].append(copy.deepcopy(self.row))
        with self.assertRaises(ValueError):validate_review(self.bundle,self.dataset,[self.case],{'bath'})
        self.bundle['decisions']=[{**self.row,'decision':'approve_everything'}]
        with self.assertRaises(ValueError):validate_review(self.bundle,self.dataset,[self.case],{'bath'})

    def test_wrong_type_requires_a_correction_or_note(self):
        self.row['decision']='wrong_type'
        with self.assertRaises(ValueError):validate_review(self.bundle,self.dataset,[self.case],{'bath'})
        self.row['note']='This is another fixture'
        validate_review(self.bundle,self.dataset,[self.case],{'bath'})

    def test_single_project_confirmation_never_enables_batch(self):
        cls={'id':'bath','digest':'v1','scanner_implemented':True}
        result=readiness([cls],[self.case],[self.row],[],POLICY)[0]
        self.assertFalse(result['batch_ready'])
        self.assertEqual(result['distinct_projects'],1)

    def test_held_out_failure_and_unresolved_defect_block_template(self):
        second={**self.case,'id':'c2'};second['digest']=case_digest(second)
        second_row={**self.row,'case_id':'c2','case_digest':second['digest']}
        cls={'id':'bath','digest':'v1','scanner_implemented':True}
        run={'template_id':'bath','template_digest':'v1','reviewed_ground_truth':True,'reviewer':'Fixture reviewer',
             'false_positives':0,'false_negatives':0,'boundary_errors':0,'cases_passed':10,
             'negative_cases_passed':1,'report_sha256':'b'*64,'source_sha256':'c'*64,'project_id':'second'}
        self.assertTrue(readiness([cls],[self.case,second],[self.row,second_row],[run],POLICY)[0]['batch_ready'])
        run['false_positives']=1
        self.assertFalse(readiness([cls],[self.case,second],[self.row,second_row],[run],POLICY)[0]['batch_ready'])
        run['false_positives']=0
        for decision in ('wrong_boundary','not_object'):
            second_row['decision']=decision
            self.assertFalse(readiness([cls],[self.case,second],[self.row,second_row],[run],POLICY)[0]['batch_ready'])

    def test_equipment_rotation_preserves_family_and_mixed_group_is_unknown(self):
        self.assertEqual(classify_equipment(600,1584,119),'bath')
        self.assertEqual(classify_equipment(1584,600,119),'bath')
        self.assertEqual(classify_equipment(1265,1687,137),'equipment_assembly')
        self.assertEqual(classify_equipment(499,485,18),'hob')

    def test_two_stair_flights_are_not_mixed_into_an_irregular_sequence(self):
        drawings=[]
        for y,step in [(0,270),(2000,300)]:
            for n in range(8):
                drawings.append({'items':[('l',p.fitz.Point(n*step,y),p.fitz.Point(n*step,y+1000))]})
        self.assertGreaterEqual(tread_count(drawings,list(range(len(drawings))),1),8)


if __name__=='__main__':unittest.main()
