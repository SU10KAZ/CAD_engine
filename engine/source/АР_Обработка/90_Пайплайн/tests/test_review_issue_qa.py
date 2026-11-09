import sys,tempfile,json,gzip,copy,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from review_issue_qa import from_candidate_review,matches,digest,load_for_view
from review_annotations import attach


class ReviewReportLocationTests(unittest.TestCase):
    def test_external_attempt_records_view_relative_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'PDF_002_Вид_01'
            folder.mkdir()
            report = folder / 'Проверка.html'
            report.write_text('<main>test</main>', encoding='utf-8')
            summary = {'source_sha256': 'synthetic', 'dataset_id': 'fresh-geometry'}
            attach(folder, {'pdf_page': 2, 'view': 1}, summary)
            config = report.read_text(encoding='utf-8').split('window.AR_ERROR_REVIEW=', 1)[1]
            parsed, _ = json.JSONDecoder().raw_decode(config)
            self.assertEqual(parsed['report_path'], 'PDF_002_Вид_01/Проверка.html')
            self.assertEqual(parsed['source_sha256'], 'synthetic')
            self.assertTrue((folder / 'Отметки_ошибок.js').is_file())

class TechnicalIssueReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/'_work/doors28/swing')
        self.folder=Path(self.temp.name);self.file=self.folder/'Геометрия.json.gz'
        self.summary={'source_sha256':'pdf','pdf_page':12,'source_view':1,'dataset_id':'geometry-data','engine_manifest_sha256':'recognition-engine'}
        with gzip.open(self.file,'wt',encoding='utf-8')as f:json.dump({'summary':self.summary},f)
        self.qa={'required_transfer_checks_passed':True,'candidate_file':str(self.file),'candidate_sha256':digest(self.file),
            'issues':[{'id':'issue','required_source_transfer_passed':True}]}
    def tearDown(self):self.temp.cleanup()
    def test_exact_subject_produces_scoped_display_evidence(self):
        envelope=from_candidate_review(self.qa,self.file,self.summary,1,{'issue':'Door part only; wall not assessed'})
        self.assertTrue(matches(envelope,self.summary,1,self.file))
        self.assertFalse(envelope['user_issue_status_modified'])
        self.assertEqual(envelope['issues']['issue']['scope'],'native_door_components_only')
        self.assertNotIn('status',envelope['issues']['issue'])
    def test_each_binding_mismatch_hides_technical_status(self):
        for field in('source_sha256','pdf_page','dataset_id','engine_manifest_sha256'):
            summary={**self.summary,field:'wrong'}
            self.assertIsNone(from_candidate_review(self.qa,self.file,summary,1))
        self.assertIsNone(from_candidate_review(self.qa,self.file,self.summary,2))
    def test_absent_failed_or_partial_QA_cannot_display_pass(self):
        self.assertIsNone(from_candidate_review(None,self.file,self.summary,1))
        qa=copy.deepcopy(self.qa);qa['required_transfer_checks_passed']=False
        self.assertIsNone(from_candidate_review(qa,self.file,self.summary,1))
        qa=copy.deepcopy(self.qa);qa['issues'][0]['required_source_transfer_passed']=False
        self.assertIsNone(from_candidate_review(qa,self.file,self.summary,1))
    def test_changed_geometry_bytes_invalidates_envelope(self):
        envelope=from_candidate_review(self.qa,self.file,self.summary,1)
        (self.folder/'Техническая_проверка_дверных_отметок.json').write_text(json.dumps(envelope),encoding='utf-8')
        self.assertIsNotNone(load_for_view(self.folder,self.summary,1))
        self.file.write_bytes(self.file.read_bytes()+b'changed')
        self.assertIsNone(load_for_view(self.folder,self.summary,1))
    def test_input_marks_and_recognition_binding_are_not_rewritten(self):
        before=copy.deepcopy(self.qa);summary=copy.deepcopy(self.summary)
        from_candidate_review(self.qa,self.file,self.summary,1)
        self.assertEqual(self.qa,before);self.assertEqual(self.summary,summary)
    def test_malformed_optional_envelopes_are_neutral_without_exception(self):
        path=self.folder/'Техническая_проверка_дверных_отметок.json'
        for value in(None,[],17,'wrong',{'source_binding':None},{'issues':[]}):
            path.write_text(json.dumps(value),encoding='utf-8')
            self.assertIsNone(load_for_view(self.folder,self.summary,1))
        path.write_text('{broken',encoding='utf-8')
        self.assertIsNone(load_for_view(self.folder,self.summary,1))
    def test_truthy_QA_pass_and_malformed_rows_are_not_approval(self):
        for value in('false','yes',1):
            qa={**self.qa,'required_transfer_checks_passed':value}
            self.assertIsNone(from_candidate_review(qa,self.file,self.summary,1))
        for value in(17,[],{'required_transfer_checks_passed':True,'issues':[None]}):
            self.assertIsNone(from_candidate_review(value,self.file,self.summary,1))
    def test_invalid_claims_scope_or_empty_records_are_neutral(self):
        original=from_candidate_review(self.qa,self.file,self.summary,1)
        for key,value in(('issues',{}),('source_binding',[]),('user_issue_status_modified',True),('quantity_release_allowed',True)):
            self.assertFalse(matches({**original,key:value},self.summary,1,self.file))
        for key,value in(('scope','all_geometry_including_walls'),('text','Everything approved'),('wall_part_status','accepted'),('user_issue_status_modified',True)):
            changed=copy.deepcopy(original);changed['issues']['issue'][key]=value
            self.assertFalse(matches(changed,self.summary,1,self.file))

if __name__=='__main__':unittest.main()
