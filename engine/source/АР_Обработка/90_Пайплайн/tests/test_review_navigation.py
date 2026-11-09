import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from review_navigation import completed_target,review_target

class ReviewNavigationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3]/'_work/doors28/swing')
        self.project=Path(self.temp.name);self.old=self.project/'old';self.new=self.project/'new'
        self.old.mkdir();self.new.mkdir()
        self.oldjob=self.make(self.old,'old-data')
        self.job=self.make(self.new,'new-data')
        self.previous=completed_target(self.project,self.old,self.oldjob,'old')
        self.job['previous_completed_review']=self.previous
    def tearDown(self):self.temp.cleanup()
    def make(self,root,dataset):
        folder=root/'VIEW';folder.mkdir()
        for name in('Проверка_ошибок.html','Геометрия.json.gz','План_кандидаты.dxf'):(folder/name).write_text('test',encoding='utf-8')
        return {'folder':'VIEW','error_review_report':'VIEW/Проверка_ошибок.html','dataset_id':dataset,
            'status':'needs_review','final_report_ready':True,'preview_report':'VIEW/Предварительно.html'}
    def test_ready_current_view_wins_independent_of_other_views(self):
        target=review_target(self.project,self.new,self.job,'new')
        self.assertEqual(target['dataset_id'],'new-data');self.assertFalse(target['previous_completed'])
    def test_incomplete_current_uses_previous_finished_view(self):
        self.job.update(status='running',final_report_ready=False)
        target=review_target(self.project,self.new,self.job,'new')
        self.assertTrue(target['previous_completed']);self.assertEqual(target['dataset_id'],'old-data')
        self.assertTrue(target['project_relative_path'].startswith('old/'))
    def test_preview_and_partial_export_are_never_targets(self):
        self.job.update(status='running',final_report_ready=False);self.job.pop('previous_completed_review')
        self.assertIsNone(review_target(self.project,self.new,self.job,'new'))
    def test_ready_flag_does_not_override_missing_CAD(self):
        (self.new/'VIEW/План_кандидаты.dxf').unlink()
        self.assertTrue(review_target(self.project,self.new,self.job,'new')['previous_completed'])
    def test_error_job_cannot_expose_its_partial_export(self):
        self.job['status']='error'
        self.assertEqual(review_target(self.project,self.new,self.job,'new')['dataset_id'],'old-data')
    def test_missing_previous_file_is_not_linked(self):
        self.job.update(status='running',final_report_ready=False)
        (self.old/'VIEW/Проверка_ошибок.html').unlink()
        self.assertIsNone(review_target(self.project,self.new,self.job,'new'))
    def test_source_dataset_and_input_are_not_rebound(self):
        import copy
        before=copy.deepcopy(self.job);review_target(self.project,self.new,self.job,'new')
        self.assertEqual(self.job,before);self.assertEqual(self.previous['dataset_id'],'old-data')

if __name__=='__main__':unittest.main()
