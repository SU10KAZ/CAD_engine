import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from review_user_state import effective_errors,effective_review,valid_status_update


def group():
    patch={'schema':'ar-user-review-status-override-v1','issue_id':'one','recorded_at':'2026-11-06T14:00:00Z',
           'source_pdf_sha256':'source','pdf_page':1,'view':1,'original_review_sha256':'base',
           'fields':{'status':'resolved'},'status_only':True,'record_sha256':'a'*64,
           'engineer_acceptance':False,'quantity_release_allowed':False}
    return {'source_sha256':'source','pdf_page':1,'view':1,'user_review_revision':{'export_sha256':'base'},
            'errors':[{'id':'one','status':'open','comment':'keep','bbox':[1,2,3,4],'origin':'keep','updated_at':'2026-11-06T13:00:00Z'},
                      {'id':'two','status':'open','updated_at':'2026-11-06T13:00:00Z'}],
            'user_status_updates':[patch]}


class UserStatusState(unittest.TestCase):
    def test_status_only_changes_one_field_and_preserves_immutable_base(self):
        g=group();before=copy.deepcopy(g);rows=effective_errors(g)
        self.assertEqual(rows[0],{**g['errors'][0],'status':'resolved'});self.assertEqual(rows[1],g['errors'][1]);self.assertEqual(g,before)

    def test_unmatched_source_or_nonstatus_payload_rejected(self):
        g=group();patch=g['user_status_updates'][0]
        self.assertFalse(valid_status_update(patch,'different',1,1,'base'))
        patch['fields']['comment']='overwrite';self.assertEqual(effective_errors(g),g['errors'])

    def test_future_priority_uses_latest_status_without_mutating_old_export(self):
        g=group();review={k:g[k]for k in('source_sha256','pdf_page','view')};review['errors']=copy.deepcopy(g['errors']);before=copy.deepcopy(review)
        self.assertEqual(effective_review(review,[g],'base')['errors'][0]['status'],'resolved');self.assertEqual(review,before)
        self.assertEqual(effective_review(review,[g],'different'),review)

    def test_later_complete_user_record_has_priority_over_older_status_patch(self):
        g=group();g['errors'][0]['updated_at']='2026-11-07T00:00:00Z';self.assertEqual(effective_errors(g),g['errors'])


if __name__=='__main__':unittest.main()
