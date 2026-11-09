import copy,importlib.util,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('candidate_glazing_review',Path(__file__).resolve().parents[1]/'glazing_review.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)

class ViewerModel(unittest.TestCase):
 def row(self,owner='a'):return {'points':[[0,0],[1,0]],'owners':[owner]}
 def test_legacy_raw_only_stays_unclassified(self):
  r=self.row();m=v.model({'profiles':[r]});self.assertEqual(m['profiles'],[r]);self.assertEqual(m['glazing'],[])
 def test_window_only_semantics_suppress_raw(self):
  r=self.row();m=v.model({'profiles':[r,r],'window_profiles':[r]});self.assertEqual(m['profiles'],[]);self.assertEqual(m['glazing'],[r])
 def test_ground_floor_only_semantics_suppress_raw(self):
  r=self.row();m=v.model({'profiles':[r,r],'ground_floor_glazing_profiles':[r]});self.assertEqual(m['profiles'],[]);self.assertEqual(m['glazing'],[r])
 def test_stepped_only_semantics_suppress_raw(self):
  r=self.row();m=v.model({'profiles':[r,r],'stepped_glazing_profiles':[r]});self.assertEqual(m['profiles'],[]);self.assertEqual(m['glazing'],[r])
 def test_any_explicitly_empty_semantic_field_suppresses_raw(self):
  for key in ('window_profiles','ground_floor_glazing_profiles','stepped_glazing_profiles'):
   with self.subTest(key=key):
    m=v.model({'profiles':[self.row()],key:[]});self.assertEqual(m['profiles'],[]);self.assertEqual(m['glazing'],[])
 def test_all_semantic_classes_keep_exact_rows_and_order(self):
  rows=[self.row(str(i)) for i in range(3)];m=v.model(dict(zip(('window_profiles','ground_floor_glazing_profiles','stepped_glazing_profiles'),[[r] for r in rows])));self.assertEqual(m['glazing'],rows)
 def test_display_shared_empty_is_authoritative(self):
  r=self.row();self.assertEqual(v.model({'shared':[r],'display_shared':[]})['shared'],[]);self.assertEqual(v.model({'shared':[r]})['shared'],[r])
 def test_subsystem_screens_and_input_are_unchanged(self):
  r=self.row();d={'window_profiles':[r],'facade_subsystem_profiles':[r],'screens':[r],'shared':[r],'display_shared':[]};before=copy.deepcopy(d);m=v.model(d);self.assertEqual(d,before);self.assertEqual(m['subsystem'],[r]);self.assertEqual(m['screens'],[r]);self.assertEqual(m['shared'],[])
 def test_camera_marks_do_not_create_physical_geometry(self):
  marks=v.focus_marks([self.row()],1);self.assertEqual(len(marks),1);self.assertTrue(marks[0]['camera_only']);self.assertFalse(marks[0]['window_unit_confirmed'])
 def test_unproved_panel_cannot_be_rendered(self):
  with self.assertRaises(ValueError):v.model({'source_profile_panel_review_parts':[self.row()]})
 def test_proved_unknown_panel_stays_separate_from_windows(self):
  r={**self.row(),'native_ink_only':True,'invented_closing_edges':False};m=v.model({'source_profile_panel_review_parts':[r]});self.assertEqual(m['glazing'],[]);self.assertIn('panel-candidates',v.extra_groups(m));self.assertIn('checked',v.extra_controls(m))

if __name__=='__main__':unittest.main(verbosity=2)
