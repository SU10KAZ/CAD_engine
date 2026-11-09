"""Active provenance aliases must survive before physical coalescing."""
import copy,unittest
from unittest.mock import patch
from shapely.geometry import LineString
import architecture_transfer as at
from source_profile_connections import runtime as r,physical_inventory as inventory
from scene_test_utils import scene_for

def setup():
    b={'source_sha256':'a'*64,'pdf_page':1,'source_view':1,'crop_pdf_display_pt':[0.,0.,100.,100.],
       'mm_per_pdf_point':1.,'calibration_status':'partial','family':r.FAMILY}
    part={'source_path':1,'part':0,'points':[[0.,0.],[10.,0.]]}
    q=r.PreparedConnections(b,{'accepted':[{'profile_components':['A','B'],'parts':[part]}],'audits':[]},
        [part,{'source_path':2,'part':0,'points':[[0.,0.],[10.,0.]]}],[],{})
    d={'summary':{k:v for k,v in b.items() if k!='family'},'user_issues':[{'id':'keep','status':'open'}]}
    for field,owner,role in [('wall_contours','WALL_OLD','wall-role'),('window_profiles','PROFILE_OLD','profile-role')]:
        d[field]=[{'source_path':2,'part':0,'points':[[0.,0.],[10.,0.]],'owners':[owner],'role':role,'id':owner}]
    return d,q

def length(rows):return sum(LineString(row['points']).length for row in rows)

class AliasEligibilityTests(unittest.TestCase):
    def check_one_active(self,disabled,reverse=False,reverse_data=False):
        d,q=setup();before=copy.deepcopy(d)
        if reverse_data:d=dict(reversed(list(d.items())))
        s=scene_for(d);del at.fp.STYLES[disabled]
        active='window_profiles' if disabled=='walls' else 'wall_contours'
        owner='PROFILE_OLD' if disabled=='walls' else 'WALL_OLD'
        role='profile-role' if disabled=='walls' else 'wall-role'
        fields=tuple(reversed(inventory.LINE_FIELDS)) if reverse else inventory.LINE_FIELDS
        with patch.object(inventory,'LINE_FIELDS',fields):a=r.attach_to_data(d,q,scene=s)
        self.assertEqual(d,before)
        self.assertEqual(length(a['source_profile_panel_references']),10)
        self.assertEqual(length(a['source_profile_panel_review_parts']),0)
        self.assertEqual(length(a['source_profile_panel_render_covered_intervals']),0)
        for row in a['source_profile_panel_references']:
            self.assertEqual(row['display_owner']['owners'],[owner])
            self.assertEqual(row['display_owner']['input_role'],role)
            self.assertEqual({ref['source_path'] for ref in row['references']},{1,2})
        self.assertEqual(a['source_profile_connection_review']['physical_inventory_rows'],{active:1})
        self.assertEqual(a['user_issues'],before['user_issues'])
    def test_inactive_first_alias_does_not_consume_active_owner(self):self.check_one_active('walls')
    def test_reverse_disabled_layer_control(self):self.check_one_active('profiles')
    def test_reversed_field_enumeration_keeps_active_owner(self):
        for key in ['walls','profiles']:self.check_one_active(key,True)
    def test_reversed_input_dictionary_keeps_active_owner(self):
        for key in ['walls','profiles']:self.check_one_active(key,False,True)
    def test_all_inactive_aliases_are_neither_owner_nor_proxy(self):
        d,q=setup();s=scene_for(d)
        for key in ['walls','profiles']:del at.fp.STYLES[key]
        a=r.attach_to_data(d,q,scene=s)
        self.assertEqual(length(a['source_profile_panel_review_parts']),10)
        self.assertFalse(a['source_profile_panel_references']);self.assertFalse(a['source_profile_panel_render_covered_intervals'])
    def test_active_aliases_keep_all_owner_role_associations(self):
        for reverse in [False,True]:
            d,q=setup();s=scene_for(d)
            fields=tuple(reversed(inventory.LINE_FIELDS)) if reverse else inventory.LINE_FIELDS
            with patch.object(inventory,'LINE_FIELDS',fields):a=r.attach_to_data(d,q,scene=s)
            self.assertEqual(length(a['source_profile_panel_references']),10)
            self.assertFalse(a['source_profile_panel_review_parts']);self.assertFalse(a['source_profile_panel_render_covered_intervals'])
            for row in a['source_profile_panel_references']:
                self.assertEqual(set(row['display_owner']['owners']),{'WALL_OLD','PROFILE_OLD'})
                self.assertEqual(set(row['display_owner']['input_roles']),{'wall-role','profile-role'})
            proof=a['source_profile_connection_review']['active_native_alias_provenance']
            self.assertEqual(len(proof),1)
            aliases=proof[0]['physical_alias_records']
            self.assertEqual({(x['owners'][0],x['role'],x['id']) for x in aliases},
                {('WALL_OLD','wall-role','WALL_OLD'),('PROFILE_OLD','profile-role','PROFILE_OLD')})
            self.assertEqual({e['layer'] for x in aliases for e in x['actual_scene_entities']},{'walls','profiles'})
    def test_direction_and_role_lists_preserved(self):
        d,q=setup();d['window_profiles'][0]['points'].reverse();d['window_profiles'][0]['roles']=['frame','context']
        s=scene_for(d);del at.fp.STYLES['walls'];a=r.attach_to_data(d,q,scene=s)
        for row in a['source_profile_panel_references']:
            self.assertEqual(row['display_owner']['owners'],['PROFILE_OLD'])
            self.assertEqual(row['display_owner']['input_roles'],['frame','context'])
            for ref in row['references']:
                self.assertEqual(sorted(ref['source_parameters_at_output_endpoints']),[0.,1.])

if __name__=='__main__':unittest.main()
