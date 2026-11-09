"""Supported reference schemas share identity without losing native restrictions."""
import copy,itertools,unittest
from unittest.mock import patch
import architecture_transfer as at
from source_profile_connections import runtime as r,physical_inventory as inv,actual_scene
from source_profile_connections.ownership import OwnershipBlocked
from scene_test_utils import scene_for
from test_source_profile_aliases import setup,length

FORMS=('direct','references','parts_sequence','parts_dictionary')

def assign(row,form,ref=None):
    ref=copy.deepcopy(ref or {'source_path':2,'part':0})
    for key in list(row):
        if key.startswith('source_') or key in ('part','native_interval_t'):del row[key]
    if form=='direct':row.update(ref)
    elif form=='references':row['source_references']=[ref]
    elif form=='parts_dictionary':row['source_parts']=[ref]
    else:
        assert set(ref)=={'source_path','part'}
        row['source_parts']=[[ref['source_path'],ref['part']]]

class ReferenceFormTests(unittest.TestCase):
    def test_all_supported_forms_have_same_identity(self):
        identities=[]
        for form in FORMS:
            row={};assign(row,form);identities.append(inv.source_reference_identity(row))
        self.assertTrue(identities[0]);self.assertTrue(all(x==identities[0] for x in identities))

    def test_mixed_forms_reversal_and_active_order(self):
        for left,right,reverse,enumeration,disabled in itertools.product(FORMS,FORMS,[False,True],[False,True],[None,'walls','profiles']):
            with self.subTest(left=left,right=right,reverse=reverse,enumeration=enumeration,disabled=disabled):
                d,q=setup();assign(d['wall_contours'][0],left);assign(d['window_profiles'][0],right)
                if reverse:d['window_profiles'][0]['points'].reverse()
                before=copy.deepcopy(d);s=scene_for(d)
                if disabled:del at.fp.STYLES[disabled]
                fields=tuple(reversed(inv.LINE_FIELDS)) if enumeration else inv.LINE_FIELDS
                with patch.object(inv,'LINE_FIELDS',fields):a=r.attach_to_data(d,q,scene=s)
                self.assertEqual(d,before);self.assertEqual(length(a['source_profile_panel_references']),10)
                self.assertFalse(a['source_profile_panel_review_parts']);self.assertFalse(a['source_profile_panel_render_covered_intervals'])
                expected=({'WALL_OLD','PROFILE_OLD'} if disabled is None else {'PROFILE_OLD'} if disabled=='walls' else {'WALL_OLD'})
                self.assertEqual(set(a['source_profile_panel_references'][0]['display_owner']['owners']),expected)
                self.assertEqual({ref['source_path'] for ref in a['source_profile_panel_references'][0]['references']},{1,2})

    def test_raw_reference_forms_and_role_associations_retained(self):
        d,q=setup();assign(d['wall_contours'][0],'direct');assign(d['window_profiles'][0],'parts_sequence')
        before=copy.deepcopy(d);s=scene_for(d);a=r.attach_to_data(d,q,scene=s)
        aliases=a['source_profile_connection_review']['active_native_alias_provenance'][0]['physical_alias_records']
        self.assertEqual(len(aliases),2)
        for alias in aliases:
            row=before[alias['logical_layer']][0]
            raw={key:value for key,value in row.items() if key.startswith('source_') or key in ('part','native_interval_t')}
            self.assertEqual(alias['raw_source_binding'],raw)
            self.assertEqual((alias['id'],alias['owners'],alias['role']),(row['id'],row['owners'],row['role']))
            self.assertTrue(alias['actual_scene_entities'])

    def test_reference_sets_ignore_only_order_and_exact_duplicates(self):
        first={'source_references':[{'source_path':2,'part':0},{'source_path':3,'part':0},{'source_path':2,'part':0}]}
        second={'source_parts':[[3,0],[2,0]]}
        self.assertEqual(inv.source_reference_identity(first),inv.source_reference_identity(second))
        third={'source_parts':[[2,0]]}
        self.assertNotEqual(inv.source_reference_identity(first),inv.source_reference_identity(third))

    def blocked(self,left_ref,right_ref,source_extra=None):
        d,q=setup();assign(d['wall_contours'][0],'direct',left_ref);assign(d['window_profiles'][0],'references',right_ref)
        if source_extra:q.source_strokes.extend(source_extra)
        before=copy.deepcopy(d);s=scene_for(d);native=actual_scene.native_inventory(d,actual_scene.capture(s))
        self.assertEqual(sum(map(len,native.values())),2)
        with self.assertRaises(OwnershipBlocked):r.attach_to_data(d,q,scene=s)
        self.assertEqual(d,before)

    def test_different_source_and_part_claims_are_not_coalesced(self):
        for ref in [{'source_path':3,'part':0},{'source_path':2,'part':1}]:
            self.blocked({'source_path':2,'part':0},ref,[{**ref,'points':[[0.,0.],[10.,0.]]}])

    def test_explicit_source_segments_are_not_widened_to_whole_part(self):
        self.blocked({'source_path':2,'part':0},{'source_path':2,'part':0,'source_segment':0})
        d,q=setup();q.source_strokes[1]['points'].append([0.,0.])
        assign(d['wall_contours'][0],'direct',{'source_path':2,'part':0,'source_segment':0})
        assign(d['window_profiles'][0],'parts_dictionary',{'source_path':2,'part':0,'source_segment':1})
        s=scene_for(d)
        with self.assertRaises(OwnershipBlocked):r.attach_to_data(d,q,scene=s)

    def test_declared_subspan_restrictions_are_not_dropped(self):
        for key in inv.DIRECT_INTERVAL_FIELDS:
            self.blocked({'source_path':2,'part':0,key:[.2,.8]},{'source_path':2,'part':0,key:[.3,.8]})

    def test_directed_restrictions_remain_distinct_and_raw(self):
        a={'source_path':2,'part':0,'source_parameters_at_output_endpoints':[0.,1.]}
        b={'source_references':[{'source_path':2,'part':0,'source_parameters_at_output_endpoints':[1.,0.]}]}
        self.assertNotEqual(inv.source_reference_identity(a),inv.source_reference_identity(b))

    def test_same_id_different_restrictions_inside_one_row_are_not_discarded(self):
        a={'source_references':[{'source_path':2,'part':0,'source_parameter_interval':[.2,.8]},
            {'source_path':2,'part':0,'source_parameter_interval':[.3,.8]}]}
        b={'source_references':[a['source_references'][0]]}
        self.assertEqual(len(inv.source_reference_identity(a)),2)
        self.assertNotEqual(inv.source_reference_identity(a),inv.source_reference_identity(b))

    def test_equivalent_segment_and_subspan_forms_keep_actual_partial_ownership(self):
        for key in [None,*inv.DIRECT_INTERVAL_FIELDS]:
            d,q=setup();ref={'source_path':2,'part':0,'source_segment':0}
            if key:ref[key]=[.2,.8]
            assign(d['wall_contours'][0],'direct',ref);assign(d['window_profiles'][0],'parts_dictionary',ref)
            for field in ['wall_contours','window_profiles']:d[field][0]['points']=[[2.,0.],[8.,0.]]
            before=copy.deepcopy(d);s=scene_for(d);a=r.attach_to_data(d,q,scene=s)
            self.assertEqual(d,before);self.assertEqual(length(a['source_profile_panel_references']),6)
            self.assertEqual(length(a['source_profile_panel_review_parts']),4);self.assertFalse(a['source_profile_panel_render_covered_intervals'])
            self.assertEqual(set(a['source_profile_panel_references'][0]['display_owner']['owners']),{'WALL_OLD','PROFILE_OLD'})

if __name__=='__main__':unittest.main()
