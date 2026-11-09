import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box, LineString, mapping, shape
from shapely.ops import unary_union
from source_architectural_review import reconcile, native_ink, core_digest, open_review_scope, CANDIDATES, REFERENCES


def proposal(g):
    return {'source_path':1,'native_component_index':0,'native_geometry':mapping(g),
            'evidence_variant':'short','source_hatch_parts':[[11,0]],'source_boundary_parts':[[10,0]]}


def core(g=None):
    return {'summary':{'mm_per_pdf_point':1,'dataset_id':'old','engine_manifest_sha256':'old'},
            'monolith':[],'masonry':[]if g is None else[{'source_path':2,'geometry':mapping(g)}],
            'insulation':[],'door_assemblies':[{'id':'real-door','opening':{'geometry':mapping(box(40,0,60,10))}}]}


class SourceReviewOwnership(unittest.TestCase):
    def test_partial_coverage_is_reference_without_body_or_cut_edges(self):
        g=box(0,0,100,100);old=core(box(0,0,60,100));before=copy.deepcopy(old)
        result=reconcile([proposal(g)],{},old,[],pdf_page=1,source_sha256='source')
        self.assertEqual(result[CANDIDATES],[])
        row=result[REFERENCES][0];self.assertEqual(row['ownership'],'partial_reference')
        self.assertIsNone(row['geometry']);self.assertEqual(row['display_native_ink'],[])
        self.assertEqual(shape(row['uncovered_geometry']).symmetric_difference(box(60,0,100,100)).area,0)
        self.assertEqual(old,before)

    def test_fully_covered_native_has_one_reference_no_duplicate_body(self):
        g=box(0,0,100,100);result=reconcile([proposal(g)],{},core(g),[],pdf_page=1,source_sha256='source')
        row=result[REFERENCES][0];self.assertEqual(row['ownership'],'reference_only')
        self.assertIsNone(row['geometry']);self.assertEqual(result[CANDIDATES],[])

    def test_full_new_component_draws_real_ink_not_its_missing_cap(self):
        g=box(0,0,100,100);row=proposal(g)
        strokes=[{'source_path':10,'part':0,'points':[(0,0),(0,100),(100,100)]},
                 {'source_path':11,'part':0,'points':[(-10,20),(110,80)]}]
        result=reconcile([row],{},core(),strokes,pdf_page=1,source_sha256='source')
        new=result[CANDIDATES][0];self.assertEqual(new['ownership'],'full_new_native')
        self.assertEqual(shape(new['geometry']).symmetric_difference(g).area,0)
        ink_union=unary_union([LineString(q['points'])for q in new['display_native_ink']])
        self.assertEqual({q['source_path']for q in new['display_native_ink']},{10,11})
        self.assertEqual(ink_union.intersection(LineString([(100,0),(100,100)])).length,0)
        self.assertEqual(ink_union.intersection(LineString([(0,0),(100,0)])).length,0)
        for ink in new['display_native_ink']:
            self.assertFalse(ink['new_closing_edge'])
            self.assertLess(LineString(ink['points']).difference(LineString(ink['source_part_points'])).length,1e-9)
        self.assertFalse(new['export_to_masonry']);self.assertIsNone(new['material'])

    def test_review_scope_excludes_resolved_and_never_cuts_native_component(self):
        rows=[proposal(box(0,0,100,100)),{**proposal(box(1000,0,1100,100)),'source_path':2}]
        issues=[{'id':'open','status':'open','bbox_pdf_display_pt':[20,20,30,30]},
                {'id':'closed','status':'resolved','bbox_pdf_display_pt':[1000,0,1100,100]}]
        selected=open_review_scope(rows,issues)
        self.assertEqual(len(selected),1);self.assertEqual(selected[0]['native_geometry'],rows[0]['native_geometry'])
        self.assertEqual(selected[0]['open_review_issue_ids'],['open'])

    def test_core_digest_ignores_only_explicit_review_and_revision_fields(self):
        old=core();new=copy.deepcopy(old);new['summary']['dataset_id']='new'
        new[CANDIDATES]=[proposal(box(0,0,100,100))]
        self.assertEqual(core_digest(old),core_digest(new))
        new['door_assemblies'][0]['id']='different-door';self.assertNotEqual(core_digest(old),core_digest(new))

    def test_partial_reference_keeps_source_identity_and_unknown_flags(self):
        result=reconcile([proposal(box(0,0,100,100))],{},core(box(0,0,10,100)),[],pdf_page=7,source_sha256='exact-source')
        row=result[REFERENCES][0]
        self.assertEqual((row['pdf_page'],row['source_path'],row['native_component_index']),(7,1,0))
        self.assertEqual(row['source_pdf_sha256'],'exact-source')
        for flag in ('material_confirmed','engineer_approved','quantity_release_allowed','export_to_masonry'):
            self.assertIs(row[flag],False)


if __name__=='__main__':unittest.main()
