import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,mapping
from architecture_audit import fill_coverage,hatch_coverage


def data():
    return {'summary':{'mm_per_pdf_point':1},'monolith':[], 'masonry':[],
        'insulation':[],'cladding':[],'compound_stacks':[],
        'compound_boards':[],'compound_core':[],'unresolved_hatches':[]}


class ArchitectureAuditTests(unittest.TestCase):
    def test_unknown_hatched_fill_is_reported_without_inventing_material(self):
        active=data();active['monolith']=[{'source_path':1,'geometry':mapping(box(0,0,100,100))}]
        fills=[{'source_path':1,'fill':[.753]*3,'geometry':mapping(box(0,0,100,100))},
            {'source_path':2,'fill':[1]*3,'geometry':mapping(box(200,0,300,100))}]
        hatches=[{'source_path':10+i,'part':0,'points':[(210,y),(290,y)]}for i,y in enumerate((20,40))]
        result=fill_coverage(active,fills,hatches)
        self.assertEqual(result['missing_monolith_source_paths'],[])
        self.assertEqual(len(result['unassigned_hatched_white_fills']),1)
        self.assertIsNone(result['unassigned_hatched_white_fills'][0]['material'])
        self.assertFalse(result['independent_semantic_completeness_confirmed'])

    def test_audit_accounts_for_hatch_ink_inside_already_recognized_monolith(self):
        active=data();active['monolith']=[{'source_path':1,'geometry':mapping(box(0,0,100,100))}]
        result=hatch_coverage(active,[{'source_path':10,'part':0,'points':[(10,50),(90,50)]}])
        self.assertEqual(result['covered_ink_fraction'],1)
        self.assertEqual(result['reportable_pieces_over_1mm'],0)
        self.assertFalse(result['ink_length_is_wall_quantity'])

    def test_source_hatch_tip_does_not_create_an_extra_wall(self):
        active=data();active['masonry']=[{'source_path':1,'geometry':mapping(box(0,0,100,100))}]
        result=hatch_coverage(active,[{'source_path':10,'part':0,'points':[(95,50),(103,50)]}])
        self.assertEqual(result['reportable_pieces_over_1mm'],1)
        row=result['residual_groups'][0]
        self.assertIsNone(row['material']);self.assertFalse(row['generated_wall_geometry'])
        self.assertEqual(row['source_parts'],[{'source_path':10,'part':0}])
        self.assertEqual(row['status'],'hatch_tips_outside_fill_require_review')


if __name__=='__main__':unittest.main()
