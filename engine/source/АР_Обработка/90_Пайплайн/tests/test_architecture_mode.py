import sys
import unittest
import tempfile
import json
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box
from architecture_pass import without_finishes,apply_review_hypotheses
from construction_sequence import build_sequence


class ArchitectureModeTests(unittest.TestCase):
    def test_accepted_architecture_cannot_be_overwritten_by_another_pass(self):
        import architecture_pass as arch
        temporary_root=(pipeline.PROJECT/'_work').resolve()
        with tempfile.TemporaryDirectory(dir=temporary_root)as folder:
            root=Path(folder).resolve()
            self.assertTrue(root.is_relative_to(temporary_root))
            record=root/'07_Проверки/Приемка_узлов.json'
            record.parent.mkdir();record.write_text(json.dumps({'accepted_nodes':24}),encoding='utf-8')
            before=record.read_bytes()
            with patch.object(arch,'OUT',root),patch.object(arch.plan_layers,'analyze')as recognize:
                with self.assertRaisesRegex(RuntimeError,'Reviewed architecture is immutable'):arch.main()
                recognize.assert_not_called()
            self.assertEqual(record.read_bytes(),before)

    def test_cached_finish_geometry_cannot_leak_into_active_architecture(self):
        source={'summary':{'common_finish':{'inferred_returns':36}},'monolith':[{'id':'wall'}],
            'plaster':[{'geometry':'old'}],'plaster_returns':[{'id':'old'}],
            'common_finish_paths':[{'id':'old'}],'common_finish_surfaces':[{'id':'old'}],
            'finish_detection':{'classified':['old']},'thin_candidates':[{'id':'raw'}],
            'thin_contours':[{'id':'finish_filtered'}]}
        active=without_finishes(source)
        self.assertNotIn('plaster',active)
        self.assertNotIn('common_finish_paths',active)
        self.assertNotIn('common_finish',active['summary'])
        self.assertEqual(active['thin_contours'],[{'id':'raw'}])
        self.assertEqual(active['monolith'],source['monolith'])
        self.assertIn('plaster',source)
        active['monolith'][0]['id']='changed'
        self.assertEqual(source['monolith'][0]['id'],'wall')

    def test_architecture_dependencies_skip_finish_stages_without_dangling_edges(self):
        graph=build_sequence({},mode='architecture')
        order=graph['recognition_order']
        self.assertNotIn('substrates',order);self.assertNotIn('finish_junctions',order)
        self.assertLess(order.index('infill'),order.index('openings'))
        self.assertLess(order.index('openings'),order.index('verification'))
        self.assertLess(order.index('assembly_layers'),order.index('verification'))
        self.assertEqual(set(graph['assemblies']),{'facade','c112_partition'})
        self.assertNotIn('finish_contract',graph)
        self.assertFalse(graph['quantity_release_allowed'])
        self.assertFalse(any(q['layer']in ('plaster','common_finish_paths')for q in graph['layer_contracts']))

    def test_reviewer_hypothesis_is_local_and_does_not_assert_product_type(self):
        panel=lambda id,x:{'source_path':id,'points':list(box(x,0,x+10,100).exterior.coords)}
        data={'cladding':[panel(1,0),panel(2,1000)]}
        apply_review_hypotheses(data,[{'node_id':'test','crop':[-1,-1,11,101]}])
        self.assertEqual([q['source_path']for q in data['facade_review_candidates']],[1])
        candidate=data['facade_review_candidates'][0]
        self.assertEqual(candidate['category_status'],'requires_review')
        self.assertIsNone(candidate['material'])
        self.assertEqual(len(data['cladding']),2)
        apply_review_hypotheses(data,[])
        self.assertEqual(data['facade_review_candidates'],[])


if __name__=='__main__':unittest.main()
