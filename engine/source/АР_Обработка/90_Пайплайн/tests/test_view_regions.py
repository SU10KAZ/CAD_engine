import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from view_regions import reference_regions,structural_fill_region


class ViewRegionTests(unittest.TestCase):
    def test_reference_coordinates_require_same_source_and_are_copied(self):
        data=[{'pdf_page':57,'view':1,'source_sha256':'a','input_fixed_to_baseline':True,'crop':[0,0,10,10]}]
        self.assertEqual(reference_regions(57,'b',data),[])
        self.assertEqual(reference_regions(58,'a',data),[])
        result=reference_regions(57,'a',data);result[0]['crop'][0]=99
        self.assertEqual(data[0]['crop'][0],0)

    def test_material_extent_keeps_detached_upper_structure_and_excludes_legend(self):
        doc=p.fitz.open();page=doc.new_page(width=1000,height=800)
        drawings=[{'type':'f','fill':(.753,.753,.753),'rect':p.fitz.Rect(100+i*10,100,104+i*10,500)}for i in range(8)]
        drawings.append({'type':'f','fill':(.753,.753,.753),'rect':p.fitz.Rect(520,650,540,680)})
        heading=[{'text':'Условные обозначения','bbox':[600,600,800,620]}]
        with patch.object(p,'native_spans',return_value=heading):result=structural_fill_region(page,drawings)
        self.assertEqual(result['core'],[100,100,174,500])
        self.assertEqual(result['source_structural_fills'],8)
        self.assertEqual(result['legend_symbol_source_paths_excluded'],[8])
        self.assertFalse(result['approved']);doc.close()


if __name__=='__main__':unittest.main()
