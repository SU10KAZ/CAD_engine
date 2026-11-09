import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from shapely.geometry import box,LineString
from pdf_graphics_state import states,fill_region,clip_strokes


class Page:
    rotation_matrix=p.fitz.Identity
    def __init__(self,rows):self.rows=rows
    def get_drawings(self,extended=False):assert extended;return self.rows


def rect(x0,y0,x1,y1):return('re',p.fitz.Rect(x0,y0,x1,y1),1)
def clip(level,items,even_odd=False):return{'type':'clip','level':level,'items':items,'even_odd':even_odd,'closePath':False}
def fill(level,seqno):return{'type':'f','level':level,'seqno':seqno,'items':[rect(0,0,100,100)]}


class PdfClipTests(unittest.TestCase):
    def test_actual_clip_hole_is_not_its_scissor_bounding_rectangle(self):
        page=Page([clip(0,[rect(0,0,100,100),rect(20,20,80,80)],True),fill(1,1)])
        g,e=fill_region(page,0,box(0,0,100,100))
        self.assertEqual(g.area,6400);self.assertFalse(g.covers(box(30,30,40,40)))
        self.assertFalse(e['scissor_bbox_used_as_geometry'])

    def test_nested_clips_intersect_and_sibling_or_parent_scope_ends(self):
        page=Page([clip(0,[rect(0,0,80,100)]),clip(1,[rect(0,0,100,30)]),fill(2,0),
            fill(1,1),clip(0,[rect(90,0,100,100)]),fill(1,2),fill(0,3)])
        areas=[fill_region(page,i,box(0,0,100,100))[0].area for i in range(4)]
        self.assertEqual(areas,[2400,8000,1000,10000])

    def test_clipped_stroke_exports_only_original_ink_without_new_boundary(self):
        page=Page([clip(0,[rect(0,0,100,100),rect(20,20,80,80)],True),fill(1,0)])
        rows=clip_strokes(page,0,[{'part':7,'points':[(-10,50),(110,50)],'closed':False}])
        self.assertEqual(len(rows),2);self.assertNotEqual(rows[0]['part'],rows[1]['part'])
        self.assertEqual(sum(LineString(r['points']).length for r in rows),40)
        self.assertTrue(all(r['source_clip_evidence']['native_part']==7 for r in rows))
        self.assertTrue(all(not r['source_clip_evidence']['new_clip_boundary_stroked']for r in rows))

    def test_fully_visible_native_geometry_is_preserved_verbatim(self):
        page=Page([clip(0,[rect(0,0,100,100)]),fill(1,0)])
        g=box(10,10,90,90);out,e=fill_region(page,0,g)
        self.assertIs(out,g);self.assertIsNone(e)
        row={'part':1,'points':[(10,10),(90,90)],'closed':False}
        self.assertIs(clip_strokes(page,0,[row])[0],row)
