import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
from wall_review import revision_spans,parallel_finish_candidates


class SourcePage:
    rotation_matrix=p.fitz.Identity
    def __init__(self,drawings,spans=()):self.drawings=drawings;self.spans=spans
    def get_drawings(self):return self.drawings
    def get_text(self,format):return {'blocks':[{'lines':[{'spans':self.spans}]}]}


class WallReviewTests(unittest.TestCase):
    def test_red_text_requires_actual_crossing_strike_geometry(self):
        span={'text':'old requirement','bbox':(0,0,100,12),'color':0xff0000}
        page=SourcePage([], [span])
        self.assertEqual(revision_spans(page)[0]['visual_status'],'not_struck_out')
        page.drawings=[{'type':'f','fill':(1,0,0),'rect':p.fitz.Rect(0,7,100,7.6)}]
        evidence=revision_spans(page)[0]
        self.assertEqual(evidence['visual_status'],'struck_out')
        self.assertEqual(evidence['strike_source_paths'],[0])

    def test_adjacent_20mm_line_stays_unidentified_not_automatic_plaster(self):
        d={'type':'s','color':(0,0,0),'width':.24,'dashes':'[] 0','closePath':False,
           'rect':p.fitz.Rect(0,-20,1200,-20),'items':[('l',p.fitz.Point(0,-20),p.fitz.Point(1200,-20))]}
        page=SourcePage([d]);case={'bbox_pdf_display_pt':[0,0,1200,100]}
        result=parallel_finish_candidates(page,[d],case,1,set())
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['gap_mm'],20)
        self.assertEqual(result[0]['material'],'unidentified')
        self.assertEqual(parallel_finish_candidates(page,[d],case,1,{0}),[])

    def test_facade_corner_keeps_both_cladding_directions_after_rotation(self):
        from facade_cladding import match_panels
        from shapely.geometry import box,LineString
        from shapely.affinity import rotate,scale
        fills=[(1,box(-55,0,0,650),(.32,.35,.36)),
               (2,box(0,0,400,55),(.32,.35,.36)),
               (3,box(700,500,1100,555),(.32,.35,.36)),
               (4,box(-55,0,0,650),(1,1,1)),
               (5,box(-55,0,0,650),(.753,.753,.753))]
        insulation=[[(15,y),(180,y)]for y in(100,250,400,600)]+[[(x,70),(x,200)]for x in(40,150,270,380)]
        profile=LineString([(-55,0),(-55,650)])
        for angle in (0,90,37):
            for mirror in (1,-1):
                def transform(shape):return rotate(scale(shape,xfact=mirror,yfact=1,origin=(0,0)),angle,origin=(0,0))
                candidates=[{'source_path':sid,'points':list(transform(shape).exterior.coords),'fill':fill}for sid,shape,fill in fills]
                ins=[list(transform(LineString(points)).coords)for points in insulation]
                matches=match_panels(candidates,ins,[list(transform(profile).coords)],1)
                self.assertEqual({item['source_path']for item in matches},{1,2})

    def test_short_180mm_insert_uses_full_geometry_and_rejects_unrelated_fill(self):
        import copy
        from facade_cladding import match_panels,TEMPLATE
        from shapely.geometry import box
        candidates=[{'source_path':sid,'points':list(shape.exterior.coords),'fill':(.32,.35,.36)}
                    for sid,shape in [(1,box(0,0,400,55)),(2,box(420,0,600,55)),(3,box(800,0,980,55))]]
        insulation=[[(x,70),(x,200)]for x in(30,130,250,370,435,505,585)]
        profiles=[[(0,0),(400,0)]]
        old=copy.deepcopy(TEMPLATE);old['symbol_length_min_mm']=300
        self.assertEqual({i['source_path']for i in match_panels(candidates,insulation,profiles,1,old)},{1})
        self.assertEqual({i['source_path']for i in match_panels(candidates,insulation,profiles,1,TEMPLATE)},{1,2})

    def test_corner_insulation_can_be_split_across_two_source_underlays(self):
        from facade_validation import insulation_regions
        from shapely.geometry import box
        fills=[{'source_path':1,'points':list(box(15,0,195,400).exterior.coords),'fill':(1,1,1)},
               {'source_path':2,'points':list(box(15,400,665,580).exterior.coords),'fill':(1,1,1)}]
        opaque=[{'points':list(box(-55,0,0,595).exterior.coords)},
                {'points':list(box(-55,595,595,650).exterior.coords)}]
        lines=[(10,[(15,0),(195,180)]),(11,[(15,180),(195,0)]),
               (12,[(15,200),(195,380)]),(13,[(15,380),(195,200)]),
               (14,[(15,400),(195,580)]),(15,[(15,580),(195,400)]),
               (16,[(215,400),(395,580)]),(17,[(215,580),(395,400)])]
        self.assertEqual({r['source_path']for r in insulation_regions(fills,opaque,lines,1)},{1,2})
        self.assertEqual(insulation_regions(fills,opaque,[],1),[])


if __name__=='__main__':unittest.main()
