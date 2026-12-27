"""Листы с огромными контурами (автостоянка А0): быстрые пути дают ровно то же, что прямой расчёт."""
import math
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shapely import box
from shapely.affinity import rotate
from shapely.geometry import LineString,Polygon,mapping
from shapely.ops import polygonize,unary_union
import plan_layers as L
import unfilled_partition_strips as U


def winding_reference(paths,even_odd):
    closed=[[*q,q[0]]if q[0]!=q[-1]else list(q)for q in paths if len(q)>=4];result=[]
    for face in polygonize(unary_union([LineString([a,b])for ring in closed for a,b in zip(ring,ring[1:])if a!=b])):
        x,y=face.representative_point().coords[0];winding=0
        for ring in closed:
            for (ax,ay),(bx,by)in zip(ring,ring[1:]):
                cross=(bx-ax)*(y-ay)-(x-ax)*(by-ay)
                if ay<=y<by and cross>0:winding+=1
                elif by<=y<ay and cross<0:winding-=1
        if winding%2 if even_odd else winding:result.append(face)
    return unary_union(result)


class LargeSheet(unittest.TestCase):
    def test_winding_matches_the_direct_count(self):
        rnd=random.Random(7)
        for _ in range(120):
            step=rnd.choice([0,1,.25]);value=lambda:(lambda v:round(v/step)*step if step else v)(rnd.uniform(0,20))
            paths=[[(value(),value())for _ in range(rnd.randint(4,12))]for _ in range(rnd.randint(1,5))]
            for even_odd in(False,True):
                self.assertEqual(L.winding_fill_faces(paths,even_odd).wkb,winding_reference(paths,even_odd).wkb)
        self.assertTrue(L.winding_fill_faces([[(0,0),(1,1)]]).is_empty)

    def test_clips_match_the_plain_overlay(self):
        rnd=random.Random(3);point=lambda:(rnd.uniform(-3,28),rnd.uniform(-3,28))
        for _ in range(40):
            region=rotate(unary_union([box(x,y,x+rnd.uniform(1,9),y+rnd.uniform(1,9))for x,y in(point()for _ in range(4))]),rnd.uniform(0,90))
            items=[{'points':[point()for _ in range(rnd.choice([2,2,3,5]))],'source_path':n}for n in range(80)]
            items+=[{'points':[p,(p[0]+rnd.uniform(-1,1),p[1]+.5)],'source_path':100+n}for n,p in enumerate(point()for _ in range(80))]
            index=L.StrokeIndex(items);expected=[]
            for number in index.tree.query(region):
                cut=LineString(items[int(number)]['points']).intersection(region)
                for piece in([cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']):
                    if piece.length>=1e-8:expected.append({**items[int(number)],'points':list(piece.coords)})
            self.assertEqual(index.clips(region),expected)

    def test_sheet_background_is_not_a_wall(self):
        ring=lambda size,points:Polygon([(size*math.cos(k*math.tau/points),size*math.sin(k*math.tau/points))for k in range(points)])
        self.assertTrue(L.sheet_background(ring(900,240_000),35.28))
        self.assertFalse(L.sheet_background(ring(900,4_000),35.28),'обычная большая подложка остаётся')
        self.assertFalse(L.sheet_background(ring(5,240_000),35.28),'узкая подложка остаётся при любом числе точек')

    def test_background_is_named_in_the_report_and_insulation_ignores_wide_underlays(self):
        wide={'geometry':mapping(box(0,0,200,200)),'source_path':1};strokes=L.StrokeIndex([{'points':[(0,k),(k,0)],'source_path':k,'part':0}for k in range(1,200)])
        strokes.clips=None    # подложка шириной с комнату не режет ни одного штриха
        self.assertEqual(L.select_insulation([wide],[],strokes,35.28),[])

    def test_wall_pens_on_separate_rings(self):
        rules={**U.RULES};walls=unary_union([box(x,0,x+10,200)for x in range(0,400,40)])
        rows=[{'points':[(x,0),(x,200)],'color':(0,0,0),'dashes':None,'width_pdf_pt':.51}for x in range(0,400,40)]
        rows+=[{'points':[(-50,100.),(500,100.)],'color':(0,0,0),'dashes':None,'width_pdf_pt':.37}]
        self.assertEqual(U.sheet_wall_pens(rows,walls,35.28,rules),[.51])


if __name__=='__main__':unittest.main()
