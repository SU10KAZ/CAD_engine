import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,LineString,mapping,shape
from shapely import get_parts
from plan_layers import select_insulation,StrokeIndex


class BlackInsulationTests(unittest.TestCase):
    def test_interior_crossings_are_insulation_and_triangular_masonry_is_not(self):
        g=box(0,0,1500,100);fills=[{'source_path':1,'geometry':mapping(g)}];cross=[]
        for i in range(-10,30):
            for sign in(-1,1):
                line=LineString([(i*75,0),(i*75+sign*100,100)]).intersection(g)
                for part in get_parts(line):
                    if part.geom_type=='LineString'and part.length>3:cross.append({'points':list(part.coords),'source_path':100+len(cross),'part':0})
        found=select_insulation(fills,[],StrokeIndex(cross),1)
        self.assertEqual(len(found),1);self.assertTrue(shape(found[0]['geometry']).equals(g))
        triangle=[]
        for i in range(10):
            triangle.extend([{'points':[(i*150,0),(i*150+75,100)]},{'points':[(i*150+75,100),(i*150+150,0)]}])
        self.assertEqual(select_insulation(fills,[],StrokeIndex(triangle),1),[])


if __name__=='__main__':unittest.main()
