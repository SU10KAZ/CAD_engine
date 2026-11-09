import sys,copy,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import Polygon,mapping
from stepped_source_glazing import detect


def fixture():
    strokes=[];fills=[]
    for offset,key in((0,1),(2180,2)):
        pts=[(offset+x,y)for x,y in[(0,0),(50,0),(50,20),(35,20),(35,65),(50,65),
            (50,250),(0,250),(0,65),(15,65),(15,20),(0,20),(0,0)]]
        fills.append({'source_path':key,'fill':[1,1,1],'geometry':mapping(Polygon(pts))})
        strokes.extend({'source_path':key*100+i,'part':0,'points':[a,b]}for i,(a,b)in enumerate(zip(pts,pts[1:])))
    for index,y in enumerate((0,55,65,250)):
        strokes.append({'source_path':900+index,'part':0,'points':[(50,y),(2180,y)]})
    fills.append({'source_path':3,'fill':[1,1,1],'geometry':mapping(Polygon([(50,55),(2180,55),(2180,65),(50,65)]))})
    return {'strokes':strokes,'fills':fills,'hatches':[],'scale':1}


class SteppedGlazingTests(unittest.TestCase):
    def test_two_source_sections_and_native_strip(self):
        result=detect(**fixture());self.assertEqual(len(result['bays']),1)
        self.assertEqual(result['bays'][0]['status'],'source_framed_glazing_candidate_requires_review')
        self.assertFalse(result['bays'][0]['material_geometry_created'])

    def test_missing_real_boundary_rejected(self):
        data=fixture();data['strokes'].pop(0)
        self.assertFalse(detect(**data)['bays'])

    def test_no_strip_is_unknown(self):
        data=fixture();data['fills'].pop()
        self.assertEqual(detect(**data)['bays'][0]['status'],'source_framed_bay_infill_unknown')

    def test_hatch_and_door_sources_rejected(self):
        data=fixture();data['hatches']=[{'source_path':1000+i,'part':0,'points':[(500+i*30,30),(520+i*30,90)]}for i in range(2)]
        self.assertFalse(detect(**data)['bays'])
        self.assertFalse(detect(**fixture(),excluded_source_keys=[(901,0)])['bays'])

    def test_input_is_immutable_and_output_segments_are_native(self):
        data=fixture();old=copy.deepcopy(data);result=detect(**data)
        self.assertEqual(data,old)
        source={tuple(map(tuple,row['points']))for row in data['strokes']}
        for part in result['bays'][0]['parts']:
            pts=tuple(map(tuple,part['points']));self.assertTrue(pts in source or pts[::-1]in source)


if __name__=='__main__':unittest.main()
