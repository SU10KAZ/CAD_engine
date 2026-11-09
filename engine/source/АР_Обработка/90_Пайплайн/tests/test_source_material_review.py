import sys,math,json,copy,unittest
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from shapely.geometry import Polygon,mapping,shape,LineString
from source_material_review import audit_layers

def fixture():
    ring=[[0,0],[1000,0],[1000,100],[0,100],[0,0]]
    fill={'source_path':1,'fill_color':[1,1,1],'geometry':mapping(Polygon(ring)),'raw_native_paths':[{'part':0,'closed':True,'points':ring}]}
    rows=[]
    for i in range(6):
        for points in([[(i*150),0],[i*150+100,100]],[[i*150,100],[i*150+100,0]]):
            rows.append({'source_path':10+len(rows),'part':0,'points':points,'stroke_color':[0,0,0],'closed':False})
    return [fill],rows

class NegativeAndContractTests(unittest.TestCase):
    def test_real_cross_pattern_is_unknown_not_product(self):
        f,s=fixture();r=audit_layers(f,s,scale=1);self.assertEqual(len(r['layers']),1)
        q=r['layers'][0];self.assertIsNone(q['material']);self.assertIsNone(q['nominal_thickness_mm']);self.assertFalse(q['hydro_or_insulation_assigned'])
    def test_no_hatch_no_candidate(self):
        f,s=fixture();self.assertFalse(audit_layers(f,[],scale=1)['layers'])
    def test_one_family_is_not_cross_hatching(self):
        f,s=fixture();self.assertFalse(audit_layers(f,s[::2],scale=1)['layers'])
    def test_endpoint_triangles_rejected(self):
        f,s=fixture();s=[]
        for i in range(5):
            for pts in([[i*200,0],[i*200+100,100]],[[i*200+100,100],[i*200+200,0]]):s.append({'source_path':10+len(s),'part':0,'points':pts,'stroke_color':[0,0,0]})
        self.assertFalse(audit_layers(f,s,scale=1)['layers'])
    def test_one_cross_duplicated_cannot_fake_independence(self):
        f,s=fixture();s=[copy.deepcopy(s[i%2])for i in range(12)]
        for i,row in enumerate(s):row['source_path']=i+100
        self.assertFalse(audit_layers(f,s,scale=1)['layers'])
    def test_gray_structural_fill_not_new_layer(self):
        f,s=fixture();f[0]['fill_color']=[.754]*3
        self.assertFalse(audit_layers(f,s,scale=1)['layers'])
    def test_bbox_without_native_paths_rejected(self):
        f,s=fixture();f[0]['raw_native_paths']=[]
        self.assertFalse(audit_layers(f,s,scale=1)['layers'])
    def test_comments_and_width_do_not_assign_material(self):
        f,s=fixture();f[0]['comment']='гидроизоляция; утеплитель; минеральная вата100мм'
        q=audit_layers(f,s,scale=1)['layers'][0]
        self.assertIsNone(q['material']);self.assertIsNone(q['product']);self.assertIsNone(q['nominal_thickness_mm'])
    def test_no_source_polylines_are_clipped_or_invented(self):
        f,s=fixture();q=audit_layers(f,s,scale=1)['layers'][0];source={(r['source_path'],r['part']):r for r in s}
        self.assertTrue(all(row==source[row['source_path'],row['part']]for row in q['source_hatch_parts']))
        self.assertEqual(q['native_fill_geometry'],f[0]['geometry']);self.assertEqual(q['raw_native_paths'],f[0]['raw_native_paths'])
    def test_no_material_or_wall_output(self):
        f,s=fixture();q=audit_layers(f,s,scale=1)
        self.assertFalse(q['material_assignment_performed']);self.assertEqual(q['new_wall_geometry'],[])
        self.assertFalse(q['layers'][0]['export']['wall_or_material_geometry_created'])
    def test_input_immutable(self):
        f,s=fixture();old=copy.deepcopy([f,s]);audit_layers(f,s,scale=1);self.assertEqual([f,s],old)
    def test_translation_rotation_mirror_ids_order(self):
        for angle,mirror in((0,1),(37,-1),(173,1),(90,1)):
            f,s=fixture();a=math.radians(angle);mat=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])@np.diag([mirror,1])
            tr=lambda pts:(np.array(pts)@mat.T+[5000,-8000]).tolist()
            ring=tr(f[0]['raw_native_paths'][0]['points']);f[0]['raw_native_paths'][0]['points']=ring;f[0]['geometry']=mapping(Polygon(ring));f[0]['source_path']+=700
            for row in s:row['source_path']+=300;row['points']=tr(row['points'][::-1])
            s.reverse();r=audit_layers(f,s,scale=1)
            self.assertEqual(len(r['layers']),1);self.assertEqual(r['layers'][0]['metrics']['spatially_independent_crossings'],6)
    def test_invalid_scale_rejected(self):
        f,s=fixture()
        with self.assertRaises(ValueError):audit_layers(f,s,scale=0)


if __name__=="__main__":unittest.main()
