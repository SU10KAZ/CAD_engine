import copy,math,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from shapely.geometry import box,LineString,mapping
from shapely.ops import unary_union
from source_material_corrections import native_door_proof,native_wall_end_proof,correct


def door_fixture():
    frames=[box(0,0,60,30),box(0,970,60,1000)]
    source=[{'source_path':1+i,'part':0,'points':list(g.exterior.coords),'closed':True}for i,g in enumerate(frames)]
    leaf=list(box(0,0,1000,40).exterior.coords)
    arc=[(1000*math.cos(t*math.pi/40),1000*math.sin(t*math.pi/40))for t in range(21)]
    source.extend([{'source_path':3,'part':0,'points':leaf,'closed':True},
                   {'source_path':4,'part':0,'points':arc,'closed':False}])
    block={'id':'door','frame_parts':[{'geometry':mapping(g),'source_parts':[[1+i,0]]}for i,g in enumerate(frames)],
           'leaf_and_swing_parts':[{'source_path':3,'part':0,'points':leaf,'role':'leaf_contour'},
                                  {'source_path':4,'part':0,'points':arc,'role':'swing_arc'}]}
    component=box(0,0,200,1000).difference(unary_union(frames))
    return block,component,{(q['source_path'],0):q for q in source}


class NativeDoorRevalidation(unittest.TestCase):
    def test_native_gray_material_is_never_removed_by_a_door_or_review_box(self):
        block,g,registry=door_fixture()
        row={'source_path':9,'fill':[.753]*3,'geometry':mapping(g),'template_id':'native-connected-hatched-region-v2'}
        core={'summary':{'mm_per_pdf_point':1},'masonry':[row],'door_assemblies':[block]}
        issues=[{'id':'review','status':'open','bbox_pdf_display_pt':[-10,-10,210,1010]}]
        result,diag=correct(core,[row],list(registry.values()),issues)
        self.assertEqual(result,core);self.assertEqual(diag['corrections'],[])

    def test_real_native_material_overlap_is_preserved_as_a_conflict(self):
        block,g,registry=door_fixture()
        row={'source_path':9,'fill':[1]*3,'geometry':mapping(g),'template_id':'native-connected-hatched-region-v2'}
        gray={'source_path':10,'fill':[.753]*3,'geometry':mapping(box(100,400,200,600))}
        core={'summary':{'mm_per_pdf_point':1},'masonry':[row],'door_assemblies':[block]}
        issues=[{'id':'review','status':'open','bbox_pdf_display_pt':[-10,-10,210,1010]}]
        result,diag=correct(core,[row,gray],list(registry.values()),issues)
        self.assertEqual(result,core);self.assertEqual(diag['corrections'],[])
        self.assertEqual(diag['source_conflicts'][0]['status'],'NATIVE_MATERIAL_CONFLICT_REQUIRES_REVIEW')

    def test_two_real_native_wall_caps_are_required_in_addition_to_frames(self):
        block,g,registry=door_fixture();strokes=list(registry.values())
        self.assertIsNone(native_wall_end_proof(g,block,[],strokes,1))
        hosts=[box(0,-500,200,0),box(0,1000,200,1500)]
        fills=[{'source_path':10+i,'fill':[.753]*3,'geometry':mapping(h)}for i,h in enumerate(hosts)]
        strokes +=[{'source_path':20+i,'part':0,'points':list(h.exterior.coords)}for i,h in enumerate(hosts)]
        self.assertIsNotNone(native_wall_end_proof(g,block,fills,strokes,1))
        self.assertIsNone(native_wall_end_proof(g,block,fills[:1],strokes,1))

    def test_unhatched_white_masks_do_not_become_independent_native_host_walls(self):
        block,g,registry=door_fixture();strokes=list(registry.values())
        hosts=[box(0,-500,200,0),box(0,1000,200,1500)]
        fills=[{'source_path':10+i,'fill':[1]*3,'geometry':mapping(h)}for i,h in enumerate(hosts)]
        strokes +=[{'source_path':20+i,'part':0,'points':list(h.exterior.coords)}for i,h in enumerate(hosts)]
        self.assertIsNone(native_wall_end_proof(g,block,fills,strokes,1))

    def test_real_native_leaf_arc_and_two_frames_prove_door_in_candidate(self):
        block,g,registry=door_fixture();before=copy.deepcopy((block,registry))
        self.assertIsNotNone(native_door_proof(block,g,registry,1));self.assertEqual((block,registry),before)

    def test_missing_or_unclosed_native_leaf_cannot_prove_a_door(self):
        block,g,registry=door_fixture();registry[(3,0)]['points']=registry[(3,0)]['points'][:-1]
        self.assertIsNone(native_door_proof(block,g,registry,1))

    def test_frame_from_other_source_or_one_frame_cannot_prove_void(self):
        block,g,registry=door_fixture();block['frame_parts'].pop()
        self.assertIsNone(native_door_proof(block,g,registry,1))

    def test_source_frame_geometry_cannot_be_invented(self):
        block,g,registry=door_fixture();block['frame_parts'][0]['geometry']=mapping(box(0,0,70,30))
        self.assertIsNone(native_door_proof(block,g,registry,1))


if __name__=='__main__':unittest.main()
