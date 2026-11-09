import sys,math,copy,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
import numpy as np
from shapely.geometry import Polygon,box,shape,mapping
from shapely.affinity import rotate,translate,scale as affine
from architectural_geometry import detect_frames
from pdf_finish_engine import PDFContext
from source_frame_pair import match,polygons,frame_vertices
from door_openings import opening_components
from door_assemblies import build_door_assemblies,add_cad_door_blocks


def fixture(angle=0,mirror=1,pdfscale=1):
    tr=lambda g:translate(rotate(affine(g,xfact=mirror,yfact=1,origin=(0,0)),angle,origin=(0,0)),5000,6000)
    pdf=lambda g:affine(tr(g),xfact=1/pdfscale,yfact=1/pdfscale,origin=(0,0))
    first=Polygon([(10,-30),(24,-30),(24,-5),(18,-5),(18,0),(10,0)])
    pieces=[first,box(30,-50,37,-30)];strokes=[]
    for i,g in enumerate(pieces+[affine(q,xfact=1,yfact=-1,origin=(0,500))for q in pieces]):
        strokes.append({'source_path':100+i,'part':0,'points':list(pdf(g).exterior.coords),'closed':True,'width_pdf_pt':.24})
    from shapely.geometry import LineString,Point
    leaf=pdf(LineString([(80,0),(920,0)]))
    strokes.append({'source_path':20,'part':0,'points':list(leaf.coords),'closed':False,'width_pdf_pt':.24})
    ctx=PDFContext(strokes,[],pdfscale)
    a=np.array(tr(Point(0,0)).coords[0]);tip=np.array(tr(Point(9,1000)).coords[0]);opened=np.array(tr(Point(1000,0)).coords[0])
    axis=(opened-a)/np.linalg.norm(opened-a)
    d={'summary':{'mm_per_pdf_point':pdfscale,'calibration_status':'dimension_checks_passed'},
        'doors':[{'id':'L1','center_mm':(a*[1,-1]).tolist(),'endpoints_mm':[(opened*[1,-1]).tolist(),(tip*[1,-1]).tolist()],
            'leaf_source':[20,0],'leaf_sources':[[20,0]],'leaf_geometry':{'template_id':'door-offset-leaf-v1','source_axis':(axis*[1,-1]).tolist()}}],
        'door_lines':[{'source_path':20,'part':0}],
        'openings':[{'id':'DOOR_OPENING_001','kind':'single_leaf','leaf_ids':['L1']}],
        'monolith':[{'source_path':1,'geometry':mapping(pdf(box(-100,-2000,100,-50)))},
                    {'source_path':2,'geometry':mapping(pdf(box(-100,1050,100,2000)))}],
        'masonry':[],'compound_boards':[],'compound_core':[]}
    return d,ctx,pieces


class SourceFramePairTests(unittest.TestCase):
    def test_frame_aperture_does_not_invent_structural_wall_thickness(self):
        d,ctx,_=fixture();d['monolith']=[]
        op=opening_components(d,detect_frames(d,ctx),1)[0]['opening']
        self.assertIsNotNone(op['geometry'])
        self.assertFalse(op['structural_jambs_confirmed'])
        self.assertIsNone(op['rough_width_mm']);self.assertIsNone(op['wall_depth_mm'])
        self.assertGreater(op['frame_aperture_width_mm'],300)
        self.assertEqual(op['structural_jamb_evidence']['status'],'jamb_faces_require_review')

    def test_source_axis_and_compound_profiles_survive_rotation_mirror_and_pdf_scale(self):
        for angle,mirror,pdfscale in((0,1,1),(37,-1,70.5),(112,1,35)):
            d,ctx,pieces=fixture(angle,mirror,pdfscale)
            frames=detect_frames(d,ctx)
            self.assertEqual(frames[0]['status'],'two_pdf_jamb_profiles')
            self.assertFalse(frames[0]['axis_evidence']['circle_axis_was_used_for_orientation'])
            for jamb in frames[0]['jambs']:
                g=shape(jamb['geometry']);self.assertEqual(g.geom_type,'MultiPolygon')
                self.assertAlmostEqual(g.area*pdfscale**2,sum(p.area for p in pieces),places=5)
                self.assertFalse(jamb['profile_gaps_filled'])
                self.assertEqual(len(jamb['source_parts']),2)
            completed=opening_components(d,frames,pdfscale)
            self.assertEqual(completed[0]['opening']['status'],'two_pdf_jamb_faces')
            self.assertAlmostEqual(completed[0]['opening']['rough_width_mm'],1100,places=5)
            self.assertAlmostEqual(completed[0]['opening']['wall_depth_mm'],200,places=5)

    def test_one_sided_or_unrelated_profile_does_not_become_a_frame_pair(self):
        d,ctx,_=fixture();ctx=PDFContext([q for q in ctx.raw.values()if q['source_path']<102],[],1)
        self.assertEqual(detect_frames(d,ctx)[0]['status'],'frame_incomplete_requires_review')

    def test_compound_profiles_remain_components_of_one_cad_block(self):
        d,ctx,_=fixture();d['door_frames']=opening_components(d,detect_frames(d,ctx),1)
        d['door_lines']=[];blocks=build_door_assemblies(d)
        doc=p.ezdxf.new();doc.layers.new('DOORS');doc.appids.new('AR_PLAN_PASS')
        add_cad_door_blocks(doc,blocks,'DOORS',lambda pts:pts)
        self.assertEqual(len(doc.modelspace().query('INSERT')),1)
        block=doc.blocks.get('AR_DOOR_BLOCK_001')
        self.assertEqual(len(block.query('HATCH')),4)
        self.assertIsNone(blocks[0]['sizes']['height_mm'])
        self.assertFalse(blocks[0]['frame_is_separate_quantity'])


if __name__=='__main__':unittest.main()
