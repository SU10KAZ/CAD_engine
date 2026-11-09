import sys,copy,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
from source_system_integration import reconcile_doors,source_axis_frame,source_keys_from_rows,panel_assemblies
from door_detector import group_openings
from architectural_geometry import opening_axes
from shapely.geometry import box,mapping,shape


def door(n,arc,leaf,method='single_source_radial_line_and_two_host_contacts'):
    return {'id':str(n),'arc_source':[arc,0],'arc_sources':[[arc,0]],'leaf_source':[leaf,0],
        'leaf_sources':[[leaf,0]],'leaf_geometry':{'method':method},
        'components':[{'source':[arc,0],'role':'swing_arc'},{'source':[leaf,0],'role':'leaf_contour'}],
        'center_mm':[0,0],'radius_mm':900,'endpoints_mm':[[900,0],[0,900]]}


class IntegrationTests(unittest.TestCase):
    def test_closure_metadata_does_not_infer_parent_leaf_count(self):
        from door_assemblies import add_cad_door_blocks
        source={'systems':[{'id':'S','embedded_wickets':[{},{}]}],
            'source_parts':[{'owner':'S','evidence_references':{'S':['parent_panel_source']},
                'points_original_units':[[0,0],[100,0],[100,5],[0,5],[0,0]],'source_path':1,'part':0}]}
        blocks=panel_assemblies(source,1,'test')
        self.assertNotIn('leaf_count',blocks[0])
        doc=pipeline.ezdxf.new();doc.layers.new('CLOSURES');doc.appids.new('AR_PLAN_PASS')
        add_cad_door_blocks(doc,blocks,'CLOSURES',lambda points:points)
        inserts=list(doc.modelspace().query('INSERT'));self.assertEqual(len(inserts),1)
        tags=list(inserts[0].get_xdata('AR_PLAN_PASS'))
        self.assertEqual([q.value for q in tags if q.code==1071],[2])
        self.assertIn('PARENT_PANEL_LEAF_COUNT_UNKNOWN',[q.value for q in tags if q.code==1000])

    def test_paired_source_axis_and_profile_end_reference_match(self):
        a,b=door(1,1,2),door(2,3,4)
        a['axis_evidence']={'axis_mm':[[100,200],[100,500]],
            'hinge_to_hinge_axis_mm':[[100,200],[100,1400]],
            'jamb_end_reference':'hinge_to_hinge_axis_mm',
            'jambs':[{'end':0,'geometry_mm_y_down':mapping(box(80,-230,100,-200)),
                'source_parts':[[8,0]],'method':'native'},
                {'end':1,'geometry_mm_y_down':mapping(box(80,-1400,100,-1370)),
                'source_parts':[[9,0]],'method':'native'}]}
        b['axis_evidence']=copy.deepcopy(a['axis_evidence'])
        b['axis_evidence']['axis_mm']=[[100,1400],[100,500]]
        op={'id':'opening','kind':'double_leaf','leaf_ids':['1','2']}
        frame=source_axis_frame(op,[a,b],10)
        self.assertEqual(frame['axis_pdf'],[[10,-20],[10,-140]])
        self.assertEqual([q['end']for q in frame['jambs']],[0,1])

    def test_direct_and_consolidated_physical_provenance(self):
        rows=[{'source_path':1,'part':2},
              {'source_parts':[[3,4],[5,6]]},
              {'source_parts':[{'source_path':7,'part':8}]},
              {'source_references':[{'source_path':9,'part':10,'source_segment':2}]},
              {'source_path':11}]
        self.assertEqual(source_keys_from_rows(rows),{(1,2),(3,4),(5,6),(7,8),(9,10)})

    def test_replace_wrong_linear_representation_without_adding_block(self):
        rows,changes=reconcile_doors([door(1,1,2)],[door(2,1,3,'closed')])
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['leaf_source'],[3,0])
        self.assertEqual(changes[0]['action'],'replace_source_representation')

    def test_nearby_unrelated_door_is_kept(self):
        rows,changes=reconcile_doors([door(1,1,2),door(2,3,4)],[],[(3,0),(4,0)])
        self.assertEqual([q['arc_source']for q in rows],[[1,0]])

    def test_foreign_source_is_not_stolen(self):
        rows,changes=reconcile_doors([door(1,1,2)],[door(2,3,2)])
        self.assertEqual(rows[0]['arc_source'],[1,0]);self.assertEqual(len(rows),1)
        self.assertEqual(changes[-1]['action'],'rejected_foreign_source_ownership')

    def test_pair_is_atomic_and_has_one_opening(self):
        a,b=door(1,1,2),door(2,3,4)
        a['partner_arc_sources']=[[3,0]];b['partner_arc_sources']=[[1,0]]
        a['axis_evidence']=b['axis_evidence']={'axis_mm':[[0,0],[0,1200]]}
        rows,_=reconcile_doors([door(99,3,4)],[a,b])
        self.assertEqual(len(rows),2);self.assertEqual(len(group_openings(rows)),1)
        with self.assertRaises(RuntimeError):reconcile_doors([], [a])

    def test_partial_arc_cannot_pair_by_fitted_endpoints(self):
        a,b=door(1,1,2),door(2,3,4)
        a['axis_evidence']={'axis_mm':[[0,0],[0,900]]}
        self.assertEqual(len(group_openings([a,b])),2)

    def test_full_legacy_leaf_is_preserved(self):
        old=door(1,1,2,'complete_native_leaf');new=door(2,1,2,'closed')
        rows,changes=reconcile_doors([old],[new])
        self.assertEqual(rows[0]['leaf_geometry']['method'],'complete_native_leaf');self.assertFalse(changes)

    def test_source_axis_and_profiles_convert_once(self):
        row=door(1,1,2);row['axis_evidence']={'axis_mm':[[100,200],[100,1100]],
            'jambs':[{'end':0,'geometry_mm_y_down':mapping(box(80,-230,100,-200)),
                'source_parts':[[8,0]],'method':'native'}]}
        op={'id':'opening','kind':'single_leaf','leaf_ids':['1']}
        frame=source_axis_frame(op,[row],10)
        self.assertEqual(frame['axis_pdf'],[[10,-20],[10,-110]])
        self.assertEqual(shape(frame['jambs'][0]['geometry']).bounds,(8,-23,10,-20))
        class Context:scale=10
        axes=opening_axes({'doors':[row],'openings':[op]},Context())
        self.assertEqual(axes[0]['a'].tolist(),[100,-200])
        self.assertEqual(axes[0]['b'].tolist(),[100,-1100])


if __name__=='__main__':unittest.main()
