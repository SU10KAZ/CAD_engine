import sys,math,copy,unittest,json
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from door_detector import Element
from source_swing_doors import detect,_cert


def rectangle(key,x0,y0,x1,y1):
    return Element(key,0,[(x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0)],True)


def ordinary(sweep=90,partial=False,fragment=False,angle=0,mirror=1):
    r=900.
    angles=np.linspace(0,40 if partial else sweep,8)
    # Closed axis is Y for quarter/partial, X for the over-90 symbol.
    if sweep>96:angles=np.linspace(sweep,0,9);opening=np.array([r,0.])
    else:opening=np.array([0.,r])
    points=[(r*math.cos(math.radians(a)),r*math.sin(math.radians(a)))for a in angles]
    source=[Element(1,0,points,False)]
    if fragment:source=[Element(1,0,points[:4],False),Element(2,0,points[3:5],False),Element(3,0,points[4:],False)]
    leafangle=math.radians(sweep if sweep>96 else 0);u=np.array([math.cos(leafangle),math.sin(leafangle)]);n=np.array([-u[1],u[0]])
    leafpoints=[(u*a+n*b).tolist()for a,b in[(0,0),(r,0),(r,36),(0,36),(0,0)]]
    source.append(Element(10,0,leafpoints,True))
    if sweep>96:source.extend([rectangle(20,-30,-66,0,0),rectangle(21,r,-66,r+30,0)])
    else:source.extend([rectangle(20,-66,-30,0,0),rectangle(21,-66,r,0,r+30)])
    rad=math.radians(angle);mat=np.array([[math.cos(rad),-math.sin(rad)],[math.sin(rad),math.cos(rad)]])@np.diag([mirror,1])
    for e in source:e.points=[(mat@np.array(p)+[5000.,6000.]).tolist()for p in e.points]
    return source


def paired():
    q=6.
    curve=lambda radius,center,angles:[(np.round((np.array(center)+radius*np.array([math.cos(a),math.sin(a)]))/q)*q).tolist()for a in angles]
    small=Element(1,0,curve(300,[0,0],np.linspace(0,math.pi/2,5)),False)
    large=Element(2,0,curve(900,[0,1200],np.linspace(0,-math.pi/2,8)),False)
    return [small,large,rectangle(10,0,0,300,36),rectangle(11,0,1164,900,1200),
        rectangle(20,-66,-30,0,0),rectangle(21,-66,1200,0,1230)]


class SourceSwingTests(unittest.TestCase):
    def assert_rejected(self,elements):
        records,audit=detect(elements,100)
        self.assertEqual(records,[])
        return audit

    def test_unsupported_arc_is_not_a_door(self):
        self.assert_rejected([e for e in ordinary()if e.source_path!=10])

    def test_equipment_without_independent_jambs_is_rejected(self):
        equipment=[e for e in ordinary()if e.source_path<20]
        self.assert_rejected(equipment)

    def test_unclosed_leaf_does_not_get_an_invented_cap(self):
        elements=ordinary();leaf=next(e for e in elements if e.source_path==10)
        leaf.closed=False;leaf.points=leaf.points[:4]
        self.assert_rejected(elements)

    def test_false_small_arc_without_independent_partner_is_rejected(self):
        self.assert_rejected([e for e in paired()if e.source_path not in(2,11)])

    def test_partner_needs_its_own_closed_leaf(self):
        self.assert_rejected([e for e in paired()if e.source_path!=11])

    def test_pair_needs_the_same_real_meeting_vertex(self):
        elements=paired()
        for e in elements:
            if e.source_path in(2,11,21):e.points=[(x,y+6)for x,y in e.points]
        records,_=detect(elements,100)
        self.assertFalse(any(r['detection_kind']=='paired_small_leaf'for r in records))

    def test_incompatible_joint_grid_is_rejected(self):
        elements=paired();elements[0].points[1][0]+=2.3
        records,audit=detect(elements,100)
        self.assertFalse(any(r['detection_kind']=='paired_small_leaf'for r in records))
        self.assertTrue(any(a['reason']=='incompatible_joint_native_coordinate_grid'for a in audit))

    def test_real_pair_has_independent_leaf_and_shared_native_endpoint(self):
        elements=paired();records,audit=detect(elements,100)
        self.assertEqual(len(records),2)
        self.assertEqual({r['detection_kind']for r in records},{'paired_small_leaf','paired_independent_ordinary_leaf'})
        self.assertEqual(records[0]['closed_endpoint_mm'],records[1]['closed_endpoint_mm'])
        for record in records:
            self.assertTrue(record['paired_large_leaf_independently_certified'])
            self.assertEqual(record['axis_evidence']['jamb_end_reference'],'hinge_to_hinge_axis_mm')
            self.assertEqual(record['source_quantum_certificate']['unique_vertices'],18)
            self.assertFalse(record['arc_completed_to_90_degrees'])

    def test_fragmented_arc_and_leaf_use_only_real_vertices_and_caps(self):
        elements=ordinary(fragment=True);leaf=next(e for e in elements if e.source_path==10)
        elements.remove(leaf)
        elements.extend(Element(10+i,0,[a,b],False)for i,(a,b)in enumerate(zip(leaf.points,leaf.points[1:])))
        records,_=detect(elements,100)
        self.assertEqual(len(records),1)
        self.assertEqual(len(records[0]['arc_sources']),3)
        self.assertEqual(len(records[0]['leaf_sources']),4)
        self.assertFalse(records[0]['leaf_geometry']['invented_closing_edges'])
        source={e.key:e for e in elements}
        for p in records[0]['source_parts_mm']:self.assertEqual(p['points'],source[tuple(p['source'])].points)

    def test_partial_arc_has_source_axis_without_absent_arc_endpoint(self):
        elements=ordinary(partial=True);records,_=detect(elements,100)
        self.assertEqual(len(records),1);record=records[0]
        self.assertAlmostEqual(record['sweep_deg'],40)
        self.assertEqual(record['arc_observation_status'],'partial_native_swing_arc')
        self.assertFalse(record['closed_endpoint_observed_on_arc'])
        self.assertEqual(record['closed_endpoint_mm'],[5000.,6900.])
        self.assertFalse(record['axis_evidence']['closed_endpoint_from_arc_radius'])
        self.assertEqual(len(record['source_parts_mm'][0]['points']),8)

    def test_partial_arc_cannot_invent_the_opposite_jamb(self):
        self.assert_rejected([e for e in ordinary(partial=True)if e.source_path!=21])

    def test_over_90_arc_preserves_true_sweep_and_physical_axis(self):
        records,_=detect(ordinary(sweep=105),100)
        self.assertEqual(len(records),1);record=records[0]
        self.assertAlmostEqual(record['sweep_deg'],105)
        self.assertAlmostEqual(record['leaf_geometry']['thickness_mm'],36)
        self.assertEqual(record['closed_endpoint_mm'],[5900.,6000.])
        self.assertFalse(record['axis_evidence']['direction_from_open_leaf_perpendicular'])

    def test_invariance_and_input_immutability(self):
        for angle,mirror,scale in[(0,1,100),(37,-1,50),(112,1,35)]:
            elements=ordinary(angle=angle,mirror=mirror);original=copy.deepcopy([asdict(e)for e in elements])
            records,_=detect(elements,scale)
            self.assertEqual(len(records),1)
            self.assertAlmostEqual(records[0]['leaf_geometry']['thickness_mm'],36)
            self.assertEqual([asdict(e)for e in elements],original)

    def test_one_frame_or_incompatible_profile_is_rejected(self):
        self.assert_rejected([e for e in ordinary()if e.source_path!=21])
        elements=ordinary();elements[-1]=rectangle(21,4934,6900,5000,6970)
        self.assert_rejected(elements)

    def test_reserved_source_is_not_owned(self):
        records,_=detect(ordinary(),100,reserved=[(10,0)])
        self.assertEqual(records,[])


if __name__=='__main__':unittest.main(verbosity=2)
