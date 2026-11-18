import sys
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from scale_validation import dimension_candidates,validate_candidates,analyze,native_spans,tolerate_outliers
from unittest.mock import patch


def drawing(angle=0,mirror=1,factor=1,fragmented=False,text_shift=0,interval_counts=None,missing_ticks=(),labels=None):
    theta=math.radians(angle)
    rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    transform=lambda q:(rotation@np.array([q[0]*mirror,q[1]])*factor+np.array([900,800])).tolist()
    segments=[];spans=[];scale=100*25.4/72
    def stroke(a,b,width):
        segments.append({'a':transform(a),'b':transform(b),'width':width*factor,
            'source_path':len(segments),'item':0,'dashes':None})
    for axis in (0,1):
        for chain in range(len(interval_counts[axis])if interval_counts else 4):
            offset=100+chain*65
            def xy(x,y):return (x+100,y+offset)if axis==0 else(y+650+chain*65,x+100)
            values=(1050,900)if chain==0 else(4000+chain*100,6000+chain*100)
            if interval_counts:values=[1000+chain*100]*interval_counts[axis][chain]
            # A label differing from its interval: (axis, chain, interval) -> printed value.
            texts=[(labels or {}).get((axis,chain,k),value)for k,value in enumerate(values)]
            positions=[0]
            for value in values:positions.append(positions[-1]+value/scale)
            if fragmented:
                mid=positions[-1]*.43
                stroke(xy(-4.25,0),xy(mid,0),.24);stroke(xy(mid,0),xy(positions[-1]+4.25,0),.24)
            else:stroke(xy(-4.25,0),xy(positions[-1]+4.25,0),.24)
            for k,x in enumerate(positions):
                if (axis,chain,k)in missing_ticks:continue
                stroke(xy(x,0),xy(x-2.1,2.1),.51)
                stroke(xy(x,0),xy(x+2.1,-2.1),.51)
                stroke(xy(x,-4.25),xy(x,4.25),.24)
            for lo,hi,value in zip(positions,positions[1:],texts):
                center=(lo+hi)/2
                quad=[transform(xy(center+x,y+text_shift))for x,y in ((-5,-7),(5,-7),(5,-3),(-5,-3))]
                direction=np.array(transform(xy(1,0)))-transform(xy(0,0))
                spans.append({'text':str(value),'size':6*factor,'quad':quad,
                    'bbox':[min(q[0]for q in quad),min(q[1]for q in quad),max(q[0]for q in quad),max(q[1]for q in quad)],
                    'angle':math.degrees(math.atan2(-direction[1],direction[0]))})
    return segments,spans,scale/factor


class ScaleValidationTests(unittest.TestCase):
    def test_apartment_duplicate_requires_same_block_and_overlaid_baseline(self):
        fitz=pipeline.fitz
        def line(text,bbox):
            span={'text':text,'bbox':bbox,'origin':(bbox[0],bbox[3]),'size':6}
            return {'dir':(1,0),'bbox':bbox,'spans':[span]}
        label=line('6033',(24,40,38,46))
        tag=line('Кв. 6033',(18,40,38,46))
        other_line=line('6033',(24,47,38,53))
        blocks=[{'lines':[tag,label,other_line]},{'lines':[label]}]
        page=SimpleNamespace(get_text=lambda kind:{'blocks':blocks},rotation_matrix=fitz.Matrix(90))
        with patch.object(fitz,'recover_quad',side_effect=lambda direction,span:fitz.Rect(span['bbox']).quad):
            rows=native_spans(page,fitz.Rect(-100,-100,100,100))
        self.assertEqual([i for i,row in enumerate(rows) if 'apartment_label_context' in row],[1])
        self.assertEqual(rows[1]['apartment_label_context'],{'text':'Кв. 6033','block_index':0,'line_index':0})

    def test_apartment_number_does_not_compete_with_genuine_dimension(self):
        segments,spans,_=drawing()
        number={**spans[0],'text':'6033'}
        with patch('scale_validation.pdf_segments',return_value=segments):
            before=analyze(None,None,None,spans+[number])
            number['apartment_label_context']={'text':'Кв 6033','block_index':0,'line_index':0}
            after=analyze(None,None,None,spans+[number])
        # The number sits on an interval confirmed by its own label: an explained stray label, not a question.
        self.assertEqual(before['status'],'dimension_checks_passed')
        self.assertEqual(before['outlier_tolerance']['rule'],'explained_outliers_only')
        self.assertEqual(before['outlier_tolerance']['documentation_questions'],[])
        self.assertEqual([(q['reason'],q['labels_mm'])for q in before['outlier_tolerance']['explained_outliers']],
            [('extra_label_on_a_confirmed_tick_interval',[6033])])
        self.assertEqual(after['status'],'dimension_checks_passed')
        self.assertNotIn('outlier_tolerance',after)
        self.assertEqual(before['controls'],after['controls'])
        self.assertEqual([r['reason'] for r in after['unassociated_numeric_labels']],['native_apartment_number'])

    def test_unequal_chain_lengths_get_independent_balanced_holdout(self):
        segments,spans,expected=drawing(interval_counts=((6,1),(2,1)))
        controls,_=dimension_candidates(segments,spans)
        self.assertEqual(len(controls),10)
        result=validate_candidates(controls)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertGreaterEqual(result['heldout_controls'],3)
        self.assertGreaterEqual(result['fit_controls'],3)
        fit={q['chain_id']for q in result['controls']if q['role']=='fit'}
        held={q['chain_id']for q in result['controls']if q['role']=='held_out'}
        self.assertFalse(fit&held)
        self.assertFalse(result['partition_uses_numeric_values_or_residuals'])
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)

    def test_font_edge_overhang_recovers_dimensions_without_moving_ticks(self):
        segments,spans,expected=drawing(text_shift=3.1)
        strict,_=dimension_candidates(segments,spans);self.assertEqual(strict,[])
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)
        self.assertEqual(result['text_edge_tolerance_fraction'],.03)
        self.assertTrue(all(q['measured_between']=='source_dimension_ticks'for q in result['controls']))

    def test_line_through_text_interior_is_rejected_even_with_edge_fallback(self):
        segments,spans,_=drawing(text_shift=6)
        controls,_=dimension_candidates(segments,spans,text_edge_fraction=.03)
        self.assertEqual(controls,[])

    def test_tick_chain_survives_rotation_mirror_scale_and_fragmentation(self):
        for angle,mirror,factor in ((0,1,1),(37,-1,.5),(112,1,2),(173,-1,2)):
            segments,spans,expected=drawing(angle,mirror,factor,fragmented=True)
            controls,rejected=dimension_candidates(segments,spans)
            self.assertEqual(len(controls),16,(angle,mirror,factor,rejected))
            result=validate_candidates(controls,existing_scale=expected)
            self.assertEqual(result['status'],'dimension_checks_passed',(angle,mirror,factor,result))
            self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)
            self.assertTrue(result['existing_cad_scale_validated'])
            self.assertFalse(result['release_allowed'])
            fit={q['chain_id']for q in result['controls']if q['role']=='fit'}
            heldout={q['chain_id']for q in result['controls']if q['role']=='held_out'}
            self.assertFalse(fit&heldout)
            self.assertTrue(all(q['dimension_tick_parts']and q['extension_line_parts']for q in controls))

    def test_nearby_wall_without_ticks_is_not_a_dimension(self):
        segments,spans,_=drawing()
        segments=[q for q in segments if q['width']<.5]
        controls,_=dimension_candidates(segments,spans)
        self.assertEqual(controls,[])

    def test_wrong_printed_scale_and_wrong_existing_cad_do_not_pass(self):
        segments,spans,expected=drawing()
        controls,_=dimension_candidates(segments,spans)
        self.assertEqual(validate_candidates(controls,[200])['status'],'needs_review')
        self.assertFalse(validate_candidates(controls,existing_scale=expected*1.02)['existing_cad_scale_validated'])

    def test_anchored_conflict_cannot_be_discarded_to_make_scale_pass(self):
        segments,spans,_=drawing()
        controls,_=dimension_candidates(segments,spans)
        controls[0]['length_pt']/=1.02
        controls[0]['scale_mm_per_pt']*=1.02
        result=validate_candidates(controls)
        self.assertEqual(result['status'],'needs_review')
        self.assertEqual(len(result['anchored_conflicts']),1)

    def test_short_anchored_dimension_within_absolute_tolerance_stays_in_control(self):
        segments,spans,factor=drawing()
        controls,_=dimension_candidates(segments,spans)
        changed=next(row for row in controls if row['label_mm']==900)
        changed['length_pt']+=5/factor
        changed['scale_mm_per_pt']=changed['label_mm']/changed['length_pt']
        result=validate_candidates(controls,existing_scale=factor)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertTrue(result['fit_and_holdout_chains_disjoint'])
        self.assertEqual(len(result['controls']),len(controls))
        row=next(row for row in result['controls'] if row['span_index']==changed['span_index'])
        self.assertAlmostEqual(row['residual_mm'],5)
        self.assertFalse(result['anchored_conflicts'])

    @staticmethod
    def _perturbed(indices,ratio,interval_counts=None):
        segments,spans,_=drawing(interval_counts=interval_counts)
        controls,_=dimension_candidates(segments,spans)
        for i in indices:
            controls[i]['length_pt']/=ratio
            controls[i]['scale_mm_per_pt']*=ratio
        return controls

    def test_one_outlier_among_many_agreeing_dimensions_is_tolerated_as_a_question(self):
        many=((6,6,6,6),(6,6,6,6))
        result=validate_candidates(self._perturbed([0],1.02,many))
        self.assertEqual(result['status'],'needs_review')
        self.assertTrue(result['geometry_checks_passed'])
        tolerated=tolerate_outliers(result)
        self.assertEqual(tolerated['status'],'dimension_checks_passed')
        self.assertEqual(tolerated['outlier_tolerance']['rule'],'few_outliers_among_many_agreeing')
        self.assertEqual(len(tolerated['outlier_tolerance']['documentation_questions']),1)
        self.assertEqual(len(tolerated['anchored_conflicts']),1)
        self.assertEqual(tolerated['mm_per_pdf_point_fitted'],result['mm_per_pdf_point_fitted'])

    def test_too_many_outliers_still_block(self):
        many=((6,6,6,6),(6,6,6,6))
        result=validate_candidates(self._perturbed([0,7,14,21,28],1.02,many))
        self.assertGreaterEqual(len(result['anchored_conflicts']),5)
        self.assertIsNone(tolerate_outliers(result))

    def test_outliers_agreeing_with_each_other_are_a_second_scale_not_a_typo(self):
        many=((6,6,6,6),(6,6,6,6))
        result=validate_candidates(self._perturbed([0,7],2,many))
        self.assertTrue(result['geometry_checks_passed'])
        self.assertEqual(len(result['anchored_conflicts']),2)
        self.assertIsNone(tolerate_outliers(result))
        apart=validate_candidates(self._perturbed([0],2,many))
        self.assertIsNotNone(tolerate_outliers(apart))

    def test_copies_of_one_outlying_dimension_are_not_a_second_scale(self):
        # Object 346, building 7: «1205» on a 1444 mm interval, repeated in the mirrored section of the plan.
        many=((6,6,6,6),(6,6,6,6))
        rows=self._perturbed([0,1],2,many)
        self.assertEqual(rows[0]['label_mm'],rows[1]['label_mm'])
        self.assertAlmostEqual(rows[0]['length_pt'],rows[1]['length_pt'],places=6)
        result=validate_candidates(rows)
        self.assertEqual(len(result['anchored_conflicts']),2)
        tolerated=tolerate_outliers(result)
        self.assertEqual(tolerated['status'],'dimension_checks_passed')
        self.assertEqual(tolerated['outlier_tolerance']['rule'],'few_outliers_among_many_agreeing')
        self.assertEqual(len(tolerated['outlier_tolerance']['documentation_questions']),2)

    def test_single_outlier_needs_many_agreeing_unless_it_is_gross(self):
        slight=validate_candidates(self._perturbed([0],1.02))
        self.assertLess(len(slight['controls']),20)
        self.assertIsNone(tolerate_outliers(slight))
        gross=tolerate_outliers(validate_candidates(self._perturbed([0],3)))
        self.assertEqual(gross['status'],'dimension_checks_passed')
        self.assertEqual(gross['outlier_tolerance']['rule'],'single_gross_outlier')

    def test_labels_adding_up_to_an_interval_with_a_missing_tick_agree_with_the_sheet(self):
        # Object 346: the middle tick of a chain is not found, «4200» and «6200» land on one 10400 mm interval.
        segments,spans,expected=drawing(missing_ticks={(0,2,1)})
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)
        tolerance=result['outlier_tolerance']
        self.assertEqual(tolerance['rule'],'explained_outliers_only')
        self.assertEqual(tolerance['documentation_questions'],[])
        self.assertEqual([(q['reason'],q['labels_mm'])for q in tolerance['explained_outliers']],
            [('labels_of_one_tick_interval_add_up_to_its_length',[4200,6200])])
        self.assertAlmostEqual(tolerance['explained_outliers'][0]['interval_mm'],10400,places=3)

    def test_labels_not_adding_up_to_their_interval_stay_outliers(self):
        segments,spans,_=drawing(missing_ticks={(0,2,1)},labels={(0,2,1):6500})
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans)
        self.assertEqual(result['status'],'needs_review')
        self.assertNotIn('outlier_tolerance',result)

    def test_extra_number_on_an_interval_confirmed_by_its_label_is_explained(self):
        # Object 346: «14580» matches its interval, a stray «1000» sits on the same dimension line.
        segments,spans,_=drawing()
        row=next(q for q in spans if q['text']=='6200')
        stray={**row,'text':'1000','quad':[(x+12,y)for x,y in row['quad']],'bbox':[row['bbox'][0]+12,row['bbox'][1],
            row['bbox'][2]+12,row['bbox'][3]]}
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans+[stray])
        self.assertEqual(result['status'],'dimension_checks_passed')
        explained=result['outlier_tolerance']['explained_outliers']
        self.assertEqual([(q['reason'],q['labels_mm'])for q in explained],[('extra_label_on_a_confirmed_tick_interval',[1000])])

    def test_outlier_tolerance_never_overrides_failed_geometry_or_printed_scale(self):
        segments,spans,_=drawing()
        controls,_=dimension_candidates(segments,spans)
        controls[0]['length_pt']/=3;controls[0]['scale_mm_per_pt']*=3
        wrong_print=validate_candidates(controls,[200])
        self.assertFalse(wrong_print['geometry_checks_passed'])
        self.assertIsNone(tolerate_outliers(wrong_print))
        one_axis=validate_candidates([q for q in controls if round(q['axis_angle_deg'])%180==round(controls[0]['axis_angle_deg'])%180])
        self.assertIsNone(tolerate_outliers(one_axis))


if __name__=='__main__':unittest.main()
