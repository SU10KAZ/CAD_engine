import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from shapely.geometry import Polygon
from door_detector import Element,circle_arc
from quantized_door_arcs import grid_certificate,detect


class QuantizedArcTests(unittest.TestCase):
    def test_actual_source_grid_bounds_circle_residual_without_replacing_vertices(self):
        # Seven CAD vertices, rounded to the source's 0.06 pt grid. This is a
        # genuine quarter circle whose coarse export fails the strict 2 mm fit.
        pts=[(956.402099609375,655.7999877929688),(954.662109375,655.6199951171875),
            (953.10205078125,654.9599609375),(951.7220458984375,653.8800048828125),
            (950.64208984375,652.5),(949.9820556640625,650.9400024414062),(949.7420654296875,649.2000122070312)]
        scale=105.8346;el=Element(1,0,[(x*scale,-y*scale)for x,y in pts],False)
        self.assertIsNone(circle_arc(el));cert=grid_certificate(el,scale);self.assertIsNotNone(cert)
        self.assertAlmostEqual(cert['vertex_quantum_pdf_pt'],.06,places=3)
        fitted=circle_arc(el,{**__import__('door_detector').CIRCLE,'max_residual_mm':cert['maximum_circle_residual_mm']})
        self.assertIsNotNone(fitted);self.assertFalse(cert['source_vertices_replaced'])

    def test_bare_coarse_arc_and_quantized_ellipse_are_not_door_blocks(self):
        scale=100;pts=[tuple(np.round(np.array([700*math.cos(a),700*math.sin(a)])/6)*6)for a in np.linspace(0,math.pi/2,7)]
        el=Element(1,0,pts,False);found,_=detect([el],scale,Polygon())
        self.assertTrue(all(not q['leaf_source']for q in found))
        ellipse=Element(2,0,[(round(700*math.cos(a)/6)*6,round(1100*math.sin(a)/6)*6)for a in np.linspace(0,math.pi/2,7)],False)
        self.assertEqual(detect([ellipse],scale,Polygon()),([],[]))
