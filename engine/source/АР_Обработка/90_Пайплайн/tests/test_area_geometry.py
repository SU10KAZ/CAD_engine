"""Empty and degenerate geometry must not crash a sheet (shapely 2: GeometryCollection.boundary is None)."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shapely.geometry import GeometryCollection,LineString,MultiPolygon,Point,Polygon,box,mapping,shape
from shapely.ops import unary_union
from area_geometry import area_boundary,area_part
from plan_layers import StrokeIndex


def strip_scene():
    """2000 x 100 mm white strip with two black faces, two end caps and diagonal hatching (scale 1 mm/unit)."""
    black=(0,0,0)
    strokes=[{'source_path':1,'part':0,'points':[(0,0),(2000,0)],'color':black},
             {'source_path':2,'part':0,'points':[(0,100),(2000,100)],'color':black},
             {'source_path':3,'part':0,'points':[(0,0),(0,100)],'color':black},
             {'source_path':4,'part':0,'points':[(2000,0),(2000,100)],'color':black}]
    for index,x in enumerate(range(100,1900,150)):
        strokes.append({'source_path':10+index,'part':0,'points':[(x,5),(x+90,95)],'color':black})
    return [{'source_path':100,'fill':[1,1,1],'geometry':mapping(box(0,0,2000,100))}],strokes


class AreaPartTests(unittest.TestCase):
    def test_collection_keeps_polygon_and_reports_zero_area_line(self):
        source=GeometryCollection([box(0,0,10,5),LineString([(10,5),(10,9)])])
        self.assertIsNone(source.boundary)
        area,dropped=area_part(source)
        self.assertEqual(area.geom_type,'Polygon')
        self.assertAlmostEqual(area.area,50)
        self.assertEqual(dropped,[{'geom_type':'LineString','length_pdf_pt':4.0}])
        self.assertIsNotNone(area.boundary)

    def test_empty_collection_is_empty_area_with_boundary(self):
        for empty in(unary_union([]),GeometryCollection(),Polygon(),MultiPolygon()):
            area,dropped=area_part(empty)
            self.assertTrue(area.is_empty)
            self.assertEqual(dropped,[])
            self.assertIsNotNone(area.boundary)
            self.assertEqual(area_boundary(empty).length,0)

    def test_wholly_degenerate_collection_reports_every_piece(self):
        area,dropped=area_part(GeometryCollection([LineString([(0,0),(3,4)]),Point(1,1)]))
        self.assertTrue(area.is_empty)
        self.assertEqual([q['geom_type']for q in dropped],['LineString','Point'])
        self.assertAlmostEqual(dropped[0]['length_pdf_pt'],5)

    def test_polygons_pass_unchanged(self):
        polygon=box(0,0,2,2);multi=MultiPolygon([box(0,0,1,1),box(3,3,4,4)])
        self.assertIs(area_part(polygon)[0],polygon)
        self.assertIs(area_part(multi)[0],multi)
        nested=GeometryCollection([multi,LineString([(5,5),(6,6)])])
        area,dropped=area_part(nested)
        self.assertEqual(area.geom_type,'MultiPolygon')
        self.assertAlmostEqual(area.area,2)
        self.assertEqual(len(dropped),1)

    def test_missing_geometry_is_an_error_not_a_default(self):
        with self.assertRaises(ValueError):area_part(None)


class StrokeSupportTests(unittest.TestCase):
    def test_missing_boundary_raises_value_error(self):
        index=StrokeIndex([{'source_path':1,'part':0,'points':[(0,0),(10,0)]}])
        with self.assertRaises(ValueError):index.support(None,.004)

    def test_degenerate_region_boundary_supports_like_its_area(self):
        index=StrokeIndex([{'source_path':1,'part':0,'points':[(0,0),(10,0)]}])
        region=GeometryCollection([box(0,0,10,5),LineString([(10,5),(10,9)])])
        self.assertAlmostEqual(index.support(area_part(region)[0].boundary,.004),10)
        self.assertEqual(index.support(Polygon().boundary,.004),0)


class EmptyExclusionTests(unittest.TestCase):
    """A sheet without monolith and insulation passes an empty union as `excluded`."""

    def test_source_hatched_strips_without_excluded_material(self):
        from source_hatched_strips import detect
        underlays,strokes=strip_scene()
        found,variant=detect(underlays,strokes,1,unary_union([]))
        self.assertEqual(variant['status'],'source_longitudinal_wall_face_intervals')
        self.assertEqual(len(found),1)
        self.assertAlmostEqual(shape(found[0]['geometry']).area,200000)

    def test_source_hatched_strips_same_result_with_empty_polygon(self):
        from source_hatched_strips import detect
        underlays,strokes=strip_scene()
        first,_=detect(underlays,strokes,1,unary_union([]))
        second,_=detect(underlays,strokes,1,Polygon())
        self.assertEqual(first,second)

    def test_other_detectors_accept_empty_excluded_material(self):
        from source_hatched_cells_global import detect as cells
        from connected_hatched_regions import detect as connected
        underlays,strokes=strip_scene()
        for detect in(cells,connected):
            result,variant=detect(underlays,strokes,1,unary_union([]))
            self.assertIsInstance(result,list)
            self.assertIn('status',variant)

    def test_degenerate_underlay_collection_is_measured_by_its_area(self):
        from source_hatched_strips import detect
        underlays,strokes=strip_scene()
        underlays[0]['geometry']=mapping(GeometryCollection([box(0,0,2000,100),LineString([(2000,100),(2000,140)])]))
        found,_=detect(underlays,strokes,1,unary_union([]))
        self.assertEqual(len(found),1)


if __name__=='__main__':
    unittest.main()
