"""Masonry is split by local wall thickness; classes partition the area and go to their own DXF layers."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p
import full_plan_pass as fp
import masonry_thickness as mt
from architecture_transfer import cad_export
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union


def areas(by_class):
    return {name:sum(part.area for part in parts)for name,parts in by_class.items()}


class MasonryThicknessTests(unittest.TestCase):
    def test_t_junction_of_200_and_80_gives_two_classes(self):
        shape_=unary_union([box(0,0,3000,200),box(1460,200,1540,2200)])
        by_class,source=mt.split_masonry([shape_])
        a=areas(by_class)
        self.assertAlmostEqual(a['200'],3000*200,delta=1)
        self.assertAlmostEqual(a['80'],80*2000,delta=1)
        self.assertEqual((a['100'],a['undetermined']),(0,0))
        self.assertEqual((len(by_class['200']),len(by_class['80'])),(1,1))
        self.assertAlmostEqual(sum(a.values()),source,delta=1)

    def test_l_corner_100_stays_one_class(self):
        shape_=unary_union([box(0,0,2000,100),box(0,100,100,1500)])
        by_class,source=mt.split_masonry([shape_])
        a=areas(by_class)
        self.assertAlmostEqual(a['100'],source,delta=1)
        self.assertEqual((a['80'],a['200'],a['undetermined']),(0,0,0))

    def test_thick_block_400_is_undetermined(self):
        by_class,source=mt.split_masonry([box(0,0,400,400)])
        a=areas(by_class)
        self.assertAlmostEqual(a['undetermined'],source,delta=1)
        self.assertEqual((a['80'],a['100'],a['200']),(0,0,0))
        report=mt.thickness_report(by_class,source)
        self.assertIsNone(report['classes']['undetermined']['axis_length_m'])

    def test_area_is_preserved_on_rotated_and_holed_shapes(self):
        from shapely import affinity
        ring=box(0,0,3000,3000).difference(box(150,150,2850,2850))
        shape_=unary_union([ring,box(1400,150,1480,2850)])
        for item in (shape_,affinity.rotate(shape_,23,origin=(0,0))):
            by_class,source=mt.split_masonry([item])
            self.assertLessEqual(abs(sum(areas(by_class).values())-source)/source,1e-6)
            self.assertEqual(mt.thickness_report(by_class,source)['area_check']['status'],'passed')

    def test_small_bump_is_attached_to_the_neighbour_class(self):
        wall=unary_union([box(0,0,3000,200),box(1000,200,1060,220)])
        by_class,source=mt.split_masonry([wall])
        a=areas(by_class)
        self.assertAlmostEqual(a['200'],source,delta=1)
        self.assertEqual(a['80'],0)
        self.assertEqual(len(by_class['200']),1)

    def test_areal_keeps_area_of_collection_with_lines(self):
        square=box(0,0,100,100)
        collection=GeometryCollection([square,LineString([(200,0),(300,0)]),LineString([(200,10),(300,10)])])
        result=mt._areal(collection)
        self.assertIn(result.geom_type,('Polygon','MultiPolygon'))
        self.assertAlmostEqual(result.area,square.area,delta=1e-6)

    def test_areal_returns_polygon_and_multipolygon_as_is(self):
        polygon=box(0,0,100,100)
        multi=MultiPolygon([box(0,0,10,10),box(50,50,60,60)])
        self.assertIs(mt._areal(polygon),polygon)
        self.assertIs(mt._areal(multi),multi)

    def test_areal_gives_empty_polygon_without_areas(self):
        for geometry in (GeometryCollection([LineString([(0,0),(10,0)])]),GeometryCollection(),Polygon()):
            result=mt._areal(geometry)
            self.assertEqual(result.geom_type,'Polygon')
            self.assertTrue(result.is_empty)

    def test_split_polygon_partitions_wall_with_150_stub(self):
        shape_=unary_union([box(0,0,3000,200),box(1000,200,1150,1500)])
        result=mt.split_polygon(shape_)
        a=areas(result)
        self.assertAlmostEqual(sum(a.values()),shape_.area,delta=1)
        self.assertAlmostEqual(a['200'],3000*200,delta=1)
        self.assertAlmostEqual(a['100'],150*1300,delta=1)
        self.assertEqual((a['80'],a['undetermined']),(0,0))

    def test_axis_length_is_area_over_nominal(self):
        by_class,source=mt.split_masonry([box(0,0,5000,100)])
        report=mt.thickness_report(by_class,source)
        self.assertAlmostEqual(report['classes']['100']['axis_length_m'],5.0,places=3)
        self.assertAlmostEqual(report['classes']['100']['area_m2'],0.5,places=4)

    def test_area_check_fails_without_raising(self):
        by_class,source=mt.split_masonry([box(0,0,5000,100)])
        report=mt.thickness_report(by_class,source*1.1)
        self.assertEqual(report['area_check']['status'],'failed')

    def test_cad_export_writes_thickness_layers_and_aux_prefixes(self):
        scene=SimpleNamespace(layers={k:{'polygons':[],'lines':[]}for k in fp.STYLES})
        scene.layers['masonry']['polygons']=[unary_union([box(0,0,300,20),box(146,20,154,200)])]
        scene.layers['masonry']['lines']=[__import__('shapely').geometry.LineString([(0,0),(10,5)])]
        scene.layers['walls']['lines']=[__import__('shapely').geometry.LineString([(0,0),(10,0)])]
        data={'summary':{'pdf_page':1,'mm_per_pdf_point':10,'crop_pdf_display_pt':[0,0,100,100],
                         'source_sha256':'synthetic','dataset_id':'synthetic'},'door_assemblies':[]}
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=cad_export(data,scene,folder)
            doc=p.ezdxf.readfile(folder/result['file'])
            layers={e.dxf.layer:e.dxftype()for e in doc.modelspace()}
            names={e.dxf.layer for e in doc.modelspace()}
            self.assertEqual(result['audit_errors'],0)
        self.assertIn('01_КЛАДКА_200',names)
        self.assertIn('01_КЛАДКА_80',names)
        self.assertIn('AUX_КЛАДКА_ШТРИХОВКА',names)
        self.assertIn('AUX_КОНТУРЫ_СТЕН',names)
        self.assertNotIn('01_КЛАДКА_И_ПЕРЕГОРОДКИ',names)
        self.assertNotIn('01_КОНТУРЫ_СТЕН',names)
        self.assertEqual(layers['01_КЛАДКА_200'],'HATCH')
        block=result['masonry_by_thickness']
        self.assertEqual(block['area_check']['status'],'passed')
        self.assertEqual(block['classes']['200']['polygons'],1)
        self.assertEqual(block['classes']['80']['polygons'],1)

    def test_helper_layers_have_aux_prefix_and_materials_do_not(self):
        for key in('walls','boards','frame_zone','screens','cladding'):
            self.assertTrue(mt.cad_layer_name(fp.STYLES[key][2]).startswith('AUX_'),key)
        for key in('monolith','insulation','doors'):
            self.assertEqual(mt.cad_layer_name(fp.STYLES[key][2]),fp.STYLES[key][2])


if __name__=='__main__':unittest.main()
