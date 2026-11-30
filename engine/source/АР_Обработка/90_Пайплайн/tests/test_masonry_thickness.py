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
import plan_layers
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

    def export(self,rows):
        # 10 mm per pt; rows are PDF-pt masonry fills of the scene
        scene=SimpleNamespace(layers={k:{'polygons':[],'lines':[]}for k in fp.STYLES})
        scene.layers['masonry']['polygons']=list(fp.polygon_parts(unary_union([row['geometry']for row in rows])))
        data={'summary':{'pdf_page':1,'mm_per_pdf_point':10,'crop_pdf_display_pt':[0,0,200,100],
                         'source_sha256':'synthetic','dataset_id':'synthetic'},'door_assemblies':[],
              'masonry':[{**row,'geometry':__import__('shapely').geometry.mapping(row['geometry'])}for row in rows]}
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=cad_export(data,scene,folder)
            doc=p.ezdxf.readfile(folder/result['file'])
            by_layer={}
            for entity in doc.modelspace():
                if entity.dxftype()=='HATCH':by_layer.setdefault(entity.dxf.layer,[]).append(entity)
        return result,by_layer

    def test_class_only_masonry_goes_to_its_own_layer(self):
        wall=box(0,0,40,20)                                    # 400 x 200 mm
        touching=box(30,0,60,20)                               # class-only, overlaps the wall: its overlap stays with the wall
        free=box(100,0,124,2)                                  # class-only, 240 x 20 mm, nothing near
        rows=[{'geometry':wall},{'geometry':touching,'hint_class_only':True},{'geometry':free,'hint_class_only':True}]
        result,layers=self.export(rows)
        self.assertEqual(result['audit_errors'],0)
        self.assertEqual(result['layers']['masonry_ai_class'],2)
        self.assertEqual(len(layers['01_КЛАДКА_ПО_КЛАССУ_ИИ']),2)
        xdata=layers['01_КЛАДКА_ПО_КЛАССУ_ИИ'][0].get_xdata('AR_PLAN_PASS')
        self.assertEqual(xdata[0].value,'masonry_ai_class')
        block=result['masonry_by_thickness']
        self.assertEqual(block['area_check']['status'],'passed')
        total=sum(row['area_m2']for row in block['classes'].values())
        self.assertAlmostEqual(total,(40*20*100)/1e6,places=3)   # only the wall: class-only parts are not in the thickness classes

    def test_without_class_only_rows_no_layer_and_same_thickness_layers(self):
        rows=[{'geometry':box(0,0,40,20)},{'geometry':box(100,0,124,2)}]
        result,layers=self.export(rows)
        self.assertNotIn('masonry_ai_class',result['layers'])
        self.assertNotIn('01_КЛАДКА_ПО_КЛАССУ_ИИ',layers)
        block=result['masonry_by_thickness']
        self.assertAlmostEqual(sum(row['area_m2']for row in block['classes'].values()),(400*200+240*20)/1e6,places=4)

    def test_hint_wall_masonry_goes_to_its_own_layer(self):
        source='operator_hint_parallel_source_lines_without_hatch'
        wall=box(0,0,40,20)                                    # 400 x 200 mm
        hint=box(100,0,124,10)                                 # 240 x 100 mm, built from the hint
        touching=box(30,0,60,20)                               # hint, overlaps the wall: its overlap stays with the wall
        rows=[{'geometry':wall},{'geometry':hint,'geometry_source':source},{'geometry':touching,'geometry_source':source}]
        result,layers=self.export(rows)
        self.assertEqual(result['audit_errors'],0)
        self.assertEqual(result['layers']['masonry_hint_wall'],2)
        self.assertEqual(len(layers['01_КЛАДКА_ПО_ПОДСКАЗКЕ']),2)
        self.assertEqual(layers['01_КЛАДКА_ПО_ПОДСКАЗКЕ'][0].get_xdata('AR_PLAN_PASS')[0].value,'masonry_hint_wall')
        block=result['masonry_by_thickness']
        self.assertEqual(block['area_check']['status'],'passed')
        total=sum(row['area_m2']for row in block['classes'].values())
        self.assertAlmostEqual(total,(40*20*100)/1e6,places=3)   # only the wall: hint parts are not in the thickness classes
        self.assertNotIn('01_КЛАДКА_100',layers)

    def test_without_hint_wall_rows_no_hint_layer(self):
        result,layers=self.export([{'geometry':box(0,0,40,20)}])
        self.assertNotIn('masonry_hint_wall',result['layers'])
        self.assertNotIn('01_КЛАДКА_ПО_ПОДСКАЗКЕ',layers)

    def test_class_glazing_goes_to_its_own_layer(self):
        scene=SimpleNamespace(layers={k:{'polygons':[],'lines':[]}for k in fp.STYLES})
        scene.layers['masonry']['polygons']=[box(0,0,40,20)]
        # two overlapping fills of the class give one polygon; a far one gives a second
        rows=[{'geometry':__import__('shapely').geometry.mapping(g)}for g in(box(100,0,160,11),box(150,0,190,11),box(300,0,320,11))]
        data={'summary':{'pdf_page':1,'mm_per_pdf_point':10,'crop_pdf_display_pt':[0,0,400,100],
                         'source_sha256':'synthetic','dataset_id':'synthetic'},'door_assemblies':[],'masonry':[],'glazing_class':rows}
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=cad_export(data,scene,folder)
            doc=p.ezdxf.readfile(folder/result['file'])
            found=[e for e in doc.modelspace()if e.dxf.layer=='04_ОСТЕКЛЕНИЕ_ПО_КЛАССУ_ИИ']
        self.assertEqual(result['audit_errors'],0)
        self.assertEqual(result['layers']['glazing_ai_class'],2)
        self.assertEqual([e.dxftype()for e in found],['HATCH','HATCH'])
        self.assertEqual(found[0].get_xdata('AR_PLAN_PASS')[0].value,'glazing_ai_class')

    def test_without_class_glazing_no_glazing_layer(self):
        result,layers=self.export([{'geometry':box(0,0,40,20)}])
        self.assertNotIn('glazing_ai_class',result['layers'])
        self.assertNotIn('04_ОСТЕКЛЕНИЕ_ПО_КЛАССУ_ИИ',layers)

    def export_insulation(self,rows):
        """rows: (polygon, template_id or None); the scene insulation is the union of all, with a hatch line per row."""
        from shapely.geometry import mapping
        scene=SimpleNamespace(layers={k:{'polygons':[],'lines':[]}for k in fp.STYLES})
        scene.layers['masonry']['polygons']=[box(0,100,40,120)]
        scene.layers['insulation']['polygons']=list(fp.polygon_parts(unary_union([g for g,_ in rows])))
        scene.layers['insulation']['lines']=[LineString([(g.bounds[0]+1,g.bounds[1]+1),(g.bounds[2]-1,g.bounds[3]-1)])for g,_ in rows]
        data={'summary':{'pdf_page':1,'mm_per_pdf_point':10,'crop_pdf_display_pt':[0,0,400,200],
                         'source_sha256':'synthetic','dataset_id':'synthetic'},'door_assemblies':[],'masonry':[],
              'insulation':[{'geometry':mapping(g),**({'template_id':t}if t else{})}for g,t in rows]}
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as temporary:
            folder=Path(temporary);result=cad_export(data,scene,folder)
            doc=p.ezdxf.readfile(folder/result['file'])
            by_layer={}
            for entity in doc.modelspace():by_layer.setdefault(entity.dxf.layer,[]).append(entity)
        return result,by_layer

    def test_class_insulation_goes_to_its_own_layer_engine_insulation_stays(self):
        own=box(0,0,40,2);klass=box(100,0,140,2);far=box(300,0,340,2)
        rows=[(own,None),(klass,plan_layers.CLASS_INSULATION_TEMPLATE_ID),(far,plan_layers.CLASS_INSULATION_TEMPLATE_ID)]
        result,layers=self.export_insulation(rows)
        self.assertEqual(result['audit_errors'],0)
        self.assertEqual(result['layers']['insulation_ai_class'],2)
        self.assertEqual(result['layers']['insulation'],2)   # one fill and its hatch line
        hatches=lambda name:[e for e in layers[name]if e.dxftype()=='HATCH']
        self.assertEqual(len(hatches('05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ')),2)
        self.assertEqual(hatches('05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ')[0].get_xdata('AR_PLAN_PASS')[0].value,'insulation_ai_class')
        self.assertEqual(len(hatches('05_УТЕПЛИТЕЛЬ')),1)
        # hatch lines follow their fill
        self.assertEqual(len([e for e in layers['05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ']if e.dxftype()=='LWPOLYLINE']),2)
        self.assertEqual(len([e for e in layers['05_УТЕПЛИТЕЛЬ']if e.dxftype()=='LWPOLYLINE']),1)

    def test_without_class_insulation_no_class_layer(self):
        result,layers=self.export_insulation([(box(0,0,40,2),None)])
        self.assertNotIn('insulation_ai_class',result['layers'])
        self.assertNotIn('05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ',layers)
        self.assertEqual(len([e for e in layers['05_УТЕПЛИТЕЛЬ']if e.dxftype()=='HATCH']),1)

    def test_class_insulation_overlapping_engine_insulation_keeps_the_overlap_on_engine_layer(self):
        rows=[(box(0,0,40,2),None),(box(30,0,70,2),plan_layers.CLASS_INSULATION_TEMPLATE_ID)]
        result,layers=self.export_insulation(rows)
        own=[e for e in layers['05_УТЕПЛИТЕЛЬ']if e.dxftype()=='HATCH']
        klass=[e for e in layers['05_УТЕПЛИТЕЛЬ_ПО_КЛАССУ_ИИ']if e.dxftype()=='HATCH']
        self.assertEqual((len(own),len(klass)),(1,1))
        xs=lambda hatch:[point[0]for point in hatch.paths[0].vertices]
        self.assertAlmostEqual(max(xs(own[0])),400,delta=1)       # 0..40 pt, 10 mm per pt: the overlap is not in the class layer
        self.assertAlmostEqual(min(xs(klass[0])),400,delta=1)     # 40..70 pt: the part outside the engine insulation

    def test_helper_layers_have_aux_prefix_and_materials_do_not(self):
        for key in('walls','boards','frame_zone','screens','cladding'):
            self.assertTrue(mt.cad_layer_name(fp.STYLES[key][2]).startswith('AUX_'),key)
        for key in('monolith','insulation','doors'):
            self.assertEqual(mt.cad_layer_name(fp.STYLES[key][2]),fp.STYLES[key][2])


if __name__=='__main__':unittest.main()
