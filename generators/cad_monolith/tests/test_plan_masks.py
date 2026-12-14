from dataclasses import replace

import pymupdf
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from cad_monolith.params import load_params
from cad_monolith.plan_masks import Layers, MaskProfile, extract, separate
from cad_monolith.scale import STATUS_CONFIRMED, ScaleInfo

SCALE = ScaleInfo(STATUS_CONFIRMED, 100, "axis_grid", "dimension_checks_passed", None)
WIN = (0.,0.,500.,500.)


def test_review_does_not_double_count_voids_or_promote_exclusions() -> None:
    outer = box(10,10,490,490)
    shaft = box(50,50,150,150)
    island = box(60,60,90,90)
    wall = box(200,100,230,200)
    pin = box(300,300,303,303)
    stamp = box(320,400,390,480)
    slab = outer.difference(unary_union([shaft,wall,pin]))
    layers = Layers("vector")
    separate(layers,[slab,island,slab],[wall],box(*WIN).difference(stamp),outer,100,MaskProfile())
    assert layers.rings == 4
    gap, = layers.openings
    assert gap.equals(shaft.difference(island))
    assert {f.reason for f in layers.review} == {"vertical_contact","small_ring","exclusion"}
    assert all(f.origin == "ring" for f in layers.review)
    assert unary_union(layers.slab).equals(slab.union(island).difference(stamp))


def test_vector_clip_preserves_hole_and_rejects_nearby_section() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500,height=500)
        stream = pdf.get_new_xref()
        pdf.update_object(stream,"<<>>")
        pdf.update_stream(stream,b"""
            .88 g q 50 50 300 300 re 90 90 50 50 re W* n 0 0 400 400 re f Q
            420 300 40 40 re f
        """)
        page.set_contents(stream)
        result = extract(pdf,page,WIN,[],[(80,160,340,440)],[SCALE],"horizontal",
                         load_params(None),MaskProfile())
        assert result.source == "vector"
        assert len(result.slab) == 1
        assert result.openings[0].equals(box(90,360,140,410))
        assert [(f.origin, f.reason) for f in result.review] == [("slab", "outside_grid")]


def test_edge_contact_and_nested_island_do_not_duplicate_opening() -> None:
    outer = box(10,10,490,490)
    shaft = box(30,30,300,300)
    inside = box(80,80,200,200)
    small = box(90,90,120,120)
    wall = box(20,30,31,300)
    layers = Layers("tiles")
    separate(layers,[outer.difference(shaft),inside.difference(small)],[wall],
             box(*WIN),outer,100,MaskProfile())
    assert len(layers.openings) == 2
    expected = shaft.difference(inside).difference(wall).union(small)
    assert unary_union(layers.openings).equals(expected)


def test_slab_supports_overhang_column_but_not_remote_fragment() -> None:
    column = box(410,200,430,220)
    remote = box(470,200,490,220)
    layers = Layers("tiles")
    separate(layers,[box(10,10,450,450)],[column,remote],box(*WIN),box(50,50,400,400),
             100,MaskProfile())
    assert len(layers.vertical) == 1 and layers.vertical[0].equals(column)
    assert len(layers.review) == 1 and layers.review[0].shape.equals(remote)
    assert layers.review[0].origin == "vertical"


@pytest.mark.parametrize("factor", [None,0,float("nan"),200])
def test_cannot_borrow_scale_from_neighbour(factor: float | None) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        with pytest.raises(ValueError,match="scale"):
            extract(pdf,page,WIN,[],[WIN,WIN],[SCALE,replace(SCALE,mm_per_pt=factor)],
                    "combined",load_params(None),MaskProfile())
