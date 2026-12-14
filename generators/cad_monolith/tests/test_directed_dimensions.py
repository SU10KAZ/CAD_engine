import math

import pymupdf
import pytest
from shapely.geometry import box

from cad_monolith.directed_dimensions import Dimension, fit_dimensions, inspect_view
from cad_monolith.plan_masks import MaskProfile, control_window, directed_layers, roof_pair
from cad_monolith.scale import ScaleInfo

WIN = (0.,0.,500.,500.)
SCALE = ScaleInfo("confirmed", 50, "dimension_chains", "dimension_checks_passed", None)


def test_independent_oblique_spans_and_contradiction() -> None:
    first = [Dimension((0,0),(60,80),5000),Dimension((60,80),(120,160),5000)]
    second = [Dimension((0,0),(80,-60),5000),Dimension((80,-60),(160,-120),5000)]
    assert fit_dimensions(first+second,.005) == 50
    assert fit_dimensions(first+second+[Dimension((0,0),(0,100),5100)],.005) is None
    duplicate = Dimension((60,80),(140,20),5000)
    assert fit_dimensions([*first,second[0],duplicate],.005) is None
    assert fit_dimensions(first+first,.005) is None


def test_polygon_label_needs_radial_line_and_paired_ticks() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500,height=500)
        for y in (50,150):
            page.draw_polyline([(50+10*math.cos(i*math.pi/12),y+10*math.sin(i*math.pi/12))
                                for i in range(25)],fill=(1,1,1),color=None)
            page.insert_text((47,y+4),"2",fontsize=10)
        page.draw_line((60,50),(140,50),width=.3)
        for y in (100,200,300,350,400):
            extension = 4.25 if y >= 300 else 0
            page.draw_line((80-extension,y),(180+extension,y),width=.5)
            tick_y = y+1 if y == 400 else y
            for x in ([78,80,180] if y == 350 else [80,180]):
                page.draw_line((x,tick_y),(x+2,tick_y-2),width=.8)
                if y!=200 or x==80:
                    page.draw_line((x,tick_y),(x-2,tick_y+2),width=.8)
            page.insert_text((118.88,y-1),"5000",fontsize=10)
        assert inspect_view(page,WIN)[1] == [Dimension((80,100),(180,100),5000)]
        markers, spans = inspect_view(page,WIN, overrun=True)
        assert [m.label for m in markers] == ["2"]
        assert spans == [Dimension((80,y),(180,y),5000) for y in (100,300)]
        assert inspect_view(page,(20.,80.,300.,250.)) == ([],[])


def test_legend_sample_inside_roi_is_not_concrete() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500,height=500)
        page.insert_font(fontname="synthetic",fontbuffer=pymupdf.Font("china-s").buffer)
        page.insert_text((95,65),"- монолитные железобетонные вертикальные конструкции",
                         fontname="synthetic",fontsize=9)
        for r in [(40,56,85,66),(220,190,230,220)]:
            page.draw_rect(r,color=None,fill=(.4,.4,.4))
        page.draw_rect((300,100,310,130),color=None,fill=(.8,.8,.8))
        layers, grays = directed_layers(page,WIN,[],WIN,SCALE,"vertical",MaskProfile())
        assert grays == [102]
        assert len(layers.vertical) == 1
        assert layers.vertical[0].equals(box(220,190,230,220))
        assert not layers.review


def test_overlapping_roof_views_use_one_fill_and_disjoint_controls() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500,height=500)
        page.insert_font(fontname="synthetic",fontbuffer=pymupdf.Font("china-s").buffer)
        page.insert_text((50,40),"Плита покрытия в осях",fontname="synthetic",fontsize=9)
        page.insert_text((50,245),"Схема расположения парапетов",fontname="synthetic",fontsize=9)
        page.draw_rect((60,65,390,220),color=None,fill=(.92,.92,.92))
        page.draw_rect((60,270,390,425),color=None,fill=(.95,.95,.95))
        roof = (0.,0.,500.,300.)
        other = (0.,200.,500.,500.)
        assert roof_pair(page,[other,roof]) == (roof,other)
        assert control_window(roof,other) == (0.,0.,500.,200.)
        layers,_ = directed_layers(
            page,roof,[],roof,SCALE,"horizontal",MaskProfile(),neighbor=other
        )
        assert len(layers.slab) == 1
        assert layers.slab[0].equals(box(60,65,390,220))
        page.insert_text((50,485),"Плита покрытия",fontname="synthetic",fontsize=9)
        with pytest.raises(ValueError,match="ambiguous_roof"):
            roof_pair(page,[other,roof])


def test_different_adjacent_gray_is_review_only_and_cut_edge_is_rejected() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500,height=500)
        page.draw_rect((40,80,200,230),color=None,fill=(.92,.92,.92))
        page.draw_rect((200,80,300,230),color=None,fill=(.7,.7,.7))
        layers, _ = directed_layers(page,WIN,[],WIN,SCALE,"horizontal",MaskProfile())
        assert layers.slab[0].equals(box(40,80,200,230))
        assert [f.reason for f in layers.review] == ["adjacent_fill"]
        with pytest.raises(ValueError,match="incomplete_layers"):
            directed_layers(page,WIN,[(100,0,500,500)],WIN,SCALE,"horizontal",MaskProfile())
