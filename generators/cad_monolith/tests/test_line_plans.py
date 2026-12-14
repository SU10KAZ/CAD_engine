from itertools import pairwise

import pymupdf
from shapely.geometry import LineString, box

from cad_monolith.line_plans import stable_outline
from cad_monolith.params import load_params
from cad_monolith.pipeline import sheet_kind


def test_fragment_title_not_in_drawing_directory() -> None:
    params = load_params()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_font(fontname="cyr", fontbuffer=pymupdf.Font("cjk").buffer)
        title = "Фрагмент фундаментной плиты в осях А-Б"
        page.insert_text((20, 70), title, fontname="cyr")
        assert sheet_kind(page, params) == ("foundation", title)
        page.insert_text((20, 30), "Ведомость графической части", fontname="cyr")
        page.insert_text((20, 90), "Плита перекрытия в осях 1-4", fontname="cyr")
        page.insert_text((20, 110), "Фрагмент плиты покрытия в осях А-Б", fontname="cyr")
        assert sheet_kind(page, params) == (None, None)


def test_outline_requires_closed_linework_and_vertical_support() -> None:
    window = box(0, 0, 1200, 1200)
    shell = box(120, 120, 1080, 1080)
    edge = [(LineString([a, b]), 1.0) for a, b in pairwise(shell.exterior.coords)]
    wall = box(200, 200, 220, 280)
    shape, rescued = stable_outline(edge, window, wall, round_pens=True)
    assert shape is not None and shape.symmetric_difference(shell).area < 1e-6 and not rescued
    assert stable_outline(edge[:-1], window, wall, round_pens=True)[0] is None
    outside = box(0, 0, 50, 50)
    assert stable_outline(edge, window, outside, round_pens=True)[0] is None
