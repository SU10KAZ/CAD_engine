import pymupdf
from shapely.geometry import box

from cad_monolith.slab_frames import slab_frames


def test_paired_frame_requires_both_cells_and_unique_containment() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.insert_font(fontname="synthetic", fontbuffer=pymupdf.Font("china-s").buffer)
        page.insert_text(
            (25, 32), "Плита покрытия. Верх на отм. +5,200", fontname="synthetic", fontsize=9
        )
        for x in (100, 200, 300):
            page.insert_text((x - 15, 100), "+5,100", fontsize=10)
            page.insert_text((x - 13, 114), "t=300", fontsize=10)
            for y in (89, 103):
                page.draw_line((x - 18, y), (x + 18, y), width=0.3)
                for side in (x - 18, x + 18):
                    page.draw_line((side, y), (side, y + 14), width=0.3)
            if x != 200:
                page.draw_line((x - 18, 117), (x + 18, 117), width=0.3)
        win = (0.0, 0.0, 400.0, 400.0)
        excluded = [(270.0, 50.0, 370.0, 150.0)]
        shape = box(55, 60, 150, 180)
        result = slab_frames(page, win, excluded, {"plate": shape})
        assert result.title_levels_mm == [5200]
        assert result.unmatched == 1
        (tag,) = result.frames
        assert (tag.element_id, tag.top_mm, tag.thickness_mm) == ("plate", 5100, 300)
        for choices in ({"plate": shape, "zone": shape}, {"cut": box(90, 60, 150, 180)}):
            assert slab_frames(page, win, excluded, choices).frames[0].element_id is None
