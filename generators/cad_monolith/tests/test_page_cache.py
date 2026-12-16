from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pymupdf
import pytest
import shapely

from cad_monolith import page_cache, version
from cad_monolith.axes import plan_words
from cad_monolith.dimension_ticks import controls
from cad_monolith.directed_dimensions import inspect_view


def test_shared_extraction_and_indexes() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.draw_line((50, 20), (50, 270))
        page.draw_line((220, 30), (280, 30))
        page.insert_text((60, 50), "left")
        page.insert_text((300, 50), "right")
        with (
            patch.object(page, "get_cdrawings", wraps=page.get_cdrawings) as paths,
            patch.object(page, "get_text", wraps=page.get_text) as text,
            patch.object(shapely, "STRtree", wraps=shapely.STRtree) as trees,
        ):
            for label, x in (("left", 0), ("right", 200)):
                win = (x, 0, x + 200, 200)
                assert len(page_cache.drawings(page, clip=pymupdf.Rect(win))) == 1
                assert plan_words(page, (x / 400, 0, (x + 200) / 400, 1))[0][4] == label
                controls(page, win)
                inspect_view(page, win)
            assert len(page_cache.drawings(page, extended=True)) == 2
            paths.assert_called_once_with(extended=True)
            assert text.call_count == 3  # весь лист и два разных нативных clip
            assert trees.call_count == 2


def test_extended_clip_hierarchy_and_plain_paths_share_one_read() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        stream = pdf.get_new_xref()
        pdf.update_object(stream, "<<>>")
        pdf.update_stream(stream, b"q 0 0 50 50 re W n 0 0 100 100 re f Q 10 0 20 20 re S")
        page.set_contents(stream)
        plain, extended = page.get_drawings(), page.get_drawings(extended=True)
        with patch.object(page, "get_cdrawings", wraps=page.get_cdrawings) as paths:
            assert page_cache.drawings(page) == plain
            assert page_cache.drawings(page, extended=True) == extended
            paths.assert_called_once_with(extended=True)


def test_native_geometry_matches_public_paths() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.draw_circle((40, 50), 15, fill=(0.8,))
        page.draw_quad(pymupdf.Quad((10, 5), (30, 2), (8, 24), (35, 25)))
        page.draw_rect((25, 30, 100, 100), color=None, fill=(1,))
        page.set_rotation(90)
        for extended in (False, True):
            expected = page.get_drawings(extended=extended)
            assert page_cache.drawings(page, extended=extended) == expected


def test_snapshot_isolation_and_native_clip() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((10, 50), "123456789")
        page.draw_line((50, 20), (50, 270))
        page.draw_rect((25, 30, 100, 100))
        clip = pymupdf.Rect(0, 0, 40, 100)
        page_cache.words(page).clear()
        assert page_cache.words(page, clip=clip) == page.get_text("words", clip=clip)
        assert page_cache.words(page) == page.get_text("words")
        page_cache.blocks(page, flags=0)[0]["lines"].clear()
        assert page_cache.blocks(page, flags=0) == page.get_text("dict", flags=0)["blocks"]
        paths = page_cache.drawings(page)
        with pytest.raises(FrozenInstanceError):
            paths[0]["items"][0][1].x = 0
        with pytest.raises(FrozenInstanceError):
            paths[1]["rect"].x0 = 0
        paths[0]["items"].clear()
        paths[1].clear()
        assert page_cache.drawings(page) == page.get_drawings()
        assert page_cache.drawings(page, extended=True) == page.get_drawings(extended=True)


def test_new_frame_version_and_page(monkeypatch: pytest.MonkeyPatch) -> None:
    with pymupdf.open() as pdf, pymupdf.open() as second:
        page = pdf.new_page(width=400, height=400)
        page.insert_text((10, 50), "top")
        other = second.new_page(width=400, height=400)
        other.insert_text((10, 50), "other")
        region = (0., 0., .5, .5)
        with patch.object(page, "get_text", wraps=page.get_text) as text:
            assert plan_words(page, region)[0][4] == "top"
            assert plan_words(other, region)[0][4] == "other"
            monkeypatch.setattr(version, "GENERATOR_VERSION", "next")
            assert plan_words(page, region)[0][4] == "top"
            page.set_rotation(90)
            assert not plan_words(page, region)
            page.set_cropbox(pymupdf.Rect(100, 0, 400, 400))
            assert not page_cache.words(page)
            page.insert_text((10, 70), "new")
            assert page_cache.words(page)[0][4] == "new"
            assert text.call_count == 5


def test_default_blocks_skip_images_at_extraction() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pix.clear_with(180)
        page.insert_image(pymupdf.Rect(10, 10, 110, 110), pixmap=pix)
        page.insert_text((10, 150), "slab")
        flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        with patch.object(page, "get_text", wraps=page.get_text) as text:
            blocks = page_cache.blocks(page)
            assert blocks == page_cache.blocks(page, flags=flags)
            text.assert_called_once_with("dict", flags=flags, clip=None)
        assert len(blocks) == 1
        assert blocks[0]["lines"][0]["spans"][0]["text"] == "slab"
        assert page_cache.images(page)[0]["width"] == 20
        explicit = page_cache.blocks(page, flags=pymupdf.TEXTFLAGS_DICT)
        assert any(b.get("image") for b in explicit)
        assert page_cache.blocks(page) == blocks


def test_image_table_is_private_and_reset_after_crop() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
        pix.clear_with(180)
        ref = page.insert_image(pymupdf.Rect(100, 100, 200, 200), pixmap=pix)
        with patch.object(page, "get_image_info", wraps=page.get_image_info) as images:
            page_cache.images(page, xrefs=True)[0].clear()
            assert page_cache.images(page, xrefs=True)[0]["xref"] == ref
            page.set_cropbox(pymupdf.Rect(50, 0, 400, 400))
            assert page_cache.images(page, xrefs=True)[0]["bbox"][0] == 50
            assert images.call_count == 2
