"""Перо контура плиты выбирают линии плана, а не рамка листа за его окном."""

from __future__ import annotations

import pymupdf
import pytest

from cad_monolith import page_cache
from cad_monolith.context import Ctx
from cad_monolith.params import load_params
from cad_monolith.slab import run_slab

WIN = (100.0, 150.0, 600.0, 550.0)


@pytest.mark.parametrize("frame", ["none", "rect", "lines"])
def test_sheet_frame_outside_window_does_not_choose_slab_pen(frame: str) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=800, height=800)
        page.draw_rect(pymupdf.Rect(150, 200, 550, 500), width=1.32)
        if frame == "rect":
            page.draw_rect(pymupdf.Rect(20, 20, 780, 780), width=1.42)
        elif frame == "lines":
            corners = [(20, 20), (780, 20), (780, 780), (20, 780)]
            for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
                page.draw_line(a, b, width=1.42)
        for y, text in ((430, "+3.000"), (442, "t=200")):
            page.insert_text((200, y), text, fontsize=8)
        ctx = Ctx(page, load_params(None), page_cache.drawings(page), WIN, 100.0, None)
        slabs, _, _ = run_slab(ctx)
        assert ctx.log["outline_pens"] == [1.32, 2.76]
        assert [s.details["area_net_m2"] for s in slabs] == [1200.0]
