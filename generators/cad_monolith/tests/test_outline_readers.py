"""Контур конструкции читается одинаково, каким бы оператором PDF его ни записал CAD."""

from __future__ import annotations

import pymupdf
import pytest
from shapely.geometry import Polygon, box

from cad_monolith import page_cache
from cad_monolith.beams import find_beams
from cad_monolith.context import Ctx
from cad_monolith.elements import SLAB, El
from cad_monolith.foundation import run_foundation
from cad_monolith.hatch_family import leading_style
from cad_monolith.params import load_params
from cad_monolith.primitive_review import PrimitiveReview
from cad_monolith.slab import run_slab
from cad_monolith.vertical import run_hatch

type XY = tuple[float, float]
K = 100 * 25.4 / 72
W, H = 1000.0, 800.0
RECT = [(200.0, 250.0), (500.0, 250.0), (500.0, 450.0), (200.0, 450.0)]
TURNED = [(200.0, 250.0), (500.0, 280.0), (480.0, 480.0), (180.0, 450.0)]


def _page(doc: pymupdf.Document, ops: list[str], texts: list[tuple[float, float, str]]) -> Ctx:
    page = doc.new_page(width=W, height=H)
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, "\n".join(ops).encode())
    page.set_contents(xref)
    for x, y, text in texts:
        page.insert_text((x, y), text, fontsize=8)
    page = doc.reload_page(page)
    win = (60.0, 60.0, 940.0, 740.0)
    return Ctx(page, load_params(None), page_cache.drawings(page), win, K, None)


def _path(pts: list[XY], pen: float, how: str) -> str:
    """`lines` — каждая сторона отдельно; `loop` — одним путём; `B` — с белой заливкой."""
    p = [f"{x:.4f} {H - y:.4f}" for x, y in pts]
    head = f"{pen} w 0 0 0 RG 1 1 1 rg "
    if how == "lines":
        return head + " ".join(
            f"{a} m {b} l S" for a, b in zip(p, p[1:] + p[:1], strict=True)
        )
    if how == "B":
        return f"{head}{p[0]} m {' '.join(f'{b} l' for b in p[1:])} h B"
    return f"{head}{p[0]} m {' '.join(f'{b} l' for b in p[1:] + p[:1])} S"


def _kinds(ctx: Ctx, pen: float) -> set[str]:
    return {
        f"{d['type']}:{i[0]}" for d in ctx.drawings if round(d["width"] or 0, 2) == pen
        for i in d["items"]
    }


@pytest.mark.parametrize("corners", [RECT, TURNED])
def test_foundation_zone_does_not_depend_on_primitive(corners: list[XY]) -> None:
    texts = [(320.0, 340.0, "-3.000"), (320.0, 352.0, "t=800")]
    with pymupdf.open() as doc:
        areas = []
        for how in ("lines", "loop"):
            ctx = _page(doc, [_path(corners, 0.85, how)], texts)
            assert _kinds(ctx, 0.85) <= ({"s:l"} if how == "lines" else {"s:qu", "s:re"})
            areas.append([round(e.geom.area) for e in run_foundation(ctx)])
    assert areas[0] == areas[1] == [round(Polygon(corners).area)]


def test_filled_and_stroked_columns_and_slab_are_read() -> None:
    column = [(100.0, 100.0), (112.0, 100.0), (112.0, 112.0), (100.0, 112.0)]
    strokes = [
        f"0.24 w {100 + max(0, c - 12)} {H - 100 - min(12, c)} m"
        f" {100 + min(12, c)} {H - 100 - max(0, c - 12)} l S"
        for c in range(3, 24, 3)
    ]
    texts = [(250.0, 330.0, "+3.000"), (250.0, 342.0, "t=200")]
    with pymupdf.open() as doc:
        ctx = _page(doc, [_path(column, 1.32, "B"), *strokes], [])
        assert _kinds(ctx, 1.32) <= {"fs:qu", "fs:re"}
        assert [round(c.poly.area) for c in run_hatch(ctx)] == [144]
        slab = _page(doc, [_path(RECT, 1.32, "B")], texts)
        found, _, _ = run_slab(slab)
        assert [round(e.geom.area) for e in found] == [60000]


def test_filled_shapes_do_not_vote_for_hatch() -> None:
    """К6 стр. 34: сотни залитых фигур с косыми сторонами."""
    ops = [
        _path([(100 + 12 * i, 200), (106 + 12 * i, 194), (108 + 12 * i, 200)], 0.24, "B")
        for i in range(40)
    ]
    with pymupdf.open() as doc:
        ctx = _page(doc, ops, [])
        assert _kinds(ctx, 0.24) == {"fs:l"}
        assert leading_style(ctx) is None


def test_beam_line_with_fill_is_read() -> None:
    outer = [(194.3, 244.3), (505.7, 244.3), (505.7, 455.7), (194.3, 455.7)]
    texts = [(300.0, 220.0, "Бм-1"), (300.0, 232.0, "200x600(h)")]
    zone = El("s1", SLAB, Polygon(RECT), {"t_mm": 200})
    with pymupdf.open() as doc:
        areas = []
        for how in ("lines", "loop", "B"):
            ctx = _page(doc, [_path(outer, 1.32, how)], [])
            assert _kinds(ctx, 1.32) <= {"lines": {"s:l"}, "loop": {"s:qu", "s:re"}}.get(
                how, {"fs:qu", "fs:re"}
            )
            words = [
                (x, y - 8, x + 40, y, text, 0, 0, i) for i, (x, y, text) in enumerate(texts)
            ]
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(page_cache, "words", lambda _page, found=words: found)
                beams = find_beams(ctx, [zone], (1.32, 2.76))
            areas.append(round(sum(b.geom.area for b in beams)))
    assert areas[0] > 0
    assert areas == [areas[0]] * 3


def test_label_frame_in_one_path_is_a_missing_opening() -> None:
    texts = [(300.0, 350.0, "shaft")]
    window = box(60, 60, 940, 740)
    with pymupdf.open() as doc:
        ctx = _page(doc, [_path(TURNED, 0.5, "loop")], texts)
        assert _kinds(ctx, 0.5) == {"s:qu"}
        review = PrimitiveReview(ctx.page, (60.0, 60.0, 940.0, 740.0), window)
        (frame,) = review.missing(window, Polygon())
        assert frame.symmetric_difference(Polygon(TURNED)).area < 1
        assert review.evidence(Polygon(TURNED), 0.5)["edge_count"] == 4
