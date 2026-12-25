"""Засечки размеров не голосуют за штриховку и не снимают настоящую. Геометрия — с листов КР."""

from __future__ import annotations

from collections.abc import Iterator

import pymupdf
import pytest

from cad_monolith import line_plans, page_cache
from cad_monolith.axes import Axes
from cad_monolith.context import Ctx
from cad_monolith.hatch_family import HatchStyle, family_style, leading_style
from cad_monolith.params import load_params
from cad_monolith.vertical import run_hatch

type XY = tuple[float, float]
type Color = tuple[float, float, float]
SIZE = 700.0
WIN = (10.0, 10.0, 690.0, 690.0)
NET = (50.0, 240.0, 650.0, 460.0)
K = 100 * 25.4 / 72
BLACK: Color = (0.0, 0.0, 0.0)
AXES = Axes({1: 60.0}, {"А": 260.0}, [], [])
CONCRETE = HatchStyle(0.24, 135, BLACK)


class Sheet:
    """Сырой поток PDF: Shape.finish() сам замыкает путь и меняет вид элемента."""

    def __init__(self) -> None:
        self.ops: list[str] = []

    def line(self, a: XY, b: XY, pen: float, color: Color = BLACK) -> None:
        self.ops.append(
            f"{pen} w {color[0]} {color[1]} {color[2]} RG {a[0]:.4f} {SIZE - a[1]:.4f} m"
            f" {b[0]:.4f} {SIZE - b[1]:.4f} l S"
        )

    def box(self, x: float, y: float, w: float, h: float, pen: float = 1.32) -> None:
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
            self.line(a, b, pen)

    def hatch(self, x: float, y: float, w: float, h: float, step: float = 3.0) -> None:
        """Штрихи x + y = const с общим началом узора: так штрихует AutoCAD."""
        n = int((x + y) // step) + 1
        while n * step < x + y + w + h - 1e-9:
            c = n * step
            top = (min(x + w, c - y), max(y, c - x - w))
            low = (max(x, c - y - h), min(y + h, c - x))
            if top[0] - low[0] > 1e-6:
                self.line(low, top, 0.24)
            n += 1

    def columns(self, n: int) -> None:
        for i in range(n):
            x, y = 60 + 46 * (i % 12), 260 + 60 * (i // 12)
            self.box(x, y, 12, 12)
            self.hatch(x, y, 12, 12)

    def ticks(
        self, n: int, pen: float, y0: float = 40, *, color: Color = BLACK, bent: int = 0,
        mirror: bool = False,
    ) -> None:
        """Засечки двумя половинами встык; у `bent` из каждых 20 вторая на 1° круче."""
        s = -1.0 if mirror else 1.0
        for i in range(n):
            x, y = 40 + 12.0 * (i % 50), y0 + 14 * (i // 50)
            self.line((x - 2.4 * s, y + 2.4), (x, y), pen, color)
            self.line((x, y), (x + (2.52 if i % 20 < bent else 2.4) * s, y - 2.4), pen, color)

    def add(self, doc: pymupdf.Document) -> None:
        page = doc.new_page(width=SIZE, height=SIZE)
        xref = doc.get_new_xref()
        doc.update_object(xref, "<<>>")
        doc.update_stream(xref, "\n".join(self.ops).encode())
        page.set_contents(xref)


@pytest.fixture
def doc() -> Iterator[pymupdf.Document]:
    with pymupdf.open() as opened:
        yield opened


def _ctx(page: pymupdf.Page) -> Ctx:
    return Ctx(page, load_params(None), page_cache.drawings(page), WIN, K, None)


def _found(doc: pymupdf.Document) -> tuple[list[HatchStyle | None], list[int]]:
    """Цепочка line_plans: голоса листов → стиль семейства → вертикали каждого листа."""
    votes = {n: leading_style(_ctx(doc[n])) for n in range(len(doc))}
    found = []
    for n in votes:
        style, refs = family_style(votes, n)
        plan = line_plans.Plan(AXES, WIN, NET, WIN, style, tuple(refs))
        found.append(sum(e.cls == "vertical" for e in line_plans.extract(_ctx(doc[n]), plan, K)))
    return list(votes.values()), found


def test_ticks_in_the_hatch_bucket_do_not_silence_it(doc: pymupdf.Document) -> None:
    layout = [(30, 10), (30, 10), (30, 10), (6, 80), (6, 80)]
    for columns, ticks in layout:
        sheet = Sheet()
        sheet.columns(columns)
        sheet.ticks(ticks, 0.24)
        sheet.add(doc)
    assert _found(doc) == ([CONCRETE] * 5, [c for c, _ in layout])


def test_halves_in_neighbour_angles_do_not_vote(doc: pymupdf.Document) -> None:
    sheet = Sheet()
    sheet.columns(8)
    sheet.ticks(150, 0.84, bent=9)
    sheet.add(doc)
    assert leading_style(_ctx(doc[0])) == CONCRETE


def test_many_tick_styles_do_not_push_hatch_out(doc: pymupdf.Document) -> None:
    sheet = Sheet()
    sheet.columns(8)
    for i, pen in enumerate((0.84, 0.6, 0.48)):
        sheet.ticks(30, pen, 40 + 30 * i)
        sheet.ticks(30, pen, 140 + 30 * i, mirror=True)
    sheet.add(doc)
    assert leading_style(_ctx(doc[0])) == CONCRETE


@pytest.mark.parametrize(
    ("pen", "color"), [(0.84, BLACK), (0.24, (0.5, 0.5, 0.5)), (0.28, BLACK)]
)
def test_family_hint_does_not_pick_ticks(
    doc: pymupdf.Document, pen: float, color: Color
) -> None:
    for _ in range(5):
        sheet = Sheet()
        sheet.columns(30)
        sheet.ticks(150, pen, color=color)
        sheet.add(doc)
    assert _found(doc) == ([CONCRETE] * 5, [30] * 5)


def test_family_style_beats_frequent_hatch_of_other_color(doc: pymupdf.Document) -> None:
    """Серая штриховка кладки чаще чёрной: стиль семейства берётся точно, вместе с цветом."""
    sheet = Sheet()
    sheet.columns(6)
    for i in range(80):
        sheet.line((40 + 7 * i, 606), (46 + 7 * i, 600), 0.24, (0.5, 0.5, 0.5))
    sheet.add(doc)
    ctx = _ctx(doc[0])
    assert len(run_hatch(ctx, style=CONCRETE.signature)) == 6
    assert ctx.log["hatch_selected"]["color"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("piece", [48.0, 24.0, 18.0, 12.0, 6.0])
def test_wall_in_pieces_keeps_its_hatch(doc: pymupdf.Document, piece: float) -> None:
    """Штрих через общую грань кусков записан двумя отрезками встык."""
    sheet = Sheet()
    for row in range(4):
        x = 42.0
        while x + piece <= 640:
            sheet.box(x, 60 + 90 * row, piece, 6)
            sheet.hatch(x, 60 + 90 * row, piece, 6)
            x += piece
    sheet.add(doc)
    assert leading_style(_ctx(doc[0])) == CONCRETE


def test_equal_layers_along_a_wall_keep_their_hatch(doc: pymupdf.Document) -> None:
    """Два слоя одной толщины: каждый штрих — две равные половины, но концы стоят на контуре."""
    sheet = Sheet()
    for y in (60, 66):
        sheet.box(42, y, 300, 6)
        sheet.hatch(42, y, 300, 6)
    sheet.add(doc)
    assert leading_style(_ctx(doc[0])) == CONCRETE


def test_only_ticks_find_nothing(doc: pymupdf.Document) -> None:
    sheet = Sheet()
    sheet.ticks(60, 0.84)
    sheet.add(doc)
    ctx = _ctx(doc[0])
    assert run_hatch(ctx) == []
    assert ctx.log["warning"] == "hatch_signature_not_found"
