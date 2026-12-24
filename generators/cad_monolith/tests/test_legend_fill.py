"""Сплошная заливка по образцу условных обозначений. Только синтетика."""

import pymupdf
import pytest
from shapely.geometry import box

from cad_monolith import legend_fill
from cad_monolith.geometry_source import probe
from cad_monolith.params import load_params
from cad_monolith.plan_masks import MaskProfile, extract
from cad_monolith.scale import ScaleInfo

WIN = (0., 0., 600., 600.)
GRID = (60., 60., 270., 270.)
SCALE = ScaleInfo("confirmed", 70.55, "axis_grid", "dimension_checks_passed", None)
DARK, LIGHT, PALE = 192/255, 245/255, 248/255
COLUMN = (100., 100., 110., 140.)
VERTICAL = "- разрабатываемые вертикальные конструкции"
OPENING = "- проем в вертикальной конструкции"
SURFACE = "- поверхность фундамента паркинга"


def _page(pdf: pymupdf.Document) -> pymupdf.Page:
    page = pdf.new_page(width=600, height=600)
    page.insert_font(fontname="synthetic", fontbuffer=pymupdf.Font("china-s").buffer)
    return page


def _row(
    page: pymupdf.Page, y: float, text: str, tone: float | None, *, split: bool = False,
) -> None:
    """Строка условных обозначений: образец 33×10 pt слева и подпись."""
    if tone is not None:
        parts = [(300, y, 312, y+10), (321, y, 333, y+10)] if split else [(300, y, 333, y+10)]
        for part in parts:
            page.draw_rect(part, color=None, fill=(tone,)*3)
    page.insert_text((338, y+9), text, fontname="synthetic", fontsize=9)


def _fill(page: pymupdf.Page, rect: tuple[float, float, float, float], tone: float) -> None:
    page.draw_rect(rect, color=None, fill=(tone,)*3)


def _vertical(page: pymupdf.Page) -> legend_fill.LegendFill | None:
    return legend_fill.vertical_fill(page, probe(page, WIN).paints, box(*WIN))


def test_tone_of_the_vertical_sample_selects_plan_fills() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, (50, 50, 280, 280), LIGHT)
        _fill(page, COLUMN, DARK)
        _row(page, 500, VERTICAL, DARK)
        _row(page, 526, OPENING, DARK, split=True)
        _row(page, 552, SURFACE, LIGHT)
        found = _vertical(page)
        assert found is not None and found.tone == 192 and found.sample.text == VERTICAL
        # Ни образец, ни куски образца «проём» в маску не идут.
        assert len(found.shapes) == 1 and found.shapes[0].equals(box(*COLUMN))


def test_gray_fill_without_a_sample_proves_nothing() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, (50, 50, 280, 280), LIGHT)
        _fill(page, COLUMN, DARK)
        # Подпись есть, образца нет: условный знак задан линией.
        _row(page, 500, "- ж.б. вертикальные конструкции", None)
        _row(page, 552, SURFACE, LIGHT)
        assert _vertical(page) is None


def test_elevation_label_next_to_a_fill_is_not_a_legend_row() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, (300, 200, 333, 210), DARK)
        page.insert_text((338, 209), "-10,750", fontname="synthetic", fontsize=9)
        _fill(page, COLUMN, DARK)
        rows, pieces = legend_fill.samples(page, probe(page, WIN).paints)
        assert not rows and pieces.is_empty


def test_same_tone_under_another_caption_is_ambiguous() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, COLUMN, DARK)
        _row(page, 500, VERTICAL, DARK)
        _row(page, 526, "- контур нижележащих конструкций", DARK)
        with pytest.raises(ValueError, match="ambiguous_legend"):
            _vertical(page)


def test_two_vertical_samples_of_different_tone_are_ambiguous() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, COLUMN, DARK)
        _row(page, 500, VERTICAL, DARK)
        _row(page, 526, "- существующие вертикальные конструкции", .5)
        with pytest.raises(ValueError, match="ambiguous_legend"):
            _vertical(page)


def test_sample_far_from_the_caption_or_of_wrong_shape_is_not_a_sample() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, COLUMN, DARK)
        # Квадрат вместо вытянутого образца и прямоугольник в 60 pt от подписи.
        _fill(page, (323, 500, 333, 510), DARK)
        _fill(page, (240, 526, 273, 536), DARK)
        page.insert_text((338, 509), VERTICAL, fontname="synthetic", fontsize=9)
        page.insert_text((338, 535), VERTICAL, fontname="synthetic", fontsize=9)
        assert _vertical(page) is None


def test_sample_before_text_written_upwards() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, COLUMN, DARK)
        # Подпись идёт снизу вверх, образец стоит ниже её начала.
        _fill(page, (500, 405, 510, 438), DARK)
        page.insert_text((509, 400), VERTICAL, fontname="synthetic", fontsize=9, rotate=90)
        found = _vertical(page)
        assert found is not None and [s.equals(box(*COLUMN)) for s in found.shapes] == [True]


def _layers(page: pymupdf.Page, kind: str) -> list[str]:
    layers = extract(page.parent, page, WIN, [], [GRID], [SCALE], kind, load_params(None),
                     MaskProfile())
    return layers.notes


def test_extract_takes_solid_verticals_only_with_the_legend() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, (50, 50, 280, 280), LIGHT)
        _fill(page, COLUMN, DARK)
        assert _layers(page, "vertical") == ["weak_hatch", "missing_vertical"]
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, (50, 50, 280, 280), LIGHT)
        _fill(page, COLUMN, DARK)
        _row(page, 500, VERTICAL, DARK)
        _row(page, 526, OPENING, DARK, split=True)
        layers = extract(pdf, page, WIN, [], [GRID], [SCALE], "vertical", load_params(None),
                         MaskProfile())
        assert not layers.notes and layers.legend_fill is not None
        assert [pg.equals(box(*COLUMN)) for pg in layers.vertical] == [True]
        assert not layers.slab and not layers.review


def test_pale_fill_near_the_foundation_sample_is_not_taken_as_the_slab() -> None:
    with pymupdf.open() as pdf:
        page = _page(pdf)
        # План залит 248, образец «поверхность фундамента» — 245: это разные тона, и заливка
        # плана может накрывать чужие захватки. Палитра плит такой тон не берёт.
        _fill(page, (50, 50, 280, 280), PALE)
        _fill(page, (400, 50, 420, 70), PALE)
        _row(page, 552, SURFACE, LIGHT)
        assert _layers(page, "foundation") == ["missing_slab"]


def test_one_fill_is_not_a_vertical_and_a_slab_at_once() -> None:
    """Тон образца вертикалей попадает и в палитру плит: плитой он всё равно не становится."""
    gray, column = 220/255, box(100, 100, 130, 130)
    profile = MaskProfile()
    assert profile.gray_min <= 220 <= profile.gray_max
    with pymupdf.open() as pdf:
        page = _page(pdf)
        _fill(page, (50, 50, 280, 280), 240/255)
        # Вертикаль стоит на краю плиты: её заливка расширила бы и плиту.
        _fill(page, (270, 150, 300, 180), gray)
        _fill(page, column.bounds, gray)
        _row(page, 500, VERTICAL, gray)
        layers = extract(pdf, page, WIN, [], [GRID], [SCALE], "combined", load_params(None),
                         profile)
    assert not layers.notes and len(layers.vertical) == 2
    slab, = layers.slab
    assert slab.equals(box(50, 50, 280, 280))
