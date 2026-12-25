"""Схема несущих конструкций с осями «5.1», «5.А» и компоновочной схемой других корпусов."""

import math

import pymupdf
import pytest

from cad_monolith import line_plans
from cad_monolith.axis_leaders import follow_leaders
from cad_monolith.axis_markers import Bubble
from cad_monolith.params import load_params

R = 11.0
XS = {str(n): 100.0 + 90*n for n in range(1, 6)}
YS = dict(zip("АБВГД", (560.0, 470.0, 400.0, 300.0, 200.0), strict=True))
ROW, COLUMN = 640.0, 100.0


def _bubble(page: pymupdf.Page, x: float, y: float, label: str, font: pymupdf.Font) -> None:
    page.draw_rect((x-R, y-R, x+R, y+R), color=None, fill=(1, 1, 1))
    pts = [(x+R*math.cos(j*math.pi/12), y+R*math.sin(j*math.pi/12)) for j in range(24)]
    for a, b in zip(pts, [*pts[1:], pts[0]], strict=True):
        page.draw_line(a, b, width=0.24)
    writer = pymupdf.TextWriter(page.rect)
    writer.append((x-font.text_length(label, 9)/2, y+3), label, font=font, fontsize=9)
    writer.write_text(page)


def _sheet(
    *, rename: dict[str, str] | None = None, kink: str | None = None, kink_line: bool = True,
    foreign: tuple[float, float] | None = None, overview: float = 760.0,
) -> pymupdf.Document:
    names = rename or {}
    pdf = pymupdf.open()
    page = pdf.new_page(width=900, height=900)
    font = pymupdf.Font("cjk")
    writer = pymupdf.TextWriter(page.rect)
    writer.append((200, 60), "Схема расположения несущих конструкций 2 этажа", font=font)
    writer.write_text(page)
    dash = "[14 3 2 3] 0"
    for n, x in XS.items():
        page.draw_line((x, ROW-R), (x, 150), width=0.24, dashes=dash)
        _bubble(page, x, ROW, names.get(n, f"5.{n}"), font)
    for ch, y in YS.items():
        center = y
        if ch == kink:
            center = y+8
            page.draw_line((COLUMN+R, center), (COLUMN+R+8, center), width=0.24)
            page.draw_line((COLUMN+R+8, center), (COLUMN+R+15, y), width=0.24)
            if kink_line:
                page.draw_line((COLUMN+R+15, y), (600, y), width=0.24, dashes=dash)
        else:
            page.draw_line((COLUMN+R, y), (600, y), width=0.24, dashes=dash)
        _bubble(page, COLUMN, center, names.get(ch, f"5.{ch}"), font)
    # Компоновочная схема: только крайние оси, в том числе своего корпуса.
    for i, label in enumerate(("4.1", "4.9", "4.А", "4.И", "5.1", "5.5", "5.А", "5.Д")):
        _bubble(page, 130+50*(i % 4), overview+40*(i//4), label, font)
    if foreign:
        _bubble(page, *foreign, "4.Б", font)
    return pymupdf.open("pdf", pdf.tobytes())


def _locate(pdf: pymupdf.Document) -> line_plans.Plan | None:
    assert line_plans.is_line_plan(pdf[0])
    return line_plans.locate(pdf[0], load_params())


def _check(plan: line_plans.Plan | None) -> None:
    assert plan is not None
    assert plan.axes.building_suffix == "5"
    assert set(plan.axes.x_labels.values()) == {f"5.{n}" for n in XS}
    assert set(plan.axes.y_labels.values()) == {f"5.{ch}" for ch in YS}
    assert plan.axes.x_by_num == pytest.approx({int(n): x for n, x in XS.items()}, abs=0.1)
    assert plan.axes.y_by_let == pytest.approx(YS, abs=0.1)


def test_dotted_scheme_ignores_overview_of_other_buildings() -> None:
    _check(_locate(_sheet()))


def test_overview_right_under_the_axis_row_is_not_part_of_the_plan() -> None:
    _check(_locate(_sheet(overview=ROW+2.5*R)))


def test_foreign_mark_inside_the_plan_is_refused() -> None:
    assert _locate(_sheet(foreign=(330, 350))) is None


@pytest.mark.parametrize("rename", [{"1": "З.1", "А": "З.А"}, {"Г": "5Г"}])
def test_misprinted_marks(rename: dict[str, str]) -> None:
    if "Г" in rename:
        _check(_locate(_sheet(rename=rename)))
        return
    words: list[tuple[float, float, float, float, str]] = [
        (0., 0., 9., 9., s) for s in ("З.1", "3.2", "3.3", "3.4", "З.А", "3.Б", "3.В", "3.Г")]
    assert {w[4] for w in line_plans._scheme_dot_words(words)} == {
        "3/1", "3/2", "3/3", "3/4", "3/А", "3/Б", "3/В", "3/Г"}


def test_missing_dot_does_not_duplicate_an_existing_axis() -> None:
    names = [f"6.{c}" for c in "1234АБВГ"]
    words = [(0., 0., 9., 9., s) for s in [*names, "6Г", "4Ж"]]
    assert sorted(w[4] for w in line_plans._scheme_dot_words(words)) == sorted(
        s.replace(".", "/") for s in names)


def test_two_full_grids_are_ambiguous() -> None:
    words = [(0., 0., 9., 9., f"{b}.{c}") for b in "56" for c in "1234АБВГ"]
    assert line_plans._scheme_dot_words(words) == []


def test_kinked_leader_gives_the_axis_position() -> None:
    _check(_locate(_sheet(kink="В")))


def test_kinked_leader_without_axis_line_is_refused() -> None:
    assert _locate(_sheet(kink="В", kink_line=False)) is None


def test_dimension_tick_at_the_shelf_end_is_not_a_leader() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.draw_line((111, 100), (130, 100), width=0.24)
        page.draw_line((130, 100), (132, 102.4), width=0.24)
        ring = Bubble(100, 100, R)
        assert follow_leaders({"5/А": [ring]}, page.get_drawings()) == {"5/А": [ring]}


def test_misprinted_word_in_the_title_is_still_a_scheme() -> None:
    assert line_plans.TITLE.search("Схема расположения несущих консрукций 2-9 этажей")
    assert not line_plans.TITLE.search("Схема расположения свай")
