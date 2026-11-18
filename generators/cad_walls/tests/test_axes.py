"""Оси по маркам-кружкам листа: синтетические PDF, без клиентских данных."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pymupdf
import pytest

from cad_walls.axes import is_axis_label, read_axes
from cad_walls.errors import WallsError
from cad_walls.params import load_params
from tests import synth

D = 17.0
Mark = tuple[float, float, str]
Circle = tuple[float, float, float, str]  # центр x, y, диаметр, текст

P = load_params(None)


def _polygon(cx: float, cy: float, d: float, n: int = 20) -> list[tuple[float, float]]:
    return [
        (cx + d / 2 * math.cos(2 * math.pi * k / n), cy + d / 2 * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]


def make_sheet(
    path: Path, circles: Sequence[Circle], rotation: int = 0, as_polygon: bool = True
) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=600)
    for cx, cy, d, text in circles:
        if as_polygon:
            page.draw_polyline([*_polygon(cx, cy, d), _polygon(cx, cy, d)[0]], color=(0, 0, 0))
        else:
            page.draw_circle((cx, cy), d / 2, color=(0, 0, 0))
        if text:
            page.insert_text((cx - 5, cy + 3), text, fontsize=7, fontname="helv")
    if rotation:
        page.set_rotation(rotation)
    doc.save(str(path))
    doc.close()
    return path


def _items(block: dict[str, object]) -> dict[tuple[str, str], float]:
    items = cast(list[dict[str, object]], block["items"])
    return {(str(i["label"]), str(i["orient"])): cast(float, i["pos_pt"]) for i in items}


def _grid(row_y: float = 500.0, col_x: float = 40.0) -> list[Circle]:
    row: list[Circle] = [(100.0 + 80 * k, row_y, D, f"3.{k + 1}") for k in range(4)]
    col: list[Circle] = [(col_x, 100.0, D, "3.A"), (col_x, 300.0, D, "3.B")]
    return [*row, *col]


def test_row_vertical_column_horizontal(tmp_path: Path) -> None:
    block = read_axes(make_sheet(tmp_path / "a.pdf", _grid()), 0, P)
    assert block["status"] == "found"
    assert block["message"] is None
    assert block["diameter_pt"] == pytest.approx(D, abs=0.1)
    assert block["conflicts"] == []
    got = _items(block)
    assert got == {
        ("3.1", "vertical"): pytest.approx(100.0, abs=0.05),
        ("3.2", "vertical"): pytest.approx(180.0, abs=0.05),
        ("3.3", "vertical"): pytest.approx(260.0, abs=0.05),
        ("3.4", "vertical"): pytest.approx(340.0, abs=0.05),
        ("3.A", "horizontal"): pytest.approx(100.0, abs=0.05),
        ("3.B", "horizontal"): pytest.approx(300.0, abs=0.05),
    }
    orients = [i["orient"] for i in cast(list[dict[str, object]], block["items"])]
    assert orients == ["vertical"] * 4 + ["horizontal"] * 2
    first = cast(list[dict[str, object]], block["items"])[0]
    assert first["bubbles_pt"] == [[100.0, 500.0]]


def test_bezier_circles_also_work(tmp_path: Path) -> None:
    block = read_axes(make_sheet(tmp_path / "b.pdf", _grid(), as_polygon=False), 0, P)
    assert block["status"] == "found"
    assert len(_items(block)) == 6


def test_other_circles_ignored(tmp_path: Path) -> None:
    extra: list[Circle] = [(600.0, 200.0, 32.0, "12"), (650.0, 420.0, 22.5, "5")]
    block = read_axes(make_sheet(tmp_path / "c.pdf", [*_grid(), *extra]), 0, P)
    assert block["status"] == "found"
    assert ("12", "vertical") not in _items(block)
    assert len(_items(block)) == 6
    assert block["rejected"] == 2


def test_non_label_text_ignored(tmp_path: Path) -> None:
    grid = _grid()
    circles = [*grid, (500.0, 500.0, D, "Kv.1"), (580.0, 500.0, D, "")]
    block = read_axes(make_sheet(tmp_path / "d.pdf", circles), 0, P)
    assert len(_items(block)) == 6


def test_duplicate_label_on_both_sides_merged(tmp_path: Path) -> None:
    top: list[Circle] = [(100.0 + 80 * k, 60.0, D, f"3.{k + 1}") for k in range(3)]
    bottom: list[Circle] = [(100.0 + 80 * k, 500.0, D, f"3.{k + 1}") for k in range(3)]
    left: list[Circle] = [(40.0, 100.0, D, "3.A"), (40.0, 300.0, D, "3.B")]
    block = read_axes(make_sheet(tmp_path / "e.pdf", [*top, *bottom, *left]), 0, P)
    assert block["status"] == "found"
    items = cast(list[dict[str, object]], block["items"])
    first = next(i for i in items if i["label"] == "3.1")
    assert first["bubbles_pt"] == [[100.0, 60.0], [100.0, 500.0]]
    assert len(items) == 5


def test_conflicting_positions_dropped(tmp_path: Path) -> None:
    top: list[Circle] = [(100.0, 60.0, D, "3.1"), (180.0, 60.0, D, "3.2")]
    bottom: list[Circle] = [(130.0, 500.0, D, "3.1"), (180.0, 500.0, D, "3.2")]
    left: list[Circle] = [(40.0, 100.0, D, "3.A"), (40.0, 300.0, D, "3.B")]
    block = read_axes(make_sheet(tmp_path / "f.pdf", [*top, *bottom, *left]), 0, P)
    assert block["conflicts"] == ["3.1"]
    assert ("3.1", "vertical") not in _items(block)
    assert ("3.2", "vertical") in _items(block)
    assert block["status"] == "found"


def test_only_row_is_partial(tmp_path: Path) -> None:
    row: list[Circle] = [(100.0 + 80 * k, 500.0, D, f"3.{k + 1}") for k in range(3)]
    block = read_axes(make_sheet(tmp_path / "g.pdf", row), 0, P)
    assert block["status"] == "partial"
    assert "горизонтальные" in str(block["message"])
    assert len(_items(block)) == 3


def test_no_bubbles_is_missing(tmp_path: Path) -> None:
    block = read_axes(make_sheet(tmp_path / "h.pdf", []), 0, P)
    assert block["status"] == "missing"
    assert block["items"] == []
    assert block["diameter_pt"] is None
    assert block["message"]


def test_no_pdf_is_missing() -> None:
    block = read_axes(None, None, P)
    assert block["status"] == "missing"
    assert block["message"]


def test_bad_pdf_and_page(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    with pytest.raises(WallsError):
        read_axes(broken, 0, P)
    with pytest.raises(WallsError):
        read_axes(make_sheet(tmp_path / "i.pdf", _grid()), 5, P)


def test_rotated_page_uses_display_coordinates(tmp_path: Path) -> None:
    pdf = make_sheet(tmp_path / "j.pdf", _grid(), rotation=90)
    block = read_axes(pdf, 0, P)
    assert block["status"] == "found"
    # страница 800x600 после поворота на 90 градусов: x' = 600 - y, y' = x
    got = _items(block)
    assert got[("3.1", "horizontal")] == pytest.approx(100.0, abs=0.05)
    assert got[("3.4", "horizontal")] == pytest.approx(340.0, abs=0.05)
    assert got[("3.A", "vertical")] == pytest.approx(500.0, abs=0.05)
    assert got[("3.B", "vertical")] == pytest.approx(300.0, abs=0.05)


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("3.1", True),
        ("3.А", True),  # кириллица
        ("Г", True),
        ("Б/2", True),
        ("12", True),
        ("3-ЯЁ", True),
        ("4/5.1", True),  # общая ось соседних секций
        ("1/2.Д", True),
        ("12-14.Г", True),  # ось на несколько секций
        ("12/13", True),
        ("0Е", True),  # буквенная ось паркинга
        ("05", True),
        ("010", True),
        ("А.2", True),  # секция после оси (лист 31 АР1 объекта 393)
        ("Ж.2", True),
        ("4.2/1", True),
        ("11/3.2", True),  # ось 11 корпуса 3.2 (АР4 объекта 20-1-2022)
        ("А/3.1", True),
        ("1/4.1", True),
        ("1*", True),  # дополнительная ось
        ("А'", True),
        ("9′", True),
        ("1/Ж", True),  # корпус 1, ось Ж (объект 346)
        ("2/Е", True),
        ("2п", True),  # подземная часть (объект 346)
        ("21п", True),
        ("Цх", True),
        ("Юп", True),
        ("2пп", False),
        ("1/Жк", False),
        ("1**", False),
        ("А.", False),
        ("00Е", False),
        ("4/5/6.1", False),
        ("Кв.1", False),
        ("3.", False),
        ("1234", False),
        ("а", False),
        ("3.1 2", False),
        ("", False),
    ],
)
def test_label_regex(text: str, ok: bool) -> None:
    assert is_axis_label(text) is ok


def test_walls_json_has_axes_block(tmp_path: Path) -> None:
    doc, msp = synth.new_doc()
    synth.add_rect(msp, synth.MASONRY, 0, 0, 3000, 100)
    pdf = make_sheet(tmp_path / "plan.pdf", _grid())
    out = synth.run(tmp_path, doc, pdf, 0)
    axes = cast(dict[str, object], out["axes"])
    assert axes["status"] == "found"
    assert len(cast(list[object], axes["items"])) == 6
    without = synth.run(tmp_path, doc)
    assert cast(dict[str, object], without["axes"])["status"] == "missing"


def test_same_label_at_both_ends_is_not_a_row(tmp_path: Path) -> None:
    # Паркинг («0Е», «0Д»; в синтетике - латиница): горизонтальные оси подписаны на обоих концах,
    # вертикальных в ряд мало. Пара кружков одной марки на одной высоте ряда не образует - оси
    # уходят в колонки, а не в вертикальные.
    circles: list[Circle] = [
        (100.0, 100.0, D, "0E"),
        (700.0, 100.0, D, "0E"),
        (100.0, 200.0, D, "0D"),
        (700.0, 200.0, D, "0D"),
        (200.0, 550.0, D, "05"),
        (300.0, 550.0, D, "06"),
    ]
    block = read_axes(make_sheet(tmp_path / "k.pdf", circles), 0, P)
    assert block["status"] == "found"
    assert block["conflicts"] == []
    assert _items(block) == {
        ("05", "vertical"): pytest.approx(200.0, abs=0.05),
        ("06", "vertical"): pytest.approx(300.0, abs=0.05),
        ("0E", "horizontal"): pytest.approx(100.0, abs=0.05),
        ("0D", "horizontal"): pytest.approx(200.0, abs=0.05),
    }


def test_other_diameter_grid_with_row_and_column_is_added(tmp_path: Path) -> None:
    # Сводный план: секция 3 - кружки 17 пт, паркинг - 24 пт со своим рядом и колонкой.
    parking: list[Circle] = [
        (420.0, 60.0, 24.0, "01"),
        (520.0, 60.0, 24.0, "02"),
        (760.0, 150.0, 24.0, "0A"),
        (760.0, 250.0, 24.0, "0B"),
    ]
    block = read_axes(make_sheet(tmp_path / "l.pdf", [*_grid(), *parking]), 0, P)
    got = _items(block)
    assert block["diameter_pt"] == pytest.approx(D, abs=0.1)
    assert len(got) == 10
    assert got[("01", "vertical")] == pytest.approx(420.0, abs=0.05)
    assert got[("0B", "horizontal")] == pytest.approx(250.0, abs=0.05)


def test_other_diameter_single_row_is_not_axes(tmp_path: Path) -> None:
    # Ряд выносок другого диаметра без колонки осями не становится.
    callouts: list[Circle] = [(420.0 + 60 * k, 60.0, 26.0, str(k + 1)) for k in range(3)]
    block = read_axes(make_sheet(tmp_path / "m.pdf", [*_grid(), *callouts]), 0, P)
    assert len(_items(block)) == 6
    assert block["rejected"] == 3


def _dashed(page: pymupdf.Page, a: tuple[float, float], b: tuple[float, float]) -> None:
    """Штрихпунктир осевой линии отдельными отрезками: штрих 20 пт, точка 1,5 пт, разрывы 4 пт."""
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    s = 0.0
    while s < length:
        for piece in (20.0, 1.5):
            e = min(s + piece, length)
            page.draw_line((a[0] + ux * s, a[1] + uy * s), (a[0] + ux * e, a[1] + uy * e))
            s = e + 4.0
            if s >= length:
                break


def make_axis_sheet(
    path: Path,
    circles: Sequence[Circle],
    lines: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
    shx: bool = False,
    rotation: int = 0,
) -> Path:
    """Лист с линиями осей; при `shx` марки - не текстом, а аннотациями «AutoCAD SHX Text»."""
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=600)
    for cx, cy, d, text in circles:
        page.draw_polyline([*_polygon(cx, cy, d), _polygon(cx, cy, d)[0]], color=(0, 0, 0))
        if not text:
            continue
        if shx:
            annot = page.add_rect_annot(pymupdf.Rect(cx - 4, cy - 3, cx + 4, cy + 3))
            annot.set_info(title="AutoCAD SHX Text", content=text)
            annot.update()
        else:
            page.insert_text((cx - 5, cy + 3), text, fontsize=7, fontname="helv")
    for a, b in lines:
        _dashed(page, a, b)
    if rotation:
        page.set_rotation(rotation)
    doc.save(str(path))
    doc.close()
    return path


def _grid_lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Линии осей `_grid`: к кружкам не примыкают, проходят через их центры."""
    verticals = [((100.0 + 80 * k, 480.0), (100.0 + 80 * k, 60.0)) for k in range(4)]
    horizontals = [((60.0, y), (720.0, y)) for y in (100.0, 300.0)]
    return [*verticals, *horizontals]


def test_line_through_centre_beats_more_numerous_room_marks(tmp_path: Path) -> None:
    # Номера помещений в кружках другого диаметра стоят в ряд, и их больше, чем осей
    # (лист 31 АР1 объекта 393). Без линий выиграли бы они; линия через центр решает в пользу осей.
    rooms: list[Circle] = [(150.0 + 60 * k, 200.0, 24.0, str(47 + k)) for k in range(8)]
    without = read_axes(make_axis_sheet(tmp_path / "n0.pdf", [*_grid(), *rooms]), 0, P)
    assert ("47", "vertical") in _items(without)
    pdf = make_axis_sheet(tmp_path / "n.pdf", [*_grid(), *rooms], _grid_lines())
    block = read_axes(pdf, 0, P)
    assert block["status"] == "found"
    assert set(_items(block)) == {
        ("3.1", "vertical"),
        ("3.2", "vertical"),
        ("3.3", "vertical"),
        ("3.4", "vertical"),
        ("3.A", "horizontal"),
        ("3.B", "horizontal"),
    }
    assert block["rejected"] == 8
    assert block["diameter_pt"] == pytest.approx(D, abs=0.1)


def test_short_line_does_not_prove_a_bubble(tmp_path: Path) -> None:
    # Черта внутри кружка и короткая выноска - не линия оси: выбор остаётся по числу кружков.
    rooms: list[Circle] = [(150.0 + 60 * k, 200.0, 24.0, str(47 + k)) for k in range(8)]
    stubs = [((100.0 + 80 * k, 480.0), (100.0 + 80 * k, 470.0)) for k in range(4)]
    block = read_axes(make_axis_sheet(tmp_path / "o.pdf", [*_grid(), *rooms], stubs), 0, P)
    assert ("47", "vertical") in _items(block)


@pytest.mark.parametrize("rotation", [0, 90])
def test_marks_from_shx_annotations(tmp_path: Path, rotation: int) -> None:
    # Комплект 228-24 АР2: марки нарисованы шрифтом SHX, текст - только в аннотациях.
    pdf = make_axis_sheet(tmp_path / f"p{rotation}.pdf", _grid(), shx=True, rotation=rotation)
    block = read_axes(pdf, 0, P)
    assert block["status"] == "found"
    assert len(_items(block)) == 6
    if rotation:
        got = _items(block)
        assert got[("3.1", "horizontal")] == pytest.approx(100.0, abs=0.05)
        assert got[("3.A", "vertical")] == pytest.approx(500.0, abs=0.05)


def test_real_text_wins_over_shx(tmp_path: Path) -> None:
    # Если в кружке есть обычный текст, аннотации не склеиваются с ним в «3.13.1».
    pdf = make_axis_sheet(tmp_path / "q.pdf", _grid())
    doc = pymupdf.open(str(pdf))
    page = doc[0]
    for cx, cy, _, text in _grid():
        annot = page.add_rect_annot(pymupdf.Rect(cx - 4, cy - 3, cx + 4, cy + 3))
        annot.set_info(title="AutoCAD SHX Text", content=text)
        annot.update()
    doc.saveIncr()
    doc.close()
    block = read_axes(pdf, 0, P)
    assert {label for label, _ in _items(block)} == {"3.1", "3.2", "3.3", "3.4", "3.A", "3.B"}


def test_room_marks_of_other_diameter_not_added_when_axes_have_lines(tmp_path: Path) -> None:
    # Оси (17 пт, с линиями) и номера помещений (24 пт, ряд и колонка, без линий): раньше
    # группа другого диаметра с рядом и колонкой добавлялась к осям целиком.
    rooms: list[Circle] = [
        (420.0, 200.0, 24.0, "21"),
        (500.0, 200.0, 24.0, "22"),
        (600.0, 380.0, 24.0, "31"),
        (600.0, 450.0, 24.0, "32"),
    ]
    without = read_axes(make_axis_sheet(tmp_path / "r0.pdf", [*_grid(), *rooms]), 0, P)
    assert ("21", "vertical") in _items(without)
    block = read_axes(make_axis_sheet(tmp_path / "r.pdf", [*_grid(), *rooms], _grid_lines()), 0, P)
    assert len(_items(block)) == 6
    assert ("21", "vertical") not in _items(block)


def _oblique_sheet(
    path: Path, angle: float, rotation: int = 0, with_straight: bool = False
) -> Path:
    """Сетка, повёрнутая на `angle`: оси вдоль u (марки 1-3) и поперёк (марки А-В), с линиями."""
    a = math.radians(angle)
    u, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    o = (400.0, 300.0)
    circles: list[Circle] = []
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for k, label in enumerate(("1", "2", "3")):
        off = -80.0 + 80.0 * k
        c = (o[0] + n[0] * off - u[0] * 180, o[1] + n[1] * off - u[1] * 180)
        circles.append((c[0], c[1], D, label))
        start = (c[0] + u[0] * 15, c[1] + u[1] * 15)
        lines.append((start, (c[0] + u[0] * 360, c[1] + u[1] * 360)))
    for k, label in enumerate(("A", "B", "C")):
        off = -80.0 + 80.0 * k
        c = (o[0] + u[0] * off - n[0] * 170, o[1] + u[1] * off - n[1] * 170)
        circles.append((c[0], c[1], D, label))
        start = (c[0] + n[0] * 15, c[1] + n[1] * 15)
        lines.append((start, (c[0] + n[0] * 340, c[1] + n[1] * 340)))
    if with_straight:
        circles += [(60.0 + 40 * k, 30.0, 12.0, f"9.{k + 1}") for k in range(3)]
        circles += [(20.0, 80.0 + 40 * k, 12.0, f"9.{'ABC'[k]}") for k in range(2)]
        lines += [((60.0 + 40 * k, 40.0), (60.0 + 40 * k, 200.0)) for k in range(3)]
        lines += [((30.0, 80.0 + 40 * k), (200.0, 80.0 + 40 * k)) for k in range(2)]
    return make_axis_sheet(path, circles, lines, rotation=rotation)


def _oblique_items(block: dict[str, object]) -> dict[str, dict[str, object]]:
    items = cast(list[dict[str, object]], block["items"])
    return {str(i["label"]): i for i in items if i["orient"] == "oblique"}


def test_rotated_grid_gives_oblique_axes(tmp_path: Path) -> None:
    # Секция, повёрнутая на плане на 31° (лист 74 АР1 объекта 393): ряды и колонки кружков не
    # выстраиваются, оси находятся по линиям через центры.
    block = read_axes(_oblique_sheet(tmp_path / "s.pdf", 31.0), 0, P)
    assert block["status"] == "found"
    got = _oblique_items(block)
    assert set(got) == {"1", "2", "3", "A", "B", "C"}
    assert cast(float, got["1"]["angle_deg"]) == pytest.approx(31.0, abs=0.6)
    assert cast(float, got["A"]["angle_deg"]) == pytest.approx(121.0, abs=0.6)
    pos = [cast(float, got[k]["pos_pt"]) for k in ("1", "2", "3")]
    assert pos[1] - pos[0] == pytest.approx(80.0, abs=0.2)
    assert pos[2] - pos[1] == pytest.approx(80.0, abs=0.2)
    # точка оси лежит на её линии: смещение точки вдоль нормали равно pos_pt
    a = math.radians(cast(float, got["2"]["angle_deg"]))
    x, y = cast(list[float], got["2"]["point_pt"])
    assert -math.sin(a) * x + math.cos(a) * y == pytest.approx(pos[1], abs=0.05)
    assert not any(i["orient"] != "oblique" for i in cast(list[dict[str, object]], block["items"]))


def test_oblique_axes_on_rotated_page(tmp_path: Path) -> None:
    block = read_axes(_oblique_sheet(tmp_path / "t.pdf", 31.0, rotation=90), 0, P)
    got = _oblique_items(block)
    assert set(got) == {"1", "2", "3", "A", "B", "C"}
    # поворот страницы на 90° поворачивает и направление линий
    assert cast(float, got["1"]["angle_deg"]) == pytest.approx(121.0, abs=0.6)


def test_oblique_and_straight_axes_together(tmp_path: Path) -> None:
    # На одном листе секция под углом и секция по сетке листа (сводный план).
    block = read_axes(_oblique_sheet(tmp_path / "u.pdf", 45.0, with_straight=True), 0, P)
    assert block["status"] == "found"
    items = cast(list[dict[str, object]], block["items"])
    straight = {(str(i["label"]), str(i["orient"])) for i in items if i["orient"] != "oblique"}
    assert straight == {
        ("9.1", "vertical"),
        ("9.2", "vertical"),
        ("9.3", "vertical"),
        ("9.A", "horizontal"),
        ("9.B", "horizontal"),
    }
    assert set(_oblique_items(block)) == {"1", "2", "3", "A", "B", "C"}


def test_single_oblique_mark_is_not_a_family(tmp_path: Path) -> None:
    # Одна марка с наклонной линией (выноска) семьёй осей не становится.
    lines = [*_grid_lines(), ((620.0, 420.0), (780.0, 580.0))]
    circles = [*_grid(), (610.0, 410.0, D, "7")]
    block = read_axes(make_axis_sheet(tmp_path / "v.pdf", circles, lines), 0, P)
    assert _oblique_items(block) == {}
    assert len(_items(block)) == 6


def test_oblique_axes_of_a_small_site_scheme_are_not_plan_axes(tmp_path: Path) -> None:
    # Объект 346: на каждом листе корпуса - схема расположения корпусов в углу, её кружки (13,4 пт)
    # мельче осей корпуса (22,7 пт) и стоят под углом. Это не оси плана.
    a = math.radians(12.0)
    u, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    circles: list[Circle] = list(_grid())
    lines = list(_grid_lines())
    for k, label in enumerate(("5/1", "5/2", "5/3")):
        c = (560.0 + n[0] * 30 * k, 420.0 + n[1] * 30 * k)
        circles.append((c[0], c[1], 8.5, label))
        lines.append(((c[0] + u[0] * 8, c[1] + u[1] * 8), (c[0] + u[0] * 120, c[1] + u[1] * 120)))
    block = read_axes(make_axis_sheet(tmp_path / "w.pdf", circles, lines), 0, P)
    assert _oblique_items(block) == {}
    assert len(_items(block)) == 6
