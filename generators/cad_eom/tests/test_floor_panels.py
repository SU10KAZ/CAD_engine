"""Этажные щиты: сколько их на этаже, где стоят, как делят квартиры и что попадает в ведомость.

Правило: щитов столько, сколько квартирных стояков приходит на этаж (число задаёт человек по схеме
ВРУ); не задано — минимум, по 6 квартир на щит, с замечанием. Этаж — синтетический (synth).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from shapely.geometry import Point, box

from cad_eom import geo
from cad_eom.checks import wall_crossings
from cad_eom.model import Poly, Result
from cad_eom.panels import door_groups, mark_offsets, panel_quota
from cad_eom.params import DEFAULT_PARAMS_PATH, load_params
from cad_eom.pipeline import Args, _validate
from cad_eom.riser_room import near_groups, riser_marks, riser_walls, use_wall
from cad_eom.site import RoomWords, Site, living_rooms
from cad_eom.ss import riser_row
from cad_eom.walls import Spot, clash
from cad_mep import levels, rooms, route
from cad_mep.errors import MepError
from cad_mep.plan import build_plan_model, open_plan
from tests import synth

RUNNER = Path(__file__).resolve().parents[1] / "run_eom.py"
FOLDER = "p001_v01"
# ниша во всю длину середины коридора и три метки ЭО: две — места щитов, третья ближе ширины щита —
# стояк СПЗ; размеры придуманы, мм здания
NICHE = (10000.0, 14000.0)
MARKS = (10750.0, 11720.0, 12520.0)
Rect = tuple[float, float, float, float]


def _write(
    folder: Path,
    marks: tuple[float, ...] = MARKS,
    boxes: tuple[Rect, ...] = ((NICHE[0], 6540.0, NICHE[1], 6940.0),),
    walls: tuple[Rect, ...] = (),
    sides: str = "WES",
    t_we: float = 120.0,
    extra: tuple[tuple[str, float], ...] = (),
    room: tuple[tuple[str, float, float], ...] = (),
    closet: Rect | None = None,
    names: dict[str, str] | None = None,
    tweak: Callable[[Any], None] | None = None,
) -> dict[str, Path]:
    """Этаж с нишей ЭО на северной стене коридора между дверями квартир. boxes — короба шахт,
    walls — лишние стены (пилястры), extra — прочие подписи в коробах, room — подписи (текст, x, y)
    стояков в холле за дверью в торце коридора, без шахт; closet — помещение ревизии внутри
    коридора у его северной стены, дверь в южной перегородке; names — названия помещений вместо
    обычных: «1-0.1» — коридор, «1-0.2» — холл, «1-0.3» — closet; tweak — прочие правки этажа."""
    floor = synth.mep.build_floor(shaft_labels=synth.SHAFTS_NO_EO, hall=bool(room))
    for x0, y0, x1, y1 in boxes:
        synth.mep._shaft(floor, x0, y0, x1, y1, sides=sides, t_we=t_we)
    floor.walls += list(walls)
    if boxes:
        for text, x in [*(("ЭО", x) for x in marks), *extra]:
            floor.labels.append((text, x, (boxes[0][1] + boxes[0][3]) / 2 + 50.0))
    floor.labels += list(room)
    if closet is not None:
        x0, y0, x1, y1 = closet
        c = (x0 + x1) / 2
        floor.walls += [(x0 - 120, y0, x0, y1), (x1, y0, x1 + 120, y1)]
        floor.walls += [(x0 - 120, y0 - 120, c - 350, y0), (c + 350, y0 - 120, x1 + 120, y0)]
        floor.doors.append(synth.mep.Door((c - 350, y0 - 60), (c + 350, y0 - 60)))
        floor.labels.append(("1-0.3", x1 - 700, y0 + 260))
        floor.expl.append(("1-0.3", "Помещение ревизии", 3.0))
    if tweak is not None:
        tweak(floor)
    floor.expl = [(m, (names or {}).get(m, name), area) for m, name, area in floor.expl]
    files: dict[str, Path] = synth.mep.write_inputs(floor, folder)
    return files


def _run(files: dict[str, Path], out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(RUNNER),
            "--pdf",
            str(files["pdf"]),
            "--page-index",
            "0",
            "--view-dxf",
            str(files["dxf"]),
            "--scale",
            str(files["scale"]),
            "--preview",
            str(files["preview"]),
            "--out",
            str(out),
            "--view-folder",
            FOLDER,
            "--floor-elevation-mm",
            "47600",
            "--floor-height-mm",
            "3300",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


class Built:
    """Результат одного запуска: кандидат, трассы и удобные выборки."""

    def __init__(self, out: Path) -> None:
        folder = out / "views" / FOLDER
        self.cand: dict[str, Any] = json.loads((folder / "eom_candidate.json").read_text("utf-8"))
        self.routes: dict[str, Any] = json.loads((folder / "eom_routes3d.json").read_text("utf-8"))

    @property
    def panels(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = self.cand["panels"]
        return out

    def elements(self, subtype: str) -> list[dict[str, Any]]:
        return [e for e in self.routes["elements"] if e["subtype"] == subtype]

    def lines(self, layer: str) -> list[dict[str, Any]]:
        return [q for q in self.routes["polylines"] if q["layer"] == layer]

    def qty(self, system: str) -> dict[str, float]:
        return {q["item"]: q["qty"] for q in self.cand["quantities"] if q["system"] == system}

    def codes(self) -> set[str]:
        return {i["code"] for i in self.cand["issues"]}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Built]:
    """Запуски на одном этаже: число не задано, один щит, два щита по 800 мм."""
    root = tmp_path_factory.mktemp("floor")
    files = _write(root)
    out: dict[str, Built] = {}
    for name, extra in {
        "auto": (),
        "one": ("--floor-panels", "1", "--floor-panel-width-mm", "800"),
        "two": ("--floor-panels", "2", "--floor-panel-width-mm", "800"),
    }.items():
        done = _run(files, root / name, *extra)
        assert done.returncode == 0, done.stderr
        out[name] = Built(root / name)
    return out


# ---------- сколько щитов
def test_quota_takes_the_minimum_when_the_number_is_not_given() -> None:
    assert panel_quota([8], None, 6) == [2]
    assert panel_quota([6], None, 6) == [1]
    assert panel_quota([13], None, 6) == [3]
    assert panel_quota([5, 7, 0], None, 6) == [1, 2, 1], "пустая ниша — один щит, как раньше"


def test_quota_spreads_the_given_number_by_load() -> None:
    assert panel_quota([8], 2, 6) == [2]
    assert panel_quota([4, 4], 2, 6) == [1, 1], "по щиту в каждой нише"
    assert panel_quota([9, 3], 3, 6) == [2, 1], "третий щит — туда, где на щит больше квартир"
    assert panel_quota([5], 1, 6) == [1]


# ---------- как делятся квартиры
def _far(doors: dict[int, tuple[float, str]]) -> dict[tuple[int, int], float]:
    """Прямой коридор шириной 1,5 м: дверь — место вдоль него и сторона."""
    return {
        (a, b): abs(xa - xb) + (0.0 if sa == sb else 1500.0)
        for a, (xa, sa) in doors.items()
        for b, (xb, sb) in doors.items()
    }


def test_apartments_go_to_panels_by_neighbour_doors_and_evenly() -> None:
    # ниша против двери 5: четыре двери справа от неё, три слева — поровну и подряд
    doors = {
        1: (30000.0, "торец"),
        2: (28500.0, "юг"),
        3: (27000.0, "север"),
        4: (22000.0, "юг"),
        5: (16000.0, "юг"),
        6: (9000.0, "север"),
        7: (7500.0, "юг"),
        8: (6000.0, "торец"),
    }
    groups = door_groups(_far(doors), list(doors), 2)
    assert sorted(sorted(g) for g in groups) == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_both_sides_of_the_corridor_share_a_panel() -> None:
    doors = {i: (2000.0 * (i // 2), "север" if i % 2 else "юг") for i in range(12)}
    groups = door_groups(_far(doors), list(doors), 2)
    assert sorted(sorted(g) for g in groups) == [list(range(6)), list(range(6, 12))]


def test_groups_differ_by_one_at_most_and_cover_everyone() -> None:
    doors = {i: (1000.0 * i, "север" if i % 2 else "юг") for i in range(1, 12)}
    for k in (1, 2, 3):
        groups = door_groups(_far(doors), list(doors), k)
        sizes = [len(g) for g in groups]
        assert len(groups) == k and sum(sizes) == 11 and max(sizes) - min(sizes) <= 1
        assert sorted(a for g in groups for a in g) == sorted(doors)
    assert door_groups({(1, 1): 0.0}, [1], 2) in ([[1], []], [[], [1]]), "щитов больше квартир"
    assert door_groups({}, [], 2) == [[], []]


def test_given_sizes_keep_neighbours_together_and_put_the_big_group_where_it_is_tighter() -> None:
    # восемь дверей: пять тесно слева, три редко справа — пятёрка слева; зеркально — справа
    xs = [0.0, 1000.0, 2000.0, 3000.0, 4000.0, 9000.0, 12000.0, 15000.0]
    left = {i: (x, "юг") for i, x in enumerate(xs, 1)}
    right = {i: (15000.0 - x, "юг") for i, x in enumerate(xs, 1)}
    for doors in (left, right):
        for sizes in ([5, 3], [3, 5]):
            groups = door_groups(_far(doors), list(doors), 2, sizes)
            assert sorted(sorted(g) for g in groups) == [[1, 2, 3, 4, 5], [6, 7, 8]]
    even = door_groups(_far(left), list(left), 2)
    assert sorted(sorted(g) for g in even) == [[1, 2, 3, 4], [5, 6, 7, 8]], "без sizes — поровну"


def test_the_split_of_the_operator_reaches_the_panels(tmp_path: Path) -> None:
    """В нише 4 квартиры: 3+1 сходится."""
    b = _build(tmp_path, _write(tmp_path), "--floor-panels", "2", "--floor-panel-apts", "3,1")
    assert sorted(p["apartments_count"] for p in b.panels) == [1, 3]
    assert "panel_split_not_applied" not in b.codes()
    assert b.cand["provenance"]["floor_panel_apts"] == [3, 1]


@pytest.mark.parametrize("split", ["5,3", "2,1,1,1"])
def test_a_split_that_does_not_fit_leaves_the_even_one_with_a_remark(
    tmp_path: Path, split: str
) -> None:
    """Сумма не та: в нише 4 квартиры, задано 8 или 5."""
    count = str(len(split.split(",")))
    files = _write(tmp_path)
    b = _build(tmp_path, files, "--floor-panels", count, "--floor-panel-apts", split)
    counts = [p["apartments_count"] for p in b.panels]
    assert sum(counts) == 4 and max(counts) - min(counts) <= 1
    assert "panel_split_not_applied" in b.codes()


@pytest.mark.parametrize(
    ("panels", "split"), [(None, (5, 3)), (3, (5, 3)), (2, (8, 0)), (2, (13, 1))]
)
def test_a_wrong_split_is_an_input_error(
    tmp_path: Path, panels: int | None, split: tuple[int, ...]
) -> None:
    nowhere = tmp_path / "нет"
    args = Args(
        nowhere,
        0,
        nowhere,
        nowhere,
        nowhere,
        None,
        nowhere,
        FOLDER,
        floor_panels=panels,
        floor_panel_apts=split,
    )
    with pytest.raises(MepError) as err:
        _validate(args)
    assert err.value.code == "floor_panels_invalid"


# ---------- где стоят
def test_panels_stand_at_the_closest_marks_that_leave_room_for_the_panel() -> None:
    assert mark_offsets([0.0, 900.0, 1500.0], 2, 875.0) == [[0.0, 900.0], [0.0, 1500.0]]
    assert mark_offsets([0.0, 1200.0, 2000.0], 2, 875.0)[0] == [0.0, 1200.0], "800 — тесно"
    assert mark_offsets([0.0, 600.0], 2, 875.0) == [], "метки теснее щита"
    assert mark_offsets([100.0], 2, 875.0) == [], "меток меньше, чем щитов"


def test_two_panels_stand_side_by_side_at_the_riser_marks(built: dict[str, Built]) -> None:
    got = sorted(e["pos"][0] for e in built["two"].elements("panel_floor"))
    want = [round(synth.SHIFT[0] + MARKS[0]), round(synth.SHIFT[0] + MARKS[1])]
    assert got == pytest.approx(want, abs=60)
    ys = {e["pos"][1] for e in built["two"].elements("panel_floor")}
    assert len(ys) == 1, "лицевые грани на одной линии"
    assert {e["w_mm"] for e in built["two"].elements("panel_floor")} == {800}


def test_one_mark_puts_the_row_in_the_middle_of_the_niche(tmp_path: Path) -> None:
    done = _run(_write(tmp_path, (12000.0,)), tmp_path / "out", "--floor-panels", "2")
    assert done.returncode == 0, done.stderr
    xs = sorted(e["pos"][0] for e in Built(tmp_path / "out").elements("panel_floor"))
    assert (xs[0] + xs[1]) / 2 == pytest.approx(synth.SHIFT[0] + 12000.0, abs=60)
    assert xs[1] - xs[0] == pytest.approx(875, abs=2), "ширина 800 и зазор фасадов 75"


def _xs(b: Built, subtype: str = "panel_floor") -> list[float]:
    return sorted(e["pos"][0] - synth.SHIFT[0] for e in b.elements(subtype))


def _build(folder: Path, files: dict[str, Path], *extra: str) -> Built:
    done = _run(files, folder / "out", *extra)
    assert done.returncode == 0, done.stderr
    return Built(folder / "out")


@pytest.mark.parametrize("count", [2, 3])
def test_a_panel_never_covers_an_apartment_door(tmp_path: Path, count: int) -> None:
    """Шахта заподлицо со стеной в 110 мм от двери квартиры (проём 8550–9450)."""
    files = _write(tmp_path, (10010.0,), ((9560.0, 7000.0, 10460.0, 7500.0),), sides="WEN")
    b = _build(tmp_path, files, "--floor-panels", str(count), "--floor-panel-width-mm", "800")
    assert len(_xs(b)) == count
    covers = [x for x in _xs(b) if x - 400.0 < 9450.0 and x + 400.0 > 8550.0]
    assert not covers or "panel_row_wall" in b.codes(), covers
    if count == 2:
        assert not covers and "panel_row_wall" not in b.codes(), "места у стены правее хватает"


def test_a_panel_never_stands_on_a_pilaster(tmp_path: Path) -> None:
    pilaster = (12350.0, 6390.0, 12550.0, 6540.0)
    files = _write(tmp_path, (12000.0,), walls=(pilaster,))
    b = _build(tmp_path, files, "--floor-panels", "2", "--floor-panel-width-mm", "800")
    on_it = [x for x in _xs(b) if x - 400.0 < pilaster[2] and x + 400.0 > pilaster[0]]
    assert not on_it and "panel_row_wall" not in b.codes()


def test_a_busy_wall_at_the_marks_sends_the_row_to_the_middle(tmp_path: Path) -> None:
    """Метки у самых краёв ниши: щиты там висели бы за её торцами."""
    b = _build(
        tmp_path,
        _write(tmp_path, (10300.0, 13700.0)),
        "--floor-panels",
        "2",
        "--floor-panel-width-mm",
        "800",
    )
    xs = _xs(b)
    assert (xs[0] + xs[1]) / 2 == pytest.approx(12000.0, abs=60) and xs[1] - xs[0] < 1000.0
    assert "panel_row_wall" not in b.codes()


def test_the_middle_is_of_the_whole_niche_and_risers_stay_in_the_shaft(tmp_path: Path) -> None:
    """Две шахты вплотную, метки теснее щита: ряд — посередине обеих, стояки — внутри шахты."""
    boxes = ((10700.0, 6540.0, 11800.0, 6940.0), (11500.0, 6540.0, 12600.0, 6940.0))
    files = _write(tmp_path, (11250.0, 12050.0), boxes, t_we=300.0)
    b = _build(tmp_path, files, "--floor-panels", "2", "--floor-panel-width-mm", "800")
    assert len(b.panels[0]["niche_shafts"]) == 2
    assert sum(_xs(b)) / 2 == pytest.approx(11650.0, abs=60) and "panel_row_wall" not in b.codes()
    risers = sorted(q["pts"][0][0] - synth.SHIFT[0] for q in b.lines("E-EO-RISER"))
    inner = [(11000.0, 11500.0), (11800.0, 12300.0)]
    assert risers[1] - risers[0] > 100.0
    assert any(lo < risers[0] and risers[1] < hi for lo, hi in inner), "обе точки в одной шахте"


def test_a_niche_without_apartments_gets_no_panel(tmp_path: Path) -> None:
    """Две ниши рядом, все двери ближе ко второй: оба щита — там, где квартиры."""
    floor = synth.mep.build_floor(shaft_labels=("ЭО", "ЭО/СС", "ОВ", "ВК", "ПК", "ВК"))
    files: dict[str, Path] = synth.mep.write_inputs(floor, tmp_path)
    b = _build(tmp_path, files, "--floor-panels", "2")
    assert [p["apartments_count"] for p in b.panels] == [2, 2]
    assert "niche_without_apartments" in b.codes()


def test_a_cabinet_without_room_stands_in_the_middle_of_the_row_with_a_remark(
    tmp_path: Path,
) -> None:
    """Слаботочные отсеки соседних щитов обращены друг к другу: место СС — между ними."""
    files = _write(tmp_path)
    params = tmp_path / "params.json"
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text("utf-8"))
    raw["ss_cabinet_size_mm"]["value"] = [12000, 800, 250]  # длиннее свободной стены коридора
    params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    b = _build(tmp_path, files, "--floor-panels", "2", "--params", str(params))
    assert "ss_cabinet_beside_panel" in b.codes()
    assert _xs(b, "ss_floor_cabinet") == [pytest.approx(sum(_xs(b)) / 2, abs=2)]


# ---------- соседние ниши, двери, выступы стен, стояки
# проёмы дверей квартир в северной стене коридора и две шахты заподлицо с ней, мм здания
DOORS = ((8550.0, 9450.0), (14550.0, 15450.0))
TWO = ((9900.0, 7000.0, 10800.0, 7500.0), (11640.0, 7000.0, 12540.0, 7500.0))
# стояки в холле (x 500–2940, y 5060–6940, дверь в восточной стене): ЭО у южной стены, СС у западной
ROOM = (("ЭО", 1000.0, 5260.0), ("ЭО", 1900.0, 5260.0), ("СС", 650.0, 6100.0))


def _eo(*at: tuple[float, float]) -> dict[str, Any]:
    """Подписи ЭО в холле или коридоре, шахт ЭО нет."""
    return {"boxes": (), "room": tuple(("ЭО", x, y) for x, y in at)}


SCENES: dict[str, tuple[dict[str, Any], tuple[str, ...]]] = {
    "two_900": ({"marks": (10350.0, 12090.0), "boxes": TWO, "sides": "WEN"}, ("4", "900")),
    "two_800": ({"marks": (10350.0, 12090.0), "boxes": TWO, "sides": "WEN"}, ("4", "800")),
    "two_1500": ({"marks": (10350.0, 12090.0), "boxes": TWO, "sides": "WEN"}, ("2", "1500")),
    "one_at_door": (
        {"marks": (9760.0,), "boxes": ((9460.0, 7000.0, 10060.0, 7500.0),), "sides": "WEN"},
        ("1", "1200"),
    ),
    "one_at_pilaster": (
        {"marks": (12000.0,), "walls": ((12150.0, 6390.0, 12350.0, 6540.0),)},
        ("1", "800"),
    ),
    "three_1000": ({}, ("3", "1000")),
    "other_marks": (
        {"marks": (10700.0, 11600.0, 12600.0), "walls": ((10350.0, 6390.0, 10550.0, 6540.0),)},
        ("2", "800"),
    ),
    "close_risers": ({"marks": (11000.0, 12060.0)}, ("2", "800")),
    "one_mark": ({"marks": (12000.0,)}, ("2", "800")),
    "ss_shaft": (
        {
            "marks": (10350.0, 12090.0),
            "boxes": tuple((x, 6540.0, x + 900.0, 6940.0) for x in (9900.0, 11640.0, 12850.0)),
            "extra": (("СС", 13300.0),),
        },
        ("2", "600"),
    ),
    "no_width": ({}, ("1",)),
    "room": ({"boxes": (), "room": ROOM}, ("2", "800")),
    # угол холла мешает левому щиту; ряд подписей ближе к западной стене, чем к своей южной
    "room_corner": (_eo((750.0, 5310.0), (1650.0, 5310.0)), ("2", "800")),
    "room_across": (_eo((650.0, 5860.0), (1450.0, 5860.0)), ("2", "600")),
    # в коридоре: подписей меньше, чем щитов; у двух стен холла
    "room_one_mark": (_eo((10500.0, 6700.0)), ("2", "800")),
    "room_two_walls": (_eo((1000.0, 5260.0), (2400.0, 5260.0), (1000.0, 6740.0)), ("3", "600")),
    "room_opposite": (_eo((1000.0, 5260.0), (1000.0, 6740.0)), ("2", "600")),
    "room_far_marks": (_eo((10200.0, 6700.0), (13800.0, 6700.0)), ("2", "600")),
    # один щит на несколько подписей; шкаф СС встаёт рядом с ним
    "room_single": (_eo((1000.0, 5260.0), (1900.0, 5260.0)), ("1", "600")),
    "room_long": (_eo((7600.0, 6700.0), (10400.0, 6700.0), (13200.0, 6700.0)), ("1", "600")),
    # своя шахта СС с выходом в коридор, подпись — рядом с ней
    "room_ss_shaft": (
        {
            "marks": (),
            "boxes": ((12000.0, 6540.0, 12900.0, 6940.0),),
            "room": (("ЭО", 10500.0, 6700.0), ("СС", 12450.0, 6300.0)),
        },
        ("1", "600"),
    ),
    # подписей ЭО больше, чем щитов: свободное отверстие ЭО стояку СС не достаётся
    "room_spare_mark": (_eo((10000.0, 6700.0), (11000.0, 6700.0), (11800.0, 6700.0)), ("2", "800")),
    # подпись СС рядом с чужой шахтой, у неё своя подпись внутри
    "room_ss_near_shaft": (
        {
            "marks": (),
            "boxes": ((12000.0, 6540.0, 12900.0, 6940.0),),
            "room": (("ЭО", 10500.0, 6700.0), ("ПК", 12450.0, 6740.0), ("СС", 13200.0, 6700.0)),
        },
        ("1", "600"),
    ),
    # помещение глубиной 900 мм, подписи одного ряда по разные стороны от середины
    "room_narrow": (
        {
            "boxes": (),
            "closet": (7200.0, 6040.0, 12200.0, 6940.0),
            "room": (("ЭО", 8000.0, 6430.0), ("ЭО", 9000.0, 6510.0)),
        },
        ("2", "600"),
    ),
}


@pytest.fixture(scope="module")
def scenes(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Built]:
    root = tmp_path_factory.mktemp("scenes")

    def go(name: str) -> Built:
        kw, (count, *width) = SCENES[name]
        extra = ["--floor-panels", count] + [
            q for w in width for q in ("--floor-panel-width-mm", w)
        ]
        folder = root / name
        folder.mkdir()
        return _build(folder, _write(folder, **kw), *extra)

    with ThreadPoolExecutor(2) as pool:
        return dict(zip(SCENES, pool.map(go, SCENES), strict=True))


def _spans(b: Built, subtype: str) -> list[tuple[float, float]]:
    """Отрезки стены под приборами вдоль коридора."""
    return sorted(
        (e["pos"][0] - synth.SHIFT[0] - e["w_mm"] / 2, e["pos"][0] - synth.SHIFT[0] + e["w_mm"] / 2)
        for e in b.elements(subtype)
    )


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


@pytest.mark.parametrize("name", ["two_900", "two_800", "two_1500"])
def test_panels_and_cabinets_of_neighbour_niches_do_not_overlap(
    scenes: dict[str, Built], name: str
) -> None:
    b = scenes[name]
    assert len({p["shaft"] for p in b.panels}) == 2, "ниши две"
    panels, cabinets = _spans(b, "panel_floor"), _spans(b, "ss_floor_cabinet")
    assert all(_overlap(p, q) <= 0 for i, p in enumerate(panels) for q in panels[i + 1 :]) or (
        "panel_row_clash" in b.codes()
    )
    assert all(_overlap(p, q) <= 0 for i, p in enumerate(cabinets) for q in cabinets[i + 1 :])
    if "ss_cabinet_beside_panel" not in b.codes():
        assert all(_overlap(c, q) <= 0 for c in cabinets for q in panels)


def test_two_niches_with_room_for_everything_give_no_clash_remark(
    scenes: dict[str, Built],
) -> None:
    for name in ("two_900", "two_800"):
        assert not {"panel_row_clash", "panel_row_wall"} & scenes[name].codes(), name


def test_clash_minds_the_side_and_the_passage_in_front() -> None:
    a = Spot((0.0, 0.0), (0.0, -1.0), 400.0, 160.0)
    assert clash(a, Spot((850.0, 0.0), (0.0, -1.0), 400.0, 160.0), 75.0)
    assert not clash(a, Spot((880.0, 0.0), (0.0, -1.0), 400.0, 160.0), 75.0)
    assert clash(a, Spot((500.0, 460.0), (0.0, -1.0), 400.0, 160.0), 75.0), "грань глубже на 460"
    assert not clash(a, Spot((0.0, -1500.0), (0.0, 1.0), 400.0, 160.0), 75.0), "через коридор"
    assert clash(a, Spot((450.0, -450.0), (-1.0, 0.0), 400.0, 160.0), 75.0), "в углу"


def test_a_single_panel_leaves_the_door_and_the_pilaster_free(scenes: dict[str, Built]) -> None:
    door, pilaster = scenes["one_at_door"], scenes["one_at_pilaster"]
    assert all(_overlap(q, d) <= -100.0 for q in _spans(door, "panel_floor") for d in DOORS)
    assert _overlap(_spans(pilaster, "panel_floor")[0], (12150.0, 12350.0)) <= 0
    for b in (door, pilaster):
        assert "panel_shifted" in b.codes() and "panel_row_wall" not in b.codes()


@pytest.mark.parametrize("name", ["three_1000", "two_1500", "one_at_door"])
def test_the_cabinet_never_covers_an_apartment_door(scenes: dict[str, Built], name: str) -> None:
    for q in _spans(scenes[name], "ss_floor_cabinet"):
        assert all(_overlap(q, d) <= 0 for d in DOORS), q


def test_when_the_wall_at_one_pair_of_marks_is_busy_another_pair_is_used(
    scenes: dict[str, Built],
) -> None:
    b = scenes["other_marks"]
    assert _xs(b) == pytest.approx([11600.0, 12600.0], abs=60)
    assert "panel_not_at_marks" not in b.codes()


def test_a_row_away_from_the_marks_is_a_remark(
    scenes: dict[str, Built], built: dict[str, Built]
) -> None:
    assert "panel_not_at_marks" in scenes["one_mark"].codes()
    assert "panel_not_at_marks" not in built["two"].codes() | built["one"].codes()


def test_low_voltage_sleeves_keep_away_from_power_risers(
    scenes: dict[str, Built], built: dict[str, Built]
) -> None:
    for name, b in [("close_risers", scenes["close_risers"]), *built.items()]:
        power = [q["pts"][0][:2] for q in b.lines("E-EO-RISER")]
        sleeves = [e["pos"][:2] for e in b.elements("sleeve_50")]
        near = min(math.dist(a, c) for a in power for c in sleeves)
        assert near >= 119.0 or "ss_riser_no_room" in b.codes(), (name, near)
    assert "ss_riser_no_room" not in scenes["close_risers"].codes(), "в нише 4 м место есть"


def test_the_whole_sleeve_stays_inside_the_shaft_and_off_other_risers() -> None:
    shaft = box(0.0, 0.0, 1200.0, 300.0)
    row = [-140.0, -70.0, 0.0, 70.0, 140.0]
    at, ok = riser_row(shaft, (600.0, 150.0), (1.0, 0.0), row, [((540.0, 150.0), 120.0)], 25.0)
    assert ok
    assert all(shaft.buffer(-24.9).contains(Point(at[0] + k, at[1])) for k in row), at
    assert min(math.dist((at[0] + k, at[1]), (540.0, 150.0)) for k in row) >= 120.0
    small = box(0.0, 0.0, 300.0, 300.0)
    assert riser_row(small, (150.0, 150.0), (1.0, 0.0), row, [], 25.0) == ((150.0, 150.0), False)


def test_without_room_the_sleeves_take_the_least_bad_place_quickly() -> None:
    """Узкая длинная шахта, стояки ЭО через 200 мм: 120 мм до них нигде нет."""
    shaft = box(0.0, 0.0, 10000.0, 60.0)
    power = [((200.0 * i, 30.0), 120.0) for i in range(51)]
    row = [-140.0, -70.0, 0.0, 70.0, 140.0]
    at, ok = riser_row(shaft, (5000.0, 30.0), (1.0, 0.0), row, power, 25.0)
    assert not ok and all(shaft.contains(Point(at[0] + k, at[1])) for k in row)
    near = min(math.dist((at[0] + k, at[1]), q) for k in row for q, _far in power)
    assert near >= 30.0, "не на самом стояке"


def test_a_low_voltage_shaft_goes_to_the_nearest_niche(scenes: dict[str, Built]) -> None:
    """Ниши ЭО у 10350 и 12090, шахта СС у 13300: шкаф у неё — второй ниши."""
    b = scenes["ss_shaft"]
    shaft = {p["name"]: p["ss_cabinet"]["shaft"] for p in b.panels}
    own = {p["name"]: p["niche_shafts"] for p in b.panels}
    assert shaft["ЩЭ-2"] is not None and shaft["ЩЭ-2"] not in own["ЩЭ-2"] + own["ЩЭ-1"]
    assert shaft["ЩЭ-1"] is None, "у первой ниши шахты СС рядом не осталось"
    riser = max(q["pts"][0][0] - synth.SHIFT[0] for q in b.lines("E-SS-RISER"))
    assert riser == pytest.approx(13300.0, abs=60)


def test_risers_in_a_common_room_put_the_panels_at_its_wall(scenes: dict[str, Built]) -> None:
    """Своей шахты у стояков нет: щиты — у стены того же помещения, линии идут через его дверь."""
    b = scenes["room"]
    pos = sorted(
        (e["pos"][0] - synth.SHIFT[0], e["pos"][1] - synth.SHIFT[1])
        for e in b.elements("panel_floor")
    )
    assert [x for x, _y in pos] == [pytest.approx(1000.0, abs=2), pytest.approx(1900.0, abs=2)]
    assert all(y == pytest.approx(5060.0, abs=60) for _x, y in pos), pos
    assert b.cand["checks"]["apartments_served"]["passed"]
    assert "riser_in_mop_room" in b.codes() and "panel_row_wall" not in b.codes()
    risers = sorted(q["pts"][0][0] - synth.SHIFT[0] for q in b.lines("E-EO-RISER"))
    assert risers == [pytest.approx(1000.0, abs=2), pytest.approx(1900.0, abs=2)]


def test_the_cabinet_stands_at_its_own_riser_of_the_room(scenes: dict[str, Built]) -> None:
    """Подпись СС — у другой стены того же помещения: шкаф и стояк СС там, а не рядом со щитами."""
    b = scenes["room"]
    (cab,) = b.elements("ss_floor_cabinet")
    x, y = cab["pos"][0] - synth.SHIFT[0], cab["pos"][1] - synth.SHIFT[1]
    assert x == pytest.approx(500.0, abs=60) and y == pytest.approx(6100.0, abs=30)
    (riser,) = b.lines("E-SS-RISER")
    at = (riser["pts"][0][0] - synth.SHIFT[0], riser["pts"][0][1] - synth.SHIFT[1])
    assert geo.dist(at, (650.0, 6100.0)) < 300.0, at
    assert "ss_cabinet_beside_panel" not in b.codes() and "ss_riser_no_room" not in b.codes()


def _risers(b: Built) -> list[tuple[float, float]]:
    return sorted(
        (q["pts"][0][0] - synth.SHIFT[0], q["pts"][0][1] - synth.SHIFT[1])
        for q in b.lines("E-EO-RISER")
    )


@pytest.mark.parametrize(
    ("name", "marks"),
    [
        ("room_corner", [(750.0, 5310.0), (1650.0, 5310.0)]),
        ("room_across", [(650.0, 5860.0), (1450.0, 5860.0)]),
        ("room_two_walls", [(1000.0, 5260.0), (1000.0, 6740.0), (2400.0, 5260.0)]),
        ("room_opposite", [(1000.0, 5260.0), (1000.0, 6740.0)]),
        ("room_far_marks", [(10200.0, 6700.0), (13800.0, 6700.0)]),
    ],
)
def test_risers_of_a_room_stay_at_their_marks(
    scenes: dict[str, Built], name: str, marks: list[tuple[float, float]]
) -> None:
    """Одиночному щиту ниши стояк ЭО отодвинут на 60 мм от стояка СС."""
    got = _risers(scenes[name])
    assert len(got) == len(marks)
    for x, y in marks:
        assert min(math.hypot(x - a, y - b) for a, b in got) < 90.0, (got, (x, y))
    if name == "room_across":  # ряд подписей — вдоль южной стены, хотя западная ближе
        panels = scenes[name].elements("panel_floor")
        assert all(e["pos"][1] - synth.SHIFT[1] < 5300.0 for e in panels), panels


def test_one_panel_stands_at_one_of_the_marks(scenes: dict[str, Built]) -> None:
    b = scenes["room_single"]
    (x,), ((rx, _ry),) = _xs(b), _risers(b)
    assert min(abs(x - 1000.0), abs(x - 1900.0)) < 5.0 and abs(rx - x) < 90.0, (x, rx)
    assert not b.codes() & {"panel_shifted", "panel_not_at_marks"}


def test_the_low_voltage_riser_is_near_its_cabinet(scenes: dict[str, Built]) -> None:
    b = scenes["room_long"]
    (cab,), (riser,) = b.elements("ss_floor_cabinet"), b.lines("E-SS-RISER")
    assert abs(cab["pos"][0] - riser["pts"][0][0]) < 1500.0


def test_a_real_low_voltage_shaft_is_kept(scenes: dict[str, Built]) -> None:
    sleeves = scenes["room_ss_shaft"].elements("sleeve_50")
    ys = [e["pos"][1] - synth.SHIFT[1] for e in sleeves if e["pos"][0] - synth.SHIFT[0] > 11000.0]
    assert ys and all(6540.0 < y < 6940.0 for y in ys), ys


def _sleeves(b: Built) -> list[tuple[float, float]]:
    """Гильзы стояка СС, мм здания."""
    at = [(e["pos"][0], e["pos"][1]) for e in b.elements("sleeve_50")]
    return sorted((x - synth.SHIFT[0], y - synth.SHIFT[1]) for x, y in at)


def test_a_power_mark_without_a_panel_is_not_given_to_low_voltage(
    scenes: dict[str, Built],
) -> None:
    """Подписей ЭО три, щитов два: гильзы СС не ближе двух отступов ко всем трём отверстиям."""
    b = scenes["room_spare_mark"]
    y = max(y for _x, y in _risers(b))  # середина подписи, а не её базовая линия
    sleeves = _sleeves(b)
    marks = [(x, y) for x in (10000.0, 11000.0, 11800.0)]
    assert sleeves and min(geo.dist(q, m) for q in sleeves for m in marks) > 119.0, (sleeves, y)
    assert "ss_riser_no_room" not in b.codes()


def test_a_low_voltage_mark_beside_a_foreign_shaft_keeps_out_of_it(
    scenes: dict[str, Built],
) -> None:
    sleeves = _sleeves(scenes["room_ss_near_shaft"])
    assert sleeves and all(x > 12900.0 or x < 12000.0 for x, _y in sleeves), sleeves
    assert "riser_off_wall" not in scenes["room_ss_near_shaft"].codes()


def test_a_row_of_marks_in_a_narrow_room_stands_at_one_wall(scenes: dict[str, Built]) -> None:
    b = scenes["room_narrow"]
    ys = [e["pos"][1] for e in b.elements("panel_floor")]
    assert _xs(b) == [pytest.approx(8000.0, abs=5), pytest.approx(9000.0, abs=5)]
    assert len(ys) == 2 and ys[0] == pytest.approx(ys[1], abs=2)
    assert [x for x, _y in _risers(b)] == [
        pytest.approx(8000.0, abs=90),
        pytest.approx(9000.0, abs=90),
    ]


def test_an_extra_panel_of_a_room_has_its_riser_beside_the_mark(scenes: dict[str, Built]) -> None:
    b = scenes["room_one_mark"]
    risers, xs = _risers(b), _xs(b)
    assert min(abs(x - 10500.0) for x, _y in risers) < 30.0, risers
    assert max(abs(x - 10500.0) for x, _y in risers) < 1500.0, risers
    assert all(abs(x - q[0]) < 900.0 for x, q in zip(xs, risers, strict=True)), (xs, risers)
    assert "panel_not_at_marks" in b.codes()


def test_panels_take_the_nearest_marks_in_order() -> None:
    assert riser_marks([100.0, 900.0], [850.0]) == [1]
    assert riser_marks([500.0], [0.0, 900.0, 600.0]) == [None, None, 0]
    assert riser_marks([900.0, 100.0], [0.0, 1000.0]) == [1, 0]


def _site(files: dict[str, Path]) -> tuple[Site, tuple[float, float]]:
    """Модель этажа, как в pipeline.generate, и сдвиг: точка здания + сдвиг = точка модели."""
    plan = open_plan(files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None)
    pm = build_plan_model(plan)
    rooms.classify_shafts(pm.model, plan.params)
    rg = route.build_grid(pm.model, pm.doors, plan.params)
    lv = levels.compute(plan.params, 47600.0, 3300.0, None, None)
    s = Site(pm.model, pm.lab, pm.doors, rg, load_params(DEFAULT_PARAMS_PATH), plan.params, lv)
    return s, (synth.SHIFT[0] - plan.fx0, synth.SHIFT[1] - plan.fy0)


def test_a_strip_of_risers_does_not_hide_a_wall_crossing(tmp_path: Path) -> None:
    """Выход сквозь стену есть у шахты, у стояков в помещении МОП его нет: проверка стен рядом с
    подписью работает."""
    s, (dx, dy) = _site(_write(tmp_path, **_eo((10500.0, 6700.0))))
    (wall,), lost = riser_walls(s, "ЭО")
    assert not lost
    use_wall(s, wall)
    res, x = Result(), 10500.0 + dx
    line = [(x, 6700.0 + dy, 2900.0), (x, 7400.0 + dy, 2900.0)]
    res.polys.append(Poly("E-EO-FEED", line, "round", None, None, None, "проба", None))
    assert not wall_crossings(s, res, (0.0, 0.0))["passed"]


def test_risers_apart_from_each_other_are_separate_groups() -> None:
    pts = [(0.0, 0.0), (2000.0, 0.0), (9000.0, 0.0), (4000.0, 0.0), (9000.0, 1000.0)]
    assert near_groups(pts, 3000.0) == [[0, 1, 3], [2, 4]]
    assert near_groups([], 3000.0) == []


def test_width_from_the_table_and_an_unknown_width_are_remarks(
    scenes: dict[str, Built], built: dict[str, Built]
) -> None:
    assert {"panel_width_assumed"} <= scenes["no_width"].codes() & built["auto"].codes()
    assert "panel_width_assumed" not in built["one"].codes() | built["two"].codes()


# ---------- автомат по числу комнат
def _rooms(*names: str) -> tuple[int, list[str]]:
    p = load_params()
    keys = ("apt_living_words", "apt_service_words", "apt_kitchen_words", "apt_open_kitchen_words")
    return living_rooms(names, RoomWords(*(p.texts(k) for k in keys)))


def test_rooms_are_counted_without_the_one_joined_with_the_kitchen() -> None:
    three = ["Спальня"] * 3
    assert _rooms("Жилая комната", "Кухня", "С/У") == (1, [])
    assert _rooms(*["Жилая комната"] * 5, "Кухня-ниша") == (4, [])
    for niche in (
        "Кухня-ниша",
        "Кухня – ниша",
        "Кухонная ниша",
        "Ниша-кухня",
        "Холл с кухней-нишей",
    ):
        assert _rooms(*["Жилая комната"] * 4, niche, "Холл") == (3, []), "«4Е»"
    assert _rooms(*three, "Кухня-гостиная") == _rooms(*three, "Гостиная с кухонной зоной")
    assert _rooms(*three, "Гостиная с кухонной зоной") == (3, [])
    assert _rooms(*["Спальня"] * 4, "Гостиная, кухня-ниша") == (4, []), "ниша в своей гостиной"
    assert _rooms(*three, "Общая комната", "Кухня") == (4, [])


def test_service_rooms_near_a_bedroom_are_not_bedrooms() -> None:
    assert _rooms(*["Спальня"] * 3, "Кухня", "Гардеробная при спальне") == (3, [])
    assert _rooms(*["Спальня"] * 3, "Кухня", "Санузел при спальне") == (3, [])


def test_the_first_word_decides_what_a_mixed_room_is() -> None:
    for living in ("Гостиная-холл", "Спальня с гардеробной", "Жилая комната с лоджией"):
        assert _rooms(*["Спальня"] * 3, "Кухня", living) == (4, []), living
    assert _rooms(*["Спальня"] * 3, "Кухня", "Холл-гостиная") == (3, ["Холл-гостиная"])
    assert _rooms("Кухня-столовая", "С/У") == (0, ["жилых комнат нет"])


def test_a_room_without_a_clear_name_is_reported() -> None:
    assert _rooms("Жилая комната", "Кухня", "") == (1, ["без названия"])
    assert _rooms("Жилая комната", "Кухня", "Библиотека") == (1, ["Библиотека"])
    assert _rooms("Холл", "С/У") == (0, ["жилых комнат нет"])


def test_a_studio_has_no_separate_rooms_and_is_not_a_remark() -> None:
    assert _rooms("Жилая комната", "Кухня-ниша", "Холл", "С/У") == (0, [])
    assert _rooms("Кухня-гостиная", "С/У") == (0, [])


def test_the_breaker_depends_on_the_number_of_rooms(tmp_path: Path) -> None:
    """На этаже квартиры в одну комнату: порог опущен до одной, чтобы автомат стал побольше."""
    params = tmp_path / "params.json"
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text("utf-8"))
    raw["apt_big_rooms"]["value"] = 1
    params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    b = _build(tmp_path, _write(tmp_path), "--floor-panels", "2", "--params", str(params))
    devices = b.qty("ЭОМ: начинка этажных щитов")
    assert devices[raw["panel_floor_breakers"]["value"]["big"]] == 4
    assert raw["panel_floor_breakers"]["value"]["small"] not in devices
    assert "apt_rooms_unknown" not in b.codes()


# ---------- весь этаж
def test_number_not_given_is_the_minimum_with_a_remark(built: dict[str, Built]) -> None:
    b = built["auto"]
    assert [p["apartments_count"] for p in b.panels] == [4]
    assert "panel_count_assumed" in b.codes()
    assert "panel_count_assumed" not in built["one"].codes() | built["two"].codes()


def test_each_panel_feeds_its_own_apartments(built: dict[str, Built]) -> None:
    b = built["two"]
    assert [p["name"] for p in b.panels] == ["ЩЭ-1", "ЩЭ-2"]
    assert [p["apartments_count"] for p in b.panels] == [2, 2]
    # западные квартиры 1 и 3 — у одного щита, восточные 2 и 4 — у другого
    assert {frozenset(p["apartments"]) for p in b.panels} == {
        frozenset({"Кв 1011", "Кв 1013"}),
        frozenset({"Кв 1012", "Кв 1014"}),
    }
    pos = {p["name"]: p["pos_dxf_mm"] for p in b.panels}
    owner = {a: p["name"] for p in b.panels for a in p["apartments"]}
    feeds = b.lines("E-EO-FEED")
    assert len(feeds) == 4
    for q in feeds:
        start = (float(q["pts"][0][0]), float(q["pts"][0][1]))
        near = min(pos, key=lambda n: geo.dist(start, (float(pos[n][0]), float(pos[n][1]))))
        assert near == owner[q["apt"]], "линия начинается у своего щита"
    west = next(p for p in b.panels if "Кв 1011" in p["apartments"])
    east = next(p for p in b.panels if "Кв 1012" in p["apartments"])
    assert west["pos_dxf_mm"][0] < east["pos_dxf_mm"][0], "щиты не меняются местами с квартирами"


def test_second_panel_adds_no_low_voltage_cabinet_tray_or_lighting(built: dict[str, Built]) -> None:
    one, two = built["one"], built["two"]
    assert len(two.elements("ss_floor_cabinet")) == len(one.elements("ss_floor_cabinet")) == 1
    assert len(two.lines("E-SS-RISER")) == len(one.lines("E-SS-RISER")) == 1
    assert len(two.elements("sleeve_50")) == len(one.elements("sleeve_50"))
    # сеть освещения МОП одна и начинается у щитов (v0.6), а не посередине ниши, где шкаф СС и лоток
    for b in (one, two):
        xs = [p["pos_dxf_mm"][0] for p in b.panels]
        low = load_params(DEFAULT_PARAMS_PATH).num("mop_box_z_mm")
        (x,) = {q["pts"][0][0] for q in b.lines("E-EO-MOP") if q["pts"][0][2] == low}
        assert min(xs) - 600.0 <= x <= max(xs) + 600.0
        assert abs(x - b.elements("ss_floor_cabinet")[0]["pos"][0]) >= 300.0
    few, more = (b.qty("ЭОМ: освещение МОП") for b in (one, two))
    metres = {k for k in few if k.startswith(("ППГ", "Труба"))}
    assert {k: v for k, v in few.items() if k not in metres} == {
        k: v for k, v in more.items() if k not in metres
    }
    # ряд щитов другой — начало сети сдвигается вместе с ним: длина отличается на полряда
    assert all(few[k] == pytest.approx(more[k], abs=2.0) for k in metres)
    # стояков ЭО столько же, сколько щитов
    assert (len(one.lines("E-EO-RISER")), len(two.lines("E-EO-RISER"))) == (1, 2)
    assert (
        two.cand["checks"]["trees"]["passed"] and two.cand["checks"]["no_wall_crossing"]["passed"]
    )


def test_schedule_names_the_panel_by_its_apartments_and_lists_the_devices(
    built: dict[str, Built],
) -> None:
    panels = built["two"].qty("ЭОМ: щиты")
    name = "Щит этажный учётно-распределительный УЭРВ на 2 кв., ширина 800 мм"
    assert panels[name] == 2
    assert built["one"].qty("ЭОМ: щиты")[name.replace("на 2 кв.", "на 4 кв.")] == 1
    for key in ("one", "two"):  # начинка — на квартиру: от числа щитов не зависит
        devices = built[key].qty("ЭОМ: начинка этажных щитов")
        assert len(devices) == 3 and set(devices.values()) == {4}
        assert any(item.startswith("Счётчик") for item in devices)
    row = next(
        q for q in built["two"].cand["quantities"] if q["system"] == "ЭОМ: начинка этажных щитов"
    )
    assert row["formula"] == "по одному на квартиру: 4 шт"


def test_width_comes_from_the_operator_else_from_the_table(built: dict[str, Built]) -> None:
    assert [(p["width_mm"], p["width_source"]) for p in built["one"].panels] == [(800, "operator")]
    assert [(p["width_mm"], p["width_source"]) for p in built["auto"].panels] == [(600, "table")]
    prov = built["two"].cand["provenance"]
    assert (prov["floor_panels"], prov["floor_panel_width_mm"]) == (2, 800)


def test_too_few_panels_is_a_remark_not_a_silent_overload(tmp_path: Path) -> None:
    """Предел квартир на щит — параметр; здесь 3, чтобы четырёх квартир этажа хватило."""
    params = tmp_path / "params.json"
    raw = json.loads(DEFAULT_PARAMS_PATH.read_text("utf-8"))
    raw["panel_floor_max_apts"]["value"] = 3
    raw["panel_floor_width_by_apts"]["value"] = {"2": 600}
    params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    files = _write(tmp_path)
    done = _run(files, tmp_path / "one", "--floor-panels", "1", "--params", str(params))
    assert done.returncode == 0, done.stderr
    # ширины на четыре квартиры в таблице нет: предел квартир не скрывает второго замечания
    assert {"panel_over_capacity", "panel_floor_size_unknown"} <= Built(tmp_path / "one").codes()
    done = _run(files, tmp_path / "auto", "--params", str(params))
    assert [p["apartments_count"] for p in Built(tmp_path / "auto").panels] == [2, 2]


@pytest.mark.parametrize(
    "extra",
    [
        ("--floor-panels", "0"),
        ("--floor-panels", "13"),
        ("--floor-panel-width-mm", "200"),
        ("--floor-panel-width-mm", "1600"),
    ],
)
def test_values_outside_limits_are_an_input_error(tmp_path: Path, extra: tuple[str, ...]) -> None:
    done = _run(_write(tmp_path), tmp_path / "out", *extra)
    assert done.returncode == 2
    assert json.loads(done.stderr.splitlines()[-1])["code"] == "floor_panels_invalid"
    shutil.rmtree(tmp_path / "out", ignore_errors=True)
