"""Работа по готовым архитектурным листам (v0.6): подписи ниш АР, реестр стояков, границы квартир,
знаки отверстий, шахты лифтов, общая терраса, один лоток. Каждый тест — случай, на котором
генератор ошибался на листах АР; этаж синтетический (synth)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pymupdf
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from cad_eom import geo
from cad_eom.given import (
    SCHEMA,
    Given,
    _marks_back,
    _unlisted,
    read_given,
    simple_parts,
    split_label,
)
from cad_eom.lift_shafts import _openings
from cad_eom.mop import _spare, _without_railing, emergency
from cad_eom.openings import Clip, fill_clips, visible_walls
from cad_eom.params import DEFAULT_PARAMS_PATH, load_params
from cad_eom.site import Site
from cad_eom.ss import Ss
from cad_mep.dxfin import Door
from cad_mep.errors import MepError
from cad_mep.params import load_params as load_mep_params
from cad_mep.pdfsrc import WallFill
from cad_mep.rooms import DoorLink
from tests import synth
from tests.test_floor_panels import MARKS, NICHE, Built, Rect, _build, _run, _write

SX, SY = synth.SHIFT
EM = "ЭОМ: аварийное освещение МОП"
SPZ = ("СПЗ", 12900.0, 6300.0)
STAIR = {"1-0.2": "ЛК-1.1"}
TWO = ("--floor-panels", "2", "--floor-panel-width-mm", "800")
NICHE_IN: Rect = (NICHE[0] + 120.0, 6660.0, NICHE[1] - 120.0, 6940.0)  # внутри ниши ЭО
SHAFT: Rect = (19200.0, 7060.0, 21200.0, 9000.0)  # шахта лифта за северной стеной коридора
LIFT_DOOR = (19650.0, 20750.0)
WALL_12: Rect = (11940.0, 500.0, 12060.0, 4940.0)  # граница квартир 1 и 2


def dxf(*pts: tuple[float, float]) -> list[list[float]]:
    return [[x + SX, y + SY] for x, y in pts]


def rect(r: Rect) -> list[list[float]]:
    return dxf((r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3]))


def given(folder: Path, **kw: Any) -> tuple[str, str]:
    path = folder / "given.json"
    path.write_text(json.dumps({"schema": SCHEMA, **kw}, ensure_ascii=False), encoding="utf-8")
    return "--given", str(path)


def _split_wall(floor: Any, wall: Rect, gap: tuple[float, float]) -> None:
    """Проём в стене вдоль x."""
    host = next(w for w in floor.walls if w[1] == wall[1] and w[0] <= gap[0] and w[2] >= gap[1])
    floor.walls.remove(host)
    floor.walls += [(host[0], host[1], gap[0], host[3]), (gap[1], host[1], host[2], host[3])]


def _lift(floor: Any, label: str | None = "ЛП") -> None:
    x0, y0, x1, y1 = SHAFT
    floor.walls += [(x0 - 120, y0, x0, y1 + 120), (x1, y0, x1 + 120, y1 + 120)]
    floor.walls.append((x0, y1, x1, y1 + 120))
    _split_wall(floor, (0.0, 6940.0, 0.0, 0.0), LIFT_DOOR)
    if label:
        floor.labels.append((label, (x0 + x1) / 2, 7900.0))


def _shared_terrace(floor: Any, west: str = "1-3/5") -> None:
    """Квартиры 3 и 4: за кухнями одна терраса без перегородки, с дверью из каждой."""
    floor.walls.remove((11940.0, 7060.0, 12060.0, 11500.0))
    floor.walls.append((11940.0, 7060.0, 12060.0, 10540.0))
    synth.mep._hwall(floor, 10600.0, 6060.0, 17940.0, [(8550.0, 9450.0), (14550.0, 15450.0)])
    for x in (8550.0, 14550.0):
        floor.doors.append(synth.mep.Door((x, 10600.0), (x + 900.0, 10600.0)))
    floor.labels += [(west, 7000.0, 11000.0), ("1-4/5", 17000.0, 11000.0)]
    floor.expl += [(f"1-{k}/5", "Терраса", 5.0) for k in (3, 4)]


ROOF: Rect = (500.0, 500.0, 5940.0, 1940.0)  # за наружным контуром: крыша нижнего этажа


def _mark_outside(floor: Any) -> None:
    """Спальня квартиры 1 кончается у y = 2 м, дальше — крыша с выходом на неё; марка спальни
    напечатана на крыше, а сама спальня осталась без марки."""
    synth.mep._hwall(floor, 2000.0, 500.0, 5940.0, [(3000.0, 3900.0)])
    floor.doors.append(synth.mep.Door((3000.0, 2000.0), (3900.0, 2000.0)))
    floor.labels = [lab for lab in floor.labels if lab[0] != "1-1/1"]
    floor.labels.append(("1-1/1", 3000.0, 1500.0))


def _no_wall_between_1_and_2(floor: Any) -> None:
    floor.walls.remove(WALL_12)
    floor.walls.append((WALL_12[0], 500.0, WALL_12[2], 3700.0))


def _wardrobe(floor: Any) -> None:
    floor.walls.remove(WALL_12)
    floor.walls.append((WALL_12[0], 3000.0, WALL_12[2], 4940.0))
    synth.mep._vwall(floor, 12900.0, 500.0, 2940.0, [(1200.0, 2100.0)])
    floor.doors.append(synth.mep.Door((12900.0, 1200.0), (12900.0, 2100.0)))
    floor.labels.append(("1-2/5", 12450.0, 2500.0))
    floor.expl.append(("1-2/5", "Гардеробная", 2.0))


def _bathroom_like_a_terrace(floor: Any) -> None:
    synth.mep.drop_labels(floor, {"1-3/4"})
    floor.expl = [e for e in floor.expl if e[0] != "1-3/4"]
    floor.labels.append(("1-3/5", 7000.0, 13000.0))
    floor.expl.append(("1-3/5", "Лоджия", 3.36))


def _clip_fill(pdf: Path, rings: Sequence[Sequence[tuple[float, float]]], fill: Rect) -> None:
    """Заливка чёрным прямоугольника fill, обрезанная контурами rings (мм здания)."""

    def at(x: float, y: float) -> str:
        a, b = synth.mep._pt(x, y)
        return f"{a:.4f} {500.0 - b:.4f}"

    path = " ".join(
        f"{at(*r[0])} m " + " ".join(f"{at(*q)} l" for q in [*r[1:], r[0]]) for r in rings
    )
    (x0, y0), (x1, y1) = (at(*fill[:2]).split(), at(*fill[2:]).split())
    w, h = float(x1) - float(x0), float(y1) - float(y0)
    data = f"q {path} W n 0 0 0 rg {x0} {y0} {w:.4f} {h:.4f} re f Q\n"
    doc = pymupdf.open(str(pdf))
    page = doc[0]
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, data.encode())
    refs = " ".join(f"{x} 0 R" for x in [*page.get_contents(), xref])
    doc.xref_set_key(page.xref, "Contents", f"[{refs}]")
    doc.saveIncr()
    doc.close()


def _at(b: Built, subtype: str, word: str = "") -> list[tuple[float, float]]:
    return sorted(
        (e["pos"][0] - SX, e["pos"][1] - SY) for e in b.elements(subtype) if word in e["name"]
    )


REGISTRY = [
    *({"system": "ЭО", "x_mm": x + SX, "y_mm": 6790.0 + SY} for x in MARKS),
    {"system": "СПЗ", "x_mm": SPZ[1] + SX, "y_mm": SPZ[2] + SY},
]
HYDRANTS = [(8000.0, 6900.0), (16500.0, 5100.0)]


def _scene(root: Path, name: str) -> Built:
    folder = root / name
    folder.mkdir()
    lift: dict[str, Any] = {"room": (SPZ,), "names": STAIR}
    if name == "plain":  # подписи модели: образец для остальных
        return _build(folder, _write(folder, room=(SPZ,), names=STAIR), *TWO)
    if name == "ar_labels":  # подписи листа АР вместо шифров модели
        files = _write(
            folder,
            (),
            extra=tuple(("ЭОМ", x) for x in MARKS),
            room=(("ЭОМ-СПЗ", *SPZ[1:]),),
            names=STAIR,
        )
        return _build(folder, files, *TWO)
    if name == "registry":  # стояки — из реестра, чужая подпись «ЭОМ» на листе не читается
        files = _write(
            folder,
            (),
            extra=(("ЭОМ", 13500.0),),
            room=(("ВД", 700.0, 6500.0),),
            names=STAIR,
            tweak=lambda f: synth.mep.drop_labels(f, {"ПК"}),
        )
        more = given(folder, risers=REGISTRY, hydrants=dxf(*HYDRANTS), direction_signs=True)
        return _build(folder, files, *TWO, *more)
    if name == "wedge":  # знак отверстия в плите на всю нишу
        files = _write(folder, room=(SPZ,), names=STAIR)
        x0, y0, x1, y1 = NICHE_IN
        ring = [(x0, y0), (x0, y1), (x1, y1), (x1, y1 - 20.0), (x0 + 60.0, y1 - 60.0)]
        _clip_fill(files["pdf"], [ring], NICHE_IN)
        return _build(folder, files, *TWO)
    if name == "lift":
        return _build(folder, _write(folder, tweak=_lift, **lift), *TWO)
    if name == "lift_given":  # лифт на листе не подписан, место — с других этажей
        files = _write(folder, tweak=lambda f: _lift(f, None), **lift)
        return _build(folder, files, *TWO, *given(folder, lifts=dxf((20200.0, 7900.0))))
    if name in ("terrace", "double_mark"):
        mark = "1-3/5" if name == "terrace" else "1-3/4"  # номер санузла напечатан и на террасе
        files = _write(folder, room=(SPZ,), names=STAIR, tweak=lambda f: _shared_terrace(f, mark))
        extra: dict[str, Any] = {"walls": [rect((11990.0, 10540.0, 12010.0, 11500.0))]}
        extra["cold"] = ["1-3/5", "1-4/5"]
        extra["places"] = [{"id": "1-3/4", "x_mm": 11000.0 + SX, "y_mm": 8000.0 + SY}]
        return _build(folder, files, *TWO, *given(folder, **extra))
    if name == "borders":  # стены между квартирами 1 и 2 на листе нет; контуры идут через двери
        files = _write(folder, room=(SPZ,), names=STAIR, tweak=_no_wall_between_1_and_2)
        lines = [(6060.0, 4990.0, 17940.0, 5010.0), (11990.0, 500.0, 12010.0, 5000.0)]
        # разметка квартиры 1 не дошла до входной двери: граница — поперёк прихожей
        lines.append((8300.0, 4240.0, 9880.0, 4260.0))
        homes = [rect((500.0, 500.0, 11990.0, 4240.0)), rect((12010.0, 500.0, 23500.0, 4940.0))]
        more = given(folder, walls=[rect(r) for r in lines], apartments=homes)
        return _build(folder, files, *TWO, *more)
    if name == "inner_door":  # стены между кухнями 1 и 2 нет, рядом — дверь гардеробной квартиры 2
        files = _write(folder, room=(SPZ,), names=STAIR, tweak=_wardrobe)
        homes = [rect((500.0, 500.0, 11990.0, 4940.0)), rect((12010.0, 500.0, 23500.0, 4940.0))]
        border = [rect((11990.0, 500.0, 12010.0, 3000.0))]
        return _build(folder, files, *TWO, *given(folder, walls=border, apartments=homes))
    if name == "cold_area":  # санузел без марки, лоджия — той же площади
        files = _write(folder, room=(SPZ,), names=STAIR, tweak=_bathroom_like_a_terrace)
        return _build(folder, files, *TWO, *given(folder, cold=["1-3/5"]))
    if name in ("roof", "outline", "outline_places"):
        files = _write(folder, room=(SPZ,), names=STAIR, tweak=_mark_outside)
        if name == "roof":  # контур не дан: крыша — комната квартиры
            return _build(folder, files, *TWO)
        corners = [
            (500, 2060),
            (6000, 2060),
            (6000, 500),
            (23500, 500),
            (23500, 11500),
            (500, 11500),
        ]
        more = {"outline": [dxf(*corners)]}
        if name == "outline":  # то же двумя контурами
            west = [(500, 2060), (6000, 2060), (6000, 500), (12000, 500), (12000, 11500)]
            east = (12000.0, 500.0, 23500.0, 11500.0)
            more["outline"] = [dxf(*west, (500, 11500)), rect(east)]
        if name == "outline_places":
            more["places"] = [{"id": "1-1/1", "x_mm": 3000.0 + SX, "y_mm": 3500.0 + SY}]
        return _build(folder, files, *TWO, *given(folder, **more))
    raise AssertionError(name)


NAMES = (
    "plain",
    "ar_labels",
    "registry",
    "wedge",
    "lift",
    "lift_given",
    "terrace",
    "double_mark",
    "borders",
    "inner_door",
    "cold_area",
    "roof",
    "outline",
    "outline_places",
)


@pytest.fixture(scope="module")
def ready(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Built]:
    root = tmp_path_factory.mktemp("ready")
    with ThreadPoolExecutor(2) as pool:
        return dict(zip(NAMES, pool.map(lambda n: _scene(root, n), NAMES), strict=True))


# ---------- подписи и реестр стояков
def test_labels_of_the_architect_are_read_as_riser_codes() -> None:
    names = load_params(DEFAULT_PARAMS_PATH).text_map("riser_label_aliases")
    assert split_label("ЭОМ", names) == [("ЭО", 0, 3)]
    assert split_label("ЭОМЭОМ_СПЗ", names) == [("ЭО", 0, 3), ("СПЗ", 3, 10)]
    assert split_label("СС-СПЗ", names) == [("СС", 0, 6)]
    assert split_label("ЭОМ2", names) is None and split_label("", names) is None


@pytest.mark.parametrize("name", ["ar_labels", "registry", "wedge", "lift", "lift_given"])
def test_the_panels_stand_where_they_do_with_plain_labels(
    ready: dict[str, Built], name: str
) -> None:
    same, b = ready["plain"], ready[name]
    # соседние подписи «ЭОМ» на листе наезжают друг на друга: место — с точностью до полслова
    tol = 100.0 if name == "ar_labels" else 1.0
    for p, q in zip(b.panels, same.panels, strict=True):
        assert p["pos_dxf_mm"] == pytest.approx(q["pos_dxf_mm"], abs=tol)
    assert b.cand["checks"]["apartments_served"]["passed"]


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"schema": "other"},
        {"schema": SCHEMA, "risers": [{"system": "ТС", "x_mm": 1, "y_mm": 1}]},
        {"schema": SCHEMA, "risers": [{"system": "ЭО", "x_mm": True, "y_mm": 1}]},
        {"schema": SCHEMA, "risers": None},
        {"schema": SCHEMA, "outline": [[[0, 0], [9, 9], [9, 0], [0, 9]]]},
        {"schema": SCHEMA, "hydrants": [[1]]},
        {"schema": SCHEMA, "lifts": {"x": 1}},
        {"schema": SCHEMA, "walls": [[[0, 0], [1, 1]]]},
        {"schema": SCHEMA, "marks": [{"x_mm": 1, "y_mm": 1}]},
        {"schema": SCHEMA, "cold": "1-1/5"},
        {"schema": SCHEMA, "direction_signs": 1},
    ],
)
def test_a_wrong_file_of_given_data_is_refused(tmp_path: Path, raw: object) -> None:
    path = tmp_path / "g.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(MepError, match="given"):
        read_given(path)
    assert read_given(None) == Given()


# ---------- знаки отверстий и стены с проёмами
def test_a_wedge_is_an_opening_and_two_parts_are_a_wall(tmp_path: Path) -> None:
    files = _write(tmp_path)
    hole, wall = (3000.0, 1000.0, 4000.0, 1500.0), (6000.0, 1000.0, 9000.0, 1200.0)
    x0, y0, x1, y1 = hole
    _clip_fill(
        files["pdf"], [[(x0, y0), (x0, y1), (x1, y1), (x1, y1 - 20), (x0 + 40, y1 - 40)]], hole
    )
    parts = [(6000.0, 1000.0, 6500.0, 1200.0), (8000.0, 1000.0, 9000.0, 1200.0)]
    corners = [[(a, b), (c, b), (c, d), (a, d)] for a, b, c, d in parts]
    _clip_fill(files["pdf"], corners, wall)
    with pymupdf.open(str(files["pdf"])) as doc:
        sign, jambs = fill_clips(doc[0], synth.mep.SCALE)
    assert sign.sign and not jambs.sign and len(jambs.parts) == 2

    def fill(r: Rect) -> WallFill:
        a, b = synth.mep._pt(r[0], r[3]), synth.mep._pt(r[2], r[1])
        return WallFill([a, (b[0], a[1]), b, (a[0], b[1])], (*a, *b))

    other = fill((0.0, 0.0, 500.0, 500.0))
    got = visible_walls([fill(hole), fill(wall), other], [sign, jambs])
    assert got[-1] is other and len(got) == 3, "знак убран, стена — из двух частей"
    sizes = [round((w.bbox[2] - w.bbox[0]) * synth.mep.SCALE) for w in got[:2]]
    assert sorted(sizes) == [500, 1000]


def test_a_long_wall_with_a_doorway_is_not_a_sign() -> None:
    """Стена с узким остатком занимает малую часть рамки, но она не чёрная."""
    clip = Clip((0.0, 0.0, 40.0, 3.0), (((0.0, 0.0), (8.0, 0.0), (8.0, 3.0), (0.0, 3.0)),), False)
    whole = WallFill([(0, 0), (40, 0), (40, 3), (0, 3)], (0.0, 0.0, 40.0, 3.0))
    assert [w.bbox for w in visible_walls([whole], [clip])] == [(0.0, 0.0, 8.0, 3.0)]


def test_a_black_wall_is_not_a_sign(tmp_path: Path) -> None:
    """Г-образная стена и стена с двумя простенками чёрные и занимают малую часть рамки."""
    files = _write(tmp_path)
    corner = [(0, 0), (2000, 0), (2000, 200), (200, 200), (200, 2000), (0, 2000)]
    _clip_fill(files["pdf"], [[(float(x), float(y)) for x, y in corner]], (0.0, 0.0, 2e3, 2e3))
    jambs = [[(x, 0.0), (x + 300, 0.0), (x + 300, 200.0), (x, 200.0)] for x in (4000.0, 6700.0)]
    _clip_fill(files["pdf"], jambs, (4000.0, 0.0, 7000.0, 200.0))
    with pymupdf.open(str(files["pdf"])) as doc:
        assert [q.sign for q in fill_clips(doc[0], synth.mep.SCALE)] == [False, False]


def test_a_partition_inside_an_opening_stays() -> None:
    sign = Clip((0.0, 0.0, 20.0, 20.0), (), True)
    fills = [WallFill([], (0.0, 0.0, 20.0, 20.0)), WallFill([], (9.0, 0.0, 11.0, 20.0))]
    assert visible_walls(fills, [sign]) == fills[1:]


def test_a_ring_is_cut_into_parts_without_holes() -> None:
    ring = box(0, 0, 100, 100).difference(box(10, 10, 90, 90))
    parts = simple_parts(ring)
    assert all(not p.interiors for p in parts)
    assert sum(p.area for p in parts) == pytest.approx(ring.area)
    assert not any(p.contains(Point(50, 50)) for p in parts)


# ---------- лифты
def _inside(q: tuple[float, float], r: Rect) -> bool:
    return r[0] < q[0] < r[2] and r[1] < q[1] < r[3]


@pytest.mark.parametrize("name", ["lift", "lift_given"])
def test_a_lift_shaft_is_a_room_of_its_own(ready: dict[str, Built], name: str) -> None:
    b, plain = ready[name], ready["plain"]
    assert not [q for t in ("light_mop", "light_em") for q in _at(b, t) if _inside(q, SHAFT)]
    for q in b.routes["polylines"]:
        assert not any(_inside((x - SX, y - SY), SHAFT) for x, y, _z in q["pts"]), q["layer"]
    area = {
        k: {r["name"]: r["area_m2"] for r in v.cand["checks"]["mop_lighting"]["rooms"]}["Коридор"]
        for k, v in (("lift", b), ("plain", plain))
    }
    assert area["lift"] == pytest.approx(area["plain"], abs=0.3), "шахта — не площадь коридора"
    assert "lift_shaft_not_separated" not in b.codes()


def _boxes(*rects: Rect) -> list[Polygon]:
    return [box(*r) for r in rects]


def test_a_walk_through_cabin_has_two_doorways() -> None:
    """Кабина 2,8 × 2,2 м между двумя холлами; за стеной — узкие шахты."""
    walls = _boxes(
        (0, 2000, 700, 2200), (2100, 2000, 4000, 2200),  # проём 700–2100 в нижний холл
        (0, 4400, 700, 4600), (2100, 4400, 4000, 4600),  # и такой же в верхний
        (-200, 2000, 0, 4600), (2800, 2200, 3000, 4400),
        (3400, 2200, 3600, 4400), (4000, 0, 4200, 6600), (-200, 0, 0, 2000),
        (-200, 4600, 0, 6600), (-200, -200, 4200, 0), (-200, 6600, 4200, 6800),
    )  # fmt: skip
    openings, reason = _openings(("ЛПП", (1400.0, 3300.0)), walls, load_mep_params(), 1600.0)
    assert not reason and len(openings) == 2
    for a, b in openings:
        assert geo.dist(a, b) == pytest.approx(1400.0, abs=80.0)
        assert min(abs(a[1] - 2100.0), abs(a[1] - 4500.0)) < 60.0, "посередине толщины стены"


def test_a_shaft_behind_solid_walls_has_no_doorway() -> None:
    walls = _boxes(
        (0, 0, 2000, 200), (0, 2000, 2000, 2200), (0, 0, 200, 2200), (1800, 0, 2000, 2200)
    )
    assert _openings(("ЛП", (1000.0, 1100.0)), walls, load_mep_params(), 1600.0) == ([], "")


def test_a_lift_in_an_open_hall_is_a_remark() -> None:
    walls = _boxes((0, 0, 9000, 200), (0, 8000, 9000, 8200))
    openings, reason = _openings(("ЛП", (4500.0, 4000.0)), walls, load_mep_params(), 1600.0)
    assert not openings and reason


def test_a_piece_of_a_hall_is_not_a_shaft() -> None:
    """Проём кабины 1,4 м; при пределе уже него — то же, что подпись-выноска в холле."""
    walls = _boxes(
        (0, 2000, 700, 2200), (2100, 2000, 3000, 2200), (0, 4400, 3000, 4600),
        (-200, 0, 0, 4600), (2800, 2200, 3000, 4400), (3000, 0, 3200, 2200), (-200, -200, 3200, 0),
    )  # fmt: skip
    at = ("ЛП", (1400.0, 3300.0))
    assert len(_openings(at, walls, load_mep_params(), 1600.0)[0]) == 1
    openings, reason = _openings(at, walls, load_mep_params(), 1000.0)
    assert not openings and "шире двери" in reason


# ---------- границы квартир
@pytest.mark.parametrize("name", ["terrace", "double_mark", "borders", "inner_door", "outline"])
def test_every_apartment_is_served(ready: dict[str, Built], name: str) -> None:
    b = ready[name]
    assert len(b.cand["apartments"]) == 4 and b.cand["checks"]["apartments_served"]["passed"]
    assert not {"apt_no_entry", "rooms_lost"} & set(b.codes())


def test_a_loggia_takes_no_room_by_area(ready: dict[str, Built]) -> None:
    b = ready["cold_area"]
    bathroom = (10060.0, 7060.0, 11940.0, 8940.0)
    assert any(_inside(q, bathroom) for q in _at(b, "light_temp")), "санузел остался комнатой"


def test_the_given_file_is_in_the_provenance(ready: dict[str, Built]) -> None:
    prov = [ready[n].cand["provenance"] for n in ("borders", "inner_door", "plain")]
    assert prov[0]["given_sha256"] != prov[1]["given_sha256"] and prov[2]["given_sha256"] is None


def test_a_mark_from_outside_goes_to_its_own_apartment() -> None:
    """За фасадом напротив кухни квартиры 2 напечатана марка кухни квартиры 1."""
    lab = np.zeros((30, 60), dtype=np.int32)
    lab[10:20, 0:20], lab[10:20, 21:41], lab[0:9, :] = 1, 2, 3
    mark = lambda k, x, y: SimpleNamespace(  # noqa: E731
        room_id=f"1-{k}/3", section="1", apt_index=k, word=SimpleNamespace(c=(x, y))
    )
    comps = {
        1: SimpleNamespace(id=1, kind="unlabeled", room_labels=[]),
        2: SimpleNamespace(id=2, kind="room", room_labels=[mark(2, 3000.0, 1500.0)]),
        3: SimpleNamespace(id=3, kind="room", room_labels=[mark(1, 2500.0, 800.0)]),
    }
    pm: Any = SimpleNamespace(
        model=SimpleNamespace(lab=lab, comps=comps, gr=SimpleNamespace(step=100.0))
    )
    _marks_back(pm, Given(), SimpleNamespace(), {3})  # type: ignore[arg-type]
    assert [r.room_id for r in comps[1].room_labels] == ["1-1/3"]
    assert len(comps[2].room_labels) == 1


def test_registry_codes_leave_a_joint_label() -> None:
    codes = ("ЭО", "СС", "ОВ", "ВК")
    got = [_unlisted(t, codes) for t in ("ЭО/СС", "ЭОСС", "ОВ/СС", "ОВВК", "СПЗ", "1-1/2")]
    assert got == ["", "", "ОВ", "ОВВК", "", "1-1/2"]


def test_without_the_borders_the_same_floor_loses_apartments(tmp_path: Path) -> None:
    files = _write(tmp_path, room=(SPZ,), names=STAIR, tweak=_no_wall_between_1_and_2)
    done = _run(files, tmp_path / "out", *TWO)
    assert done.returncode != 0 or len(Built(tmp_path / "out").cand["apartments"]) < 4


def test_a_bathroom_number_on_a_terrace_makes_no_bathroom(ready: dict[str, Built]) -> None:
    b, plain = ready["double_mark"], ready["plain"]
    boxes = [_at(v, "bonding_box") for v in (b, plain)]
    assert len(boxes[0]) == len(boxes[1]) == 4 and all(y < 10600.0 for _x, y in boxes[0])


def _on_the_roof(b: Built) -> int:
    return sum(
        _inside((e["pos"][0] - SX, e["pos"][1] - SY), ROOF)
        for e in b.routes["elements"]
        if e["apt"]
    )


@pytest.mark.parametrize("name", ["outline", "outline_places"])
def test_nothing_of_an_apartment_stays_outdoors(ready: dict[str, Built], name: str) -> None:
    b, plain = ready[name], ready["plain"]
    assert _on_the_roof(ready["roof"]) > 0, "без контура светильник уходит на крышу"
    assert _on_the_roof(b) == 0
    assert len(b.elements("light_temp")) == len(plain.elements("light_temp"))
    named = [e["name"] for e in b.elements("light_temp") if "без марки" in e["name"]]
    assert not named, "марка вернулась в спальню"
    assert b.cand["checks"]["apartments_served"]["passed"]


# ---------- освещение
def test_the_nearest_lamp_to_a_hydrant_and_a_turn_is_an_emergency_one() -> None:
    row = [(1000.0 * i, 0.0) for i in range(12)]
    base = emergency(row, [(0.0, 0.0)], [], 0.1)
    assert base == {0, 11}
    got = emergency(row, [(0.0, 0.0)], [], 0.1, [(5200.0, 300.0)], 1950.0)
    assert got == base | {5}, "пожарный шкаф"
    assert emergency(row, [(0.0, 0.0)], [(7000.0, 0.0)], 0.1, (), 1950.0) == {0, 7}, "поворот"
    both = emergency(row, [(0.0, 0.0), (11000.0, 0.0)], [(6000.0, 0.0)], 0.1, (), 1950.0)
    assert both == {0, 11, 6}, "выходы заняли долю, но поворот всё равно освещён"
    near = emergency(row, [(0.0, 0.0)], [], 0.1, [(1500.0, 0.0)], 1950.0)
    assert near == base, "аварийный уже рядом"


def test_hydrants_and_the_direction_sign_come_from_the_given_file(ready: dict[str, Built]) -> None:
    b = ready["registry"]
    lamps = _at(b, "light_em")
    for q in HYDRANTS:
        assert min(math.dist(q, e) for e in lamps) <= 2000.0
    assert "mop_hydrants_not_shown" not in b.codes()
    assert "mop_hydrant_signs_apart" in b.codes(), "указатели «ПК» не поставлены — не молча"
    arrow = "Указатель направления эвакуации со стрелкой, с автономным питанием"
    assert b.qty(EM)[arrow] == 1 and len(_at(b, "exit_sign", "направления")) == 1
    assert arrow not in ready["plain"].qty(EM)


def test_the_room_of_panels_is_technical_whatever_its_name() -> None:
    names = {1: "Коридор", 2: "Коридор", 3: "Лифтовой холл", 4: "Коридор"}
    door = Door("d", (0.0, 0.0), (900.0, 0.0))
    walk = [DoorLink(door, 4, 2), DoorLink(door, 3, 4)]
    site: Any = SimpleNamespace(
        p=load_params(DEFAULT_PARAMS_PATH),
        panel_rooms=set(),
        apt_of_comp={7: 0},
        m=SimpleNamespace(door_links=[DoorLink(door, 1, 2), DoorLink(door, 2, 7), *walk]),
        rooms_of=lambda c: [SimpleNamespace(name=names[c], room_id=f"1-0.{c}")],
    )
    site.is_stair = lambda n: Site.is_stair(site, n)
    site.mop_kind = lambda c: Site.mop_kind(site, c)
    assert Site.find_panel_rooms(site, [1, 1, 3]) == ["Коридор 1-0.1"]
    assert [site.mop_kind(c) for c in (1, 2, 3)] == ["tech", "corridor", "hall"]
    assert Site.find_panel_rooms(site, [2]) == [], "в коридор выходят квартиры"
    assert site.mop_kind(2) == "corridor"
    assert Site.find_panel_rooms(site, [4]) == [], "через него выходят к лестнице"
    assert site.mop_kind(4) == "corridor"


def test_one_lamp_stays_a_working_one() -> None:
    row = [(0.0, 0.0), (1000.0, 0.0), (9000.0, 0.0)]
    assert _spare(row, {0, 1, 2}, [(500.0, 0.0), (9000.0, 0.0)], 1950.0) == 1
    assert _spare(row, {0, 1, 2}, [], 1950.0) == 2


def test_a_railing_belongs_to_the_stair_and_a_pilaster_does_not() -> None:
    room = np.ones((20, 20), dtype=bool)
    room[5:15, 9:11] = False
    assert _without_railing(room, 3).all()
    room = np.ones((20, 20), dtype=bool)
    room[0:8, 9:11] = False
    assert not _without_railing(room, 3)[3, 10]


# ---------- лоток
def test_a_branch_starts_only_from_the_laid_tray(monkeypatch: pytest.MonkeyPatch) -> None:
    """Второй путь идёт к цели в обход уже проложенного и возвращается на него: обход не лоток."""
    ways = {3: [0, 1, 2, 3], 6: [0, 5, 2, 6], 8: [2, 8]}
    seen: list[list[int]] = []

    def tree(_rg: object, sources: list[int], goals: set[int], **_kw: object) -> dict[int, float]:
        seen.append(sources)
        return {n: float(k) for k, n in enumerate(ways[min(goals)])}

    monkeypatch.setattr("cad_eom.ss.spt", tree)
    monkeypatch.setattr("cad_eom.ss.node_path", lambda _t, goal: ways[goal])
    site = SimpleNamespace(
        rg_ss=None,
        p=SimpleNamespace(num=lambda _k: 0.3),
        tree=lambda *_a: {3: 1.0, 6: 2.0, 8: 3.0},
        mop_only=dict,
    )
    me: Any = SimpleNamespace(s=site, _panel_fronts=set)
    laid = Ss._grow(me, 0, {3, 6, 8})
    assert set(laid.parent) == {0, 1, 2, 3, 6, 8}
    assert 5 not in seen[-1]


def _trays(b: Built) -> list[LineString]:
    out: list[LineString] = []
    for q in b.lines("E-SS-TRAY"):
        pts = [(x, y) for x, y, _z in q["pts"]]
        out += [LineString(s) for s in pairwise(pts) if s[0] != s[1]]
    return out


@pytest.mark.parametrize("name", ["plain", "registry", "lift", "terrace"])
def test_two_trays_never_run_side_by_side(ready: dict[str, Built], name: str) -> None:
    legs = _trays(ready[name])
    for i, a in enumerate(legs):
        for c in legs[i + 1 :]:
            side = a.buffer(400.0, cap_style="flat").intersection(c)
            if side.length > 1000.0:
                u, v = (
                    geo.unit(geo.sub(a.coords[1], a.coords[0])),
                    geo.unit(geo.sub(c.coords[1], c.coords[0])),
                )
                assert abs(geo.dot(u, v)) < 0.7, (list(a.coords), list(c.coords))


@pytest.mark.parametrize("name", NAMES)
def test_nothing_of_the_power_lines_goes_through_the_tray(
    ready: dict[str, Built], name: str
) -> None:
    assert ready[name].cand["checks"]["eo_ss_clashes_mop"]["passed"]


@pytest.mark.parametrize("name", NAMES)
def test_every_apartment_has_its_doorbell(ready: dict[str, Built], name: str) -> None:
    assert len(ready[name].elements("doorbell_leads")) == 4
