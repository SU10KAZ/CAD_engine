"""Изделия кабельных трасс: кабели, выбор лотка, раскладка, опоры, лоток коридора."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from cad_eom.lay import cables, corridor, layout, pack, path, products, supports, trays
from cad_mep.errors import MepError


@pytest.mark.parametrize(
    ("mark", "size", "count", "od"),
    [
        ("ГРЩ1.РП1-1 ППГнг(А)-HF 10х1х240", "1×240", 10, 26.3),
        ("ППГнг(А)-HF 5×6 в трубе ПВХ Ø32", "5×6", 1, 15.8),
        # магистраль/отвод: в стояке один кабель первого сечения
        ("К1.1.А-17 ППГнг(А)-FRHF 3х4/3х1,5", "3×4", 1, 13.1),
        ("ПуГПнг(А)-HF 1х6 в трубе", "1×6", 1, 5.4),
    ],
)
def test_mark_gives_real_cable(mark: str, size: str, count: int, od: float) -> None:
    c = cables.power(mark)
    assert c is not None
    assert (c.size, c.count, c.od) == (size, count, od)


def test_unknown_section_is_an_error() -> None:
    assert cables.power("отпайка к щиту") is None
    with pytest.raises(MepError):
        cables.power("ППГнг(А)-HF 5х7")


def _cable(mark: str) -> cables.Cable:
    c = cables.power(mark)
    assert c is not None
    return c


def test_tray_is_chosen_by_place_and_fill() -> None:
    feeder = trays.choose("feeder", [_cable("ППГнг(А)-HF 10х1х240")])
    assert (feeder.form, feeder.w, feeder.h, feeder.t) == ("tray_perforated", 200, 100, 1.0)
    assert feeder.fill <= feeder.limit and feeder.fits
    riser = trays.choose("riser_power", [_cable("ППГнг(А)-HF 5х1х95")] * 8)
    assert (riser.form, riser.w, riser.pitch) == ("tray_ladder", 400, 300)
    roof = trays.choose("roof", [_cable("ППГнг(А)-HF 5х4")])
    assert roof.cover and "горяч" in roof.coating


def test_tray_too_narrow_is_reported_not_hidden() -> None:
    t = trays.choose("riser_power", [_cable("ППГнг(А)-HF 5х1х95")] * 8, max_w=200)
    assert t.w == 200 and not t.fits and t.fill > t.limit


def test_place_without_rule_is_an_error() -> None:
    with pytest.raises(MepError):
        trays.choose("потолок", [])


def test_pipe_keeps_inner_diameter_rule() -> None:
    assert trays.choose_pipe([_cable("ППГнг(А)-HF 5×6")]).od == 32
    given = trays.choose_pipe([_cable("ППГнг(А)-HF 5×6")], 20)
    assert given.od == 20 and not given.fits


def test_fire_box_walls_are_two_layers() -> None:
    # РД: для лотка 200 мм короб 440 мм, стенка - два слоя плиты по 30 мм
    assert trays.fire_box(200, 100) == (440, 376, 60)


def test_product_cards_are_valid() -> None:
    t = trays.choose("riser_signal_fire", [_cable("ППГнг(А)-FRHF 3х1,5")])
    cards = [
        products.tray(t),
        products.cover(t),
        products.partition(t),
        products.joint(t, "bend_h", 90),
        products.cable(_cable("ППГнг(А)-HF 3х2,5")),
        products.pipe(trays.choose_pipe([_cable("ППГнг(А)-HF 3х2,5")])),
        products.box(200, 100),
        products.hanger(300, 312),
        products.bracket(280, t.form),
        products.clip(20, True, 350),
    ]
    for p in cards:
        assert p["source"] and len(p["source"]) <= 300 and len(p["title"]) <= 200
        assert p["key"].isascii() and p["key"] == p["key"].lower() and len(p["key"]) <= 64
        assert all(len(q["name"]) <= 80 and len(q["value"]) <= 200 for q in p["props"])
    assert products.joint(t, "bend_h", 91)["key"] == products.joint(t, "bend_h", 90)["key"]
    assert "регулируемый" in products.joint(t, "bend_h", 70)["title"]


def test_cables_fit_inside_tray_side_by_side() -> None:
    ods = [26.3] * 10
    slots = pack.in_tray(ods, 200, 100, 1.0)
    for s, d in zip(slots, ods, strict=True):
        assert abs(s.u) + d / 2 <= 99 and s.v - d / 2 >= -50 and s.v + d / 2 <= 50
    for i, a in enumerate(slots):
        for b in slots[i + 1 :]:
            assert math.hypot(a.u - b.u, a.v - b.v) >= 26.3 - 0.01


def test_partition_keeps_lines_apart() -> None:
    slots = pack.in_tray([6.5] * 8, 200, 100, 1.0, split=[0, 1] * 4)
    assert all((s.u < 0) == (i % 2 == 0) for i, s in enumerate(slots))


def test_horizontal_tray_never_lies_on_its_side() -> None:
    fr = path.frames([(0, 0, 0), (1000, 0, 0), (1000, 0, -500), (1000, 1000, -500)])
    assert fr[0][2] == fr[2][2] == (0.0, 0.0, 1.0)


def test_bend_is_rounded_and_named() -> None:
    pts, js = path.round_bends([(0, 0, 0), (2000, 0, 0), (2000, 2000, 0), (2000, 3000, -1000)], 200)
    assert [j.kind for j in js] == ["bend_h", "bend_out"]
    assert [j.angle for j in js] == [90, 45]
    assert path.length(pts) < 2000 + 2000 + math.hypot(1000, 1000)
    side = path.offset(pts, 50, 0)
    assert all(abs(path.nearest(pts, p)[1] - 50) < 5 for p in side[1:-1])


def test_supports_follow_step_and_stand_near_bends() -> None:
    s = supports.stations(10_000, 1500, [(4000, 4300)])
    assert s[0] == 300 and s[-1] == 9700
    assert all(b - a <= 1500 + 1e-6 for a, b in itertools.pairwise(s))
    assert any(abs(x - 3700) < 1 for x in s) and any(abs(x - 4600) < 1 for x in s)


def test_hanger_reaches_slab_and_riser_gets_brackets() -> None:
    h = supports.along([(0, 0, 2700), (3000, 0, 2700)], [], w=200, h=50, step=1500, slab=3000)
    assert {x.kind for x in h} == {"hanger"} and all(x.pos[2] + x.rod == 3000 for x in h)
    v = supports.along(
        [(0, 0, 0), (0, 0, 3300)], [], w=400, h=100, step=1000, slab=None, up=(0, 1, 0)
    )
    assert {x.kind for x in v} == {"bracket"} and len(v) >= 4


def _pipe(name: str, xy: list[tuple[float, float]], d: float = 20.0) -> layout.Body:
    return layout.Body(name, xy, d, d)


def test_coincident_pipes_lie_side_by_side() -> None:
    p = [_pipe(str(i), [(0.0, 0.0), (5000.0, 0.0)]) for i in range(5)]
    for q in p:
        q.pin = (False, False)
        layout._emit(q, layout.Profile(q))
    assert layout.clashes(p)
    layout.arrange(p)
    assert not layout.clashes(p)
    # рядом, а не друг под другом: потолок не опускается
    assert max(z for q in p for _, _, z in q.out) == pytest.approx(layout.CLIP + 10)


def test_crossing_pipe_goes_under_the_row_once() -> None:
    row = [_pipe(f"ряд{i}", [(0.0, 40.0 * i), (5000.0, 40.0 * i)]) for i in range(4)]
    one = _pipe("поперёк", [(2500.0, -1000.0), (2500.0, 1500.0)])
    r = layout.arrange([*row, one])
    assert not layout.clashes([*row, one]) and r["crossings"] == 4
    low = [z for _, _, z in one.out if z > layout.CLIP + 10 + 1]
    assert len(low) == 2  # один общий опуск под весь ряд
    assert all(z == layout.CLIP + 10 for q in row for _, _, z in q.out)


def test_shift_never_enters_a_wall() -> None:
    wall = np.zeros((40, 200), dtype=bool)
    wall[:18] = wall[24:] = True  # коридор между y = 450 и y = 600
    w = layout.Walls(wall, 25.0, 0.0, 0.0)
    p = [_pipe(str(i), [(200.0, 520.0), (4800.0, 520.0)]) for i in range(3)]
    layout.arrange(p, w)
    assert all(450 <= y <= 600 for q in p for _, y, _ in q.out)


def test_corridor_tray_joins_lines_and_respects_need() -> None:
    mask = np.zeros((80, 400), dtype=bool)
    mask[4:64, 4:396] = True
    g = corridor.Grid(mask, 25.0, 0.0, 0.0)
    runs = [
        corridor.Run(str(i), (300.0, 300.0), (3000.0 + 1000 * i, 1500.0), 4000.0 + 1000 * i)
        for i in range(6)
    ]
    net = corridor.build(g, runs, 200, lane=250)
    assert len(net.routes) == 6 and len(net.chains) == 1
    for r in net.routes.values():
        assert sum(abs(b - a) for _, a, b in r.legs) >= corridor.MIN_RUN
    assert corridor.need([([32.0] * 20, 1500.0)])[0]
    assert not corridor.need([([20.0] * 5, 1500.0)])[0]


def test_lines_do_not_circle_the_floor_for_a_shared_tray() -> None:
    # кольцевой коридор: до цели справа ближе вправо, хотя лоток уже уходит влево
    mask = np.zeros((240, 240), dtype=bool)
    mask[4:236, 4:236] = True
    mask[60:180, 60:180] = False
    g = corridor.Grid(mask, 25.0, 0.0, 0.0)
    left = [corridor.Run(f"л{i}", (3000.0, 700.0), (700.0, 5000.0), 6500.0) for i in range(4)]
    right = [corridor.Run(f"п{i}", (3000.0, 700.0), (5300.0, 5000.0), 6500.0) for i in range(4)]
    net = corridor.build(g, [*left, *right], 100, lane=300)
    assert not net.skipped and len(net.routes) == 8


@pytest.mark.parametrize(
    ("cable", "title", "prop"),
    [
        (cables.power("ППГнг(А)-HF 3х2,5"), "Кабель ППГнг(А)-HF 3×2,5", ("Сечение", "3×2,5 мм²")),
        (
            cables.signal("ОМВ-нг(А)-HF", "288 (24×12)", "fiber288"),
            "Кабель ОМВ-нг(А)-HF 288 (24×12)",
            ("Волокна", "288 (24×12)"),
        ),
        (
            cables.signal("Кабель шины CAN нг(А)-FRHF", "1×2×0,8", "can"),
            "Кабель шины CAN нг(А)-FRHF 1×2×0,8",
            ("Состав жил", "1×2×0,8"),
        ),
    ],
)
def test_cable_card(cable: cables.Cable, title: str, prop: tuple[str, str]) -> None:
    card = products.cable(cable)
    assert card["title"] == title
    props = [(p["name"], p["value"]) for p in card["props"]]
    assert props[0] == prop
    # диаметр уже есть полем od_mm: второй раз свойством не пишется
    assert "Наружный диаметр" not in dict(props)


# --------------------------------------------------------------------------- по независимому ревью


def _lengths(cable: cables.Cable, count: int) -> cables.Cable:
    return cables.Cable(cable.brand, cable.size, cable.od, cable.kg_m, count, cable.assumed)


def test_signal_pair_is_not_a_single_core_cable() -> None:
    pair = cables.signal("КПСЭнг(А)-FRHF", "1×2×0,5", "1x2x0.5")
    assert not pair.single and _cable("ППГнг(А)-HF 5х1х95").single
    # два слоя - только для одножильных: 220 слаботочных пар входят в один лоток
    t = trays.choose("riser_signal", [_lengths(pair, 220)])
    assert t.fits and t.w <= 400


@pytest.mark.parametrize("place", [r["place"] for r in trays.params()["rules"]])
def test_chosen_tray_really_holds_the_cables(place: str) -> None:
    rng = np.random.default_rng(7)
    marks = ["3х1,5", "3х2,5", "5х4", "5х6", "5х10", "5х25", "5х35", "5х1х95", "5х1х240"]
    for _ in range(60):
        some = [_cable(f"ППГнг(А)-HF {m}") for m in rng.choice(marks, int(rng.integers(1, 12)))]
        t = trays.choose(place, some)
        if not t.fits:
            continue
        each = [c.od for c in some for _ in range(c.count)]
        split = pack.halves(each) if t.partition else None
        half = (t.w / 2 if split else t.w) / 2 - t.t
        slots = pack.in_tray(each, t.w, t.h, t.t, split=split)
        for k, (s, d) in enumerate(zip(slots, each, strict=True)):
            u = s.u if split is None else s.u - (t.w / 4 if split[k] else -t.w / 4)
            assert abs(u) + d / 2 <= half + 0.1 and s.v + d / 2 <= t.h / 2 + 0.1
        for a, b in itertools.combinations(range(len(each)), 2):
            gap = math.hypot(slots[a].u - slots[b].u, slots[a].v - slots[b].v)
            assert gap >= (each[a] + each[b]) / 2 - 0.1


def test_partition_compartments_are_checked_one_by_one() -> None:
    pair = cables.signal("КПСЭнг(А)-FRHF", "2×2×0,75", "2x2x0.75")
    split = [0] * 40 + [1]
    t = trays.choose("parking_signal", [_lengths(pair, 41)], split=split)
    assert 100 * 40 * math.pi * pair.od**2 / 4 / (0.98 * t.w / 2 * t.h) <= t.limit


def test_no_cables_is_an_error() -> None:
    for call in (lambda: trays.choose("feeder", []), lambda: trays.choose_pipe([])):
        with pytest.raises(MepError):
            call()


@pytest.mark.parametrize("od", [28, 75, 110])
def test_given_pipe_is_not_replaced(od: float) -> None:
    with pytest.raises(MepError):
        trays.choose_pipe([_cable("ППГнг(А)-HF 3х2,5")], od)


@pytest.mark.parametrize(
    "mark",
    [
        "ППГнг(А)-HF 5х1х240 + ППГнг(А)-HF 1х120",
        "2х(5х1х240) ППГнг(А)-HF 5х1х240",
        "ППГЭнг(А)-HF 4х10",
        "ВВГнг(А)-LS 5х10",
        "ППГнг(А)-HF 3х50+1х25",
    ],
)
def test_partly_read_mark_is_an_error(mark: str) -> None:
    with pytest.raises(MepError):
        cables.power(mark)


def test_borrowed_diameter_is_marked_as_assumed() -> None:
    assert _cable("ППГнг(А)-FRHF 5х1х6").assumed and not _cable("ППГнг(А)-FRHF 5х1х70").assumed


def test_cable_stays_in_tray_after_riser() -> None:
    pts = [(0, 0, 0), (3000, 0, 0), (3000, 0, 3000), (3000, 4000, 3000)]
    line = path.offset(pts, 90, -30)
    tail = [p for p in line if p[2] > 2900 and p[1] > 200]
    # весь последний участок кабель идёт на своём месте: сбоку 90, ниже оси на 30
    start = max((p for p in line if p[1] <= 200 and p[2] > 2900), key=lambda p: p[1])
    for p in [start, *tail]:
        assert abs(abs(p[0] - 3000) - 90) < 0.1 and abs(p[2] - 2970) < 0.1


def test_different_goods_have_different_keys() -> None:
    seen: dict[str, dict[str, object]] = {}
    pair = cables.signal("КПСЭнг(А)-FRHF", "1×2×0,5", "1x2x0.5")
    for r in trays.params()["rules"]:
        for n in (1, 60):
            t = trays.choose(r["place"], [_lengths(pair, n)])
            cards = [
                products.tray(t),
                products.cover(t),
                products.partition(t),
                products.tee(t, 100),
            ]
            cards += [products.joint(t, "bend_h", a) for a in (45, 90)]
            for p in cards:
                assert seen.setdefault(p["key"], p) == p
    pipe = trays.choose_pipe([pair], 25)
    assert products.pipe(pipe, "П")["key"] != products.pipe(pipe)["key"]


def test_support_stands_before_a_45_bend_and_slope_hangs() -> None:
    pts, js = path.round_bends([(0, 0, 2700), (6000, 0, 2700), (9000, 3000, 2700)], 200)
    a = path.length(pts[: js[0].first + 1])
    s = supports.along(pts, js, w=200, h=50, step=1500, slab=3000)
    assert any(abs(math.dist(x.pos[:2], (a - 300, 0))) < 5 for x in s)
    slope, bends = path.round_bends([(0, 0, 2900), (2000, 0, 2900), (5000, 0, -100)], 200)
    kinds = {x.kind for x in supports.along(slope, bends, w=200, h=50, step=1500, slab=3000)}
    assert kinds == {"hanger"}


def test_nearly_parallel_pipes_that_cross_are_separated() -> None:
    pipes = [
        layout.Body("a", [(0, 0), (5000, 0)], 20, 20),
        layout.Body("b", [(0, 180), (5000, -180)], 20, 20),
    ]
    assert layout.arrange(pipes, None)["crossings"] == 1
    assert not layout.clashes(pipes)


def test_dips_of_one_depth_are_merged() -> None:
    p = layout.Profile(layout.Body("a", [(0, 0), (9000, 0)], 20, 20))
    for k in range(40):
        p.dip(1000 + 60 * k, 1200 + 60 * k, 60)
    assert len(p.dips) == 1 and p.at(2500) == 60


def test_zero_length_body_is_an_error() -> None:
    with pytest.raises(MepError):
        layout.arrange([layout.Body("a", [(0, 0), (0, 0)], 20, 20)], None)


def test_late_line_from_the_right_lies_to_the_right() -> None:
    chain = corridor.Chain([(0, 0), (6000, 0)], lines={"A": (1000, 6000), "B": (3000, 6000)})
    net = corridor.Net(
        [chain],
        {
            "A": corridor.Route([(1000, -900), (1000, 0)], [(0, 1000, 6000)], [(6000, 0)]),
            "B": corridor.Route([(3000, -900), (3000, 0)], [(0, 3000, 6000)], [(6000, 0)]),
        },
        {},
    )
    assert corridor.order(net, 0) == ["A", "B"]


def test_signal_riser_is_not_narrower_than_the_norm() -> None:
    pair = cables.signal("КПСЭнг(А)-FRHF", "1×2×0,5", "1x2x0.5")
    assert trays.choose("riser_signal", [pair]).w == 200


def test_clip_step_comes_from_the_table() -> None:
    assert [products.clip_step(d, False) for d in (16, 20, 25, 32, 50)] == [500, 500, 550, 700, 850]
    with pytest.raises(MepError):
        products.clip_step(63, False)


def test_way_there_and_back_is_removed() -> None:
    p = layout.Body("a", [(0, 0), (4000, 0), (4000, 900), (4000, 0), (9000, 0)], 20, 20)
    layout.arrange([p], None)
    assert [q[:2] for q in p.out] == [(0, 0), (9000, 0)]
