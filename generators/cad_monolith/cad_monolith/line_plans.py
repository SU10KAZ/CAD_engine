"""Линейные схемы несущих конструкций с осями «корпус/ось». Только кандидаты."""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import pymupdf
from shapely import union_all
from shapely.errors import ShapelyError
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from cad_monolith import page_cache
from cad_monolith.axes import Axes, DashTracks, Window, Word, snap_axes, words
from cad_monolith.axis_markers import (
    Bubble,
    Evidence,
    Marks,
    circles,
    crossing_dashes,
    refine,
    region_marks,
)
from cad_monolith.context import Ctx
from cad_monolith.elements import SLAB, SLAB_HOLE, El
from cad_monolith.geom import parts_of, polygons_of
from cad_monolith.hatch_family import HatchStyle, family_style, leading_style
from cad_monolith.opening_marks import (
    Stroke,
    is_pit,
    label_leads,
    level_labels,
    shaft_marks,
    stair_runs,
)
from cad_monolith.params import Params
from cad_monolith.plan_masks import Fragment, Layers, MaskProfile, separate
from cad_monolith.prefix_grid import (
    closed_ring,
    cyrillic_axis,
    isolate_prefix,
    plan_grids,
    polygon_marks,
    prefix_grid,
)
from cad_monolith.scale import load_scale
from cad_monolith.stroke_contacts import longest_gap, peel_outline, round_contacts
from cad_monolith.vertical import run_hatch

_SCHEME = re.compile(r"\bсхема\s+расположения\s+несущих\s+конструкций\b", re.I)
_PLAN = re.compile(r"\bплан\s+несущих\s+конструкций\b", re.I)
TITLE = re.compile(f"{_SCHEME.pattern}|{_PLAN.pattern}", re.I)
_DOT = re.compile(r"([0-9]{1,3})\.([А-Я]|[1-9][0-9]?)")


def roof_floor_conflict(text: str) -> bool:
    # В PDF жирный заголовок бывает записан дважды с разрывом после каждого слова.
    normalized = re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", text.casefold())
    return bool(
        re.search(r"\bплан\s+несущих\s+конструкций\s+кровли\b", normalized)
        and re.search(r"\bплан\s+несущих\s+конструкций\s+\d+\s*(?:-го)?\s*этажа\b",
                      normalized)
    )


def _dot_words(ws: list[Word]) -> list[Word]:
    """Временная запись для prefix_grid. Дробные числа без ряда букв не подходят."""
    groups: dict[str, set[str]] = defaultdict(set)
    result: list[Word] = []
    for x0, y0, x1, y1, name in ws:
        if match := _DOT.fullmatch(name):
            groups[match[1]].add(match[2])
            result.append((x0, y0, x1, y1, name.replace(".", "/")))
    if len(groups) != 1:
        return []
    labels = next(iter(groups.values()))
    if sum(s.isdigit() for s in labels) < 4 or sum(s.isalpha() for s in labels) < 4:
        return []
    return result


def _dot_marks(paths: Sequence[Mapping[str, object]], ws: list[Word], clip: Window) -> Marks:
    rings = circles(paths)
    for path in paths:
        items, rect = path.get("items"), path.get("rect")
        if (path.get("type") != "s" or not isinstance(rect, pymupdf.Rect)
                or not isinstance(items, list) or not 12 <= len(items) <= 128
                or any(item[0] != "l" for item in items)):
            continue
        ring = Bubble((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2, rect.width / 2)
        if closed_ring(ring, (((a.x, a.y), (b.x, b.y)) for _, a, b in items)):
            rings.append(ring)
    return region_marks(ws, rings, clip)


def is_line_plan(page: pymupdf.Page) -> bool:
    # Исключить оглавления со списком названий, но без марок двух направлений.
    if not TITLE.search(page_cache.text(page)):
        return False
    ws = words(page)
    if not _SCHEME.search(page_cache.text(page)):
        return bool(_dot_words(ws))
    labels = {w[4] for w in ws}
    return (
        sum(bool(re.fullmatch(r"\d+/[А-ЯA-Z]", s)) for s in labels) >= 3
        and sum(bool(re.fullmatch(r"\d+/\d+", s)) for s in labels) >= 3
    )


@dataclass(frozen=True)
class Plan:
    axes: Axes
    clip: Window
    net: Window
    window: Window
    style: HatchStyle | None = None
    peers: tuple[int, ...] = ()


type Snapped = tuple[dict[int, float], dict[str, float]]


def _snap(
    grid: Axes, marks: Marks, clip: Window, paths: list[page_cache.Record], p: Params,
    *, short_axes: bool = True,
) -> tuple[Snapped, set[str]]:
    """Положение осей и марки, у которых есть своя линия."""
    matched: set[str] = set()
    tracks: DashTracks = {}
    x, y = snap_axes(grid, paths, p, clip_pt=clip, matched=matched, tracks=tracks)
    refine(grid, Evidence(marks), x, y, p, matched, tracks)
    if not short_axes:
        return (x, y), matched
    # Порог суммы штрихов в snap_axes рассчитан на большой лист: короткую ось подтверждает
    # цепочка через всю сетку точно по центру марки.
    resolution = 1/p.num("axis_snap_round_div")
    axes = [(grid.digit_label(n), v, True) for n, v in x.items()]
    axes += [(grid.letter_label(ch), v, False) for ch, v in y.items()]
    for label, center, digit in axes:
        horizontal = digit == (grid.rotation_deg == 90)
        own = [b.y if horizontal else b.x for b in marks.get(label, [])]
        if label in matched or len(own) != 1 or own[0] != center:
            continue
        cross = list((grid.y_by_let if digit else grid.x_by_num).values())
        if any(h == horizontal and abs(pos-center) <= resolution
               and crossing_dashes(segments, resolution, (min(cross), max(cross)))
               for (h, pos, _), segments in tracks.items()):
            matched.add(label)
    return (x, y), matched


def _confirmed(grid: Axes, marks: Marks, matched: set[str]) -> bool:
    labels = set(grid.x_labels.values()) | set(grid.y_labels.values())
    return labels == matched == set(marks) and all(len(rings) == 1 for rings in marks.values())


def _one_plan(
    marks: Marks, paths: list[page_cache.Record], p: Params,
) -> tuple[Axes, Window, Snapped] | None:
    """Единственная сетка с линиями у всех марок.

    Отброшенная сетка обязана быть заведомо не планом: в одном из направлений ни у одной её
    марки нет линии. Частично подтверждённый соперник или сетка с посторонней маркой внутри —
    это второй вид, поэтому отказ.
    """
    found: list[tuple[Axes, Window, Snapped]] = []
    for grid, local, clip in plan_grids(marks, p):
        snapped, matched = _snap(grid, local, clip, paths, p)
        if _confirmed(grid, local, matched):
            found.append((grid, clip, snapped))
        elif (matched.intersection(grid.x_labels.values())
                and matched.intersection(grid.y_labels.values())):
            return None
    return found[0] if len(found) == 1 else None


def locate(page: pymupdf.Page, p: Params) -> Plan | None:
    paths = page_cache.drawings(page, extended=True)
    rect = page.rect * page.derotation_matrix
    clip = (rect.x0, rect.y0, rect.x1, rect.y1)
    dotted = [] if _SCHEME.search(page_cache.text(page)) else _dot_words(words(page))
    if dotted:
        marks = _dot_marks(paths, dotted, clip)
    else:
        ws = [(*w[:4], cyrillic_axis(w[4])) for w in words(page)]
        marks = polygon_marks(paths, ws, clip)
    whole = prefix_grid(marks, p)
    single = (whole, marks, clip) if whole else None if dotted else isolate_prefix(marks, p)
    result: tuple[Axes, Window, Snapped] | None = None
    if single:
        grid, local, area = single
        # На марках вида 7.1 подтверждение коротких осей не измерялось.
        snapped, matched = _snap(grid, local, area, paths, p, short_axes=not dotted)
        if _confirmed(grid, local, matched):
            result = grid, area, snapped
    if not result and not dotted:
        result = _one_plan(marks, paths, p)
    if not result:
        return None
    grid, clip, (x, y) = result
    if dotted:
        grid = replace(grid,
                       x_labels={n: s.replace("/", ".") for n, s in grid.x_labels.items()},
                       y_labels={n: s.replace("/", ".") for n, s in grid.y_labels.items()})
    xs, ys = list(x.values()), list(y.values())
    if grid.rotation_deg == 90:
        xs, ys = ys, xs
    net = (min(xs), min(ys), max(xs), max(ys))
    # Окно для поиска штриховки. Периметр плиты им не обрезается.
    win = (
        max(rect.x0, net[0] - 28),
        max(rect.y0, net[1] - 28),
        min(rect.x1, net[2] + 28),
        min(rect.y1, net[3] + 28),
    )
    return Plan(replace(grid, x_by_num=x, y_by_let=y), clip, net, win)


def prepare(
    doc: pymupdf.Document, pages: Sequence[int], params: Params, scales: Mapping[int, Path]
) -> dict[int, Plan | None]:
    plans: dict[int, Plan | None] = {}
    votes: dict[tuple[int, int, str | None, bool], dict[int, HatchStyle | None]] = defaultdict(dict)
    for n in pages:
        page = doc[n - 1]
        if not is_line_plan(page):
            continue
        plans[n] = None
        try:
            plan = locate(page, params)
            if not plan:
                continue
            plans[n] = plan
            scale = load_scale(scales.get(n), params)
            if scale.confirmed:
                dotted = any("." in name for name in plan.axes.x_labels.values())
                key = (page.rotation, plan.axes.rotation_deg, plan.axes.building_suffix, dotted)
                ctx = Ctx(
                    page, params, page_cache.drawings(page), plan.window, scale.mm_per_pt, None
                )
                votes[key][n] = leading_style(ctx)
        except (ArithmeticError, LookupError, RuntimeError, ValueError, ShapelyError):
            plans[n] = None
    for family in votes.values():
        for n in family:
            style, refs = family_style(family, n)
            candidate = plans[n]
            if candidate:
                plans[n] = replace(candidate, style=style, peers=tuple(refs))
    return plans


# Соседний корпус подложен светло-серым 0,75. Свои линии — до 0,31, изредка 0,4–0,67.
# Серым бывает и сторона своей шахты, поэтому подложка отделяется только для внешнего контура.
_UNDERLAY_GRAY = 0.7
# Доля контура, которую может замкнуть подложка: на верном контуре 0,02, на захвате соседа 0,7.
_UNDERLAY_SHARE = 0.05
# Самый длинный участок подложки подряд: на верном контуре 5,76 м.
_UNDERLAY_MAX_MM = 6000.0


def strokes_of(ctx: Ctx, *, underlay: bool | None = None) -> list[Stroke]:
    """Сплошные линии листа: все, без подложки (False) или только подложка (True)."""
    result: list[Stroke] = []
    for path in ctx.drawings:
        if path["type"] != "s" or path.get("dashes") != "[] 0":
            continue
        gray = min(path.get("color") or (0.0,)) > _UNDERLAY_GRAY
        if underlay is not None and gray != underlay:
            continue
        for item in path["items"]:
            if item[0] == "l":
                pts = item[1:3]
            elif item[0] == "qu":
                q = item[1]
                pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
            elif item[0] == "re":
                r = item[1]
                pts = [r.tl, r.tr, r.br, r.bl, r.tl]
            else:
                continue
            for a, b in pairwise(pts):
                if a != b:
                    result.append(((a.x, a.y), (b.x, b.y), round(path["width"], 2)))
    return result


# Точность узлов сетки, pt: контур обязан совпасть хотя бы при трёх значениях.
_STEPS = (0.12, 0.24, 0.36, 0.48)
# Плита к окну осей: подземные листы с выпуском за оси до 1,19, остальные до 1,04, рамка от 2,25.
_MAX_WINDOW_SHARE = 1.2
# Просвет толстой линии, закрытый средней: на принятых дугах до 132 мм, у неясных краёв от 2 м.
_MAX_GAP_MM = 150.0


def _slab_shape(cover: BaseGeometry, window: Polygon) -> Polygon | None:
    outer = union_all(
        [
            Polygon(g.exterior)
            for g in polygons_of(cover)
            if g.area >= 0.02 * window.area and g.intersection(window).area >= 0.8 * g.area
        ]
    )
    if (
        isinstance(outer, Polygon)
        and outer.is_valid
        and 0.45 <= outer.area / window.area <= _MAX_WINDOW_SHARE
    ):
        return outer
    return None


def _outline(lines: list[LineString], window: Polygon, step: float) -> Polygon | None:
    return _slab_shape(union_all(list(polygonize(union_all(lines, grid_size=step)))), window)


def _agreed(runs: Sequence[Polygon | None], walls: BaseGeometry) -> Polygon | None:
    """Контур, повторившийся при трёх точностях узлов и накрывший вертикали."""
    found = [g for g in runs if g is not None]

    def support(g: Polygon) -> int:
        return sum(g.symmetric_difference(h).area < 0.005 * g.area for h in found)

    best = max(found, key=support, default=None)
    if best is None or support(best) < 3 or best.intersection(walls).area < 0.95 * walls.area:
        return None
    return best


def stable_outline(
    strokes: list[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
    *,
    round_pens: bool,
    medium: Sequence[tuple[LineString, float]] = (),
    max_gap: float = 0.0,
) -> tuple[Polygon | None, bool]:
    """Замкнутая опора на линиях текущего листа, устойчивая к точности узлов.

    medium — сплошные линии среднего пера. Они лишь закрывают просветы толстой линии до max_gap.
    """
    if not strokes or walls.is_empty:
        return None, False
    lines = [g for g, _ in strokes]
    runs = [g for step in _STEPS if (g := _outline(lines, window, step)) is not None]
    if best := _agreed(runs, walls):
        return best, False
    if not round_pens:
        return None, False
    # Круглые перья соприкасаются, хотя осевые линии не сошлись: округление узлов разводит концы.
    links = round_contacts(strokes, 0.5)
    if best := _agreed([_outline([*lines, *links], window, step) for step in _STEPS], walls):
        return best, True
    if (contact := _contact_outline(lines, links, runs, window, walls)) is not None:
        return contact, True
    if not medium or max_gap <= 0:
        return None, False
    # Дуги толстым пером идут обрывками, под ними сплошная средняя линия.
    mixed = [*strokes, *medium]
    net = [g for g, _ in mixed] + round_contacts(mixed, 0.5)
    ink = union_all(lines).buffer(1)
    peeled = [_slab_shape(peel_outline(net, ink, step), window) for step in _STEPS]
    best = _agreed(peeled, walls)
    return (best, True) if best and longest_gap(best, ink) <= max_gap else (None, False)


def unconfirmed_outline(
    strokes: list[tuple[LineString, float]],
    medium: Sequence[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
) -> tuple[Polygon, list[Polygon]] | None:
    """Край плиты, замкнутый лишь средней линией, и его участки без толстой. Только для показа.

    Требования к контуру те же, что у плиты: контур, отрезавший часть вертикалей (граница уровней
    вместо края), не показывается — его просветы на пропущенное крыло не укажут.
    """
    if not strokes or not medium or walls.is_empty:
        return None
    mixed = [*strokes, *medium]
    net = [g for g, _ in mixed] + round_contacts(mixed, 0.5)
    ink = union_all([g for g, _ in strokes]).buffer(1)
    peeled = [_slab_shape(peel_outline(net, ink, step), window) for step in _STEPS]
    outer = _agreed(peeled, walls)
    if outer is None:
        return None
    # Стык толстых линий короче пера просветом не считается.
    gaps = [g for g in parts_of(outer.exterior.difference(ink)) if g.length > 1]
    return outer, polygons_of(union_all(gaps).buffer(3)) if gaps else []


def closed_by_underlay(
    lines: list[tuple[LineString, float]],
    underlay: list[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
    *,
    round_pens: bool,
    max_run: float,
) -> tuple[Polygon, list[Polygon]] | None:
    """Контур на своих линиях, где подложка замыкает лишь короткий просвет, и сами участки."""
    if not underlay:
        return None
    outer, _ = stable_outline([*lines, *underlay], window, walls, round_pens=round_pens)
    if outer is None:
        return None
    ink = union_all([g for g, _ in lines]).buffer(1)
    foreign = outer.exterior.difference(ink)
    if (
        foreign.length > _UNDERLAY_SHARE * outer.exterior.length
        or longest_gap(outer, ink) > max_run
    ):
        return None
    return outer, polygons_of(foreign.buffer(1))


def _contact_outline(
    lines: list[LineString],
    links: list[LineString],
    runs: list[Polygon],
    window: Polygon,
    walls: BaseGeometry,
) -> Polygon | None:
    """Только физически соприкасающиеся круглые перья, часть вертикалей может стоять снаружи."""
    if not runs:
        return None
    # Сравниваем и площадь, и локальное отклонение границы при разных допусках.
    best = max(
        runs, key=lambda g: sum(g.symmetric_difference(h).area < 0.005 * g.area for h in runs)
    )
    candidate = None
    for gap in (0.12, 0.24, 0.36, 0.5):
        joined = lines + [g for g in links if g.length <= gap]
        outline = _outline(joined, window, 1e-6)
        if (
            outline is None
            or outline.symmetric_difference(best).area >= 0.005 * best.area
            or outline.boundary.hausdorff_distance(best.boundary) >= 2
            or outline.intersection(walls).area < 0.85 * walls.area
        ):
            return None
        if candidate is None:
            candidate = outline
    return candidate


def _sheet(page: pymupdf.Page) -> Window:
    rect = page.rect * page.derotation_matrix
    return rect.x0, rect.y0, rect.x1, rect.y1


# Дальше этого от крайних осей стоят узлы и разрезы, на проверку они не нужны. Замер на восьми
# томах: свои колонны до 3,6 м, самый близкий чужой контур с 3,8 м.
_REVIEW_FIELD_MM = 3700.0


def _settle(layers: Layers, outer: Polygon | None, net: Polygon, k: float) -> int:
    """Контуры, не связанные с сеткой осей: в плите — вертикаль, рядом — на проверку.

    Пересекающий край плиты контур остаётся на проверке при любом удалении от осей.
    Возвращает число контуров, оставшихся за полем плана: это узлы, разрезы и легенда.
    """
    review: list[Fragment] = []
    far = 0
    for item in layers.review:
        inside = outer.intersection(item.shape).area if outer is not None else 0.0
        own = outer is not None and inside >= 0.95 * item.shape.area
        if own and item.reason == "outside_grid":
            layers.vertical.append(item.shape)
        elif inside > 0 or item.shape.distance(net) * k <= _REVIEW_FIELD_MM:
            review.append(item)
        else:
            far += 1
    layers.review = review
    return far


def _openings(
    ctx: Ctx, strokes: list[Stroke], walls: BaseGeometry, outer: Polygon, k: float
) -> tuple[list[Polygon], list[Polygon], list[Polygon]]:
    """Отверстия плиты по знаку, возможные приямки и знаки без подтверждения."""
    unsure: list[Polygon] = []
    marks: list[Polygon] = []
    for m in shaft_marks(strokes, walls, k, unframed=unsure):
        proven = (
            outer.contains_properly(m.shape)
            and (m.framed or m.wall_share >= 0.6)
            and m.overlap < 0.01
        )
        (marks if proven else unsure).append(m.shape)
    leads = label_leads(
        level_labels(words(ctx.page), re.compile(ctx.p.text("label_t_regex"))), strokes
    )
    pits = [shape for shape in marks if is_pit(shape, leads)]
    holes = [shape for shape in marks if shape not in pits]
    ctx.log["pits"] = len(pits)
    # Почти все ячейки листа — приямки: это фундаментная плита, сквозных отверстий в ней не ждём.
    if 2 * len(holes) < len(marks):
        holes, pits = [], marks
    # Знак в плите без выреза и приямка: место показать. Повтор уже показанного не нужен.
    shown = union_all([*holes, *pits])
    left: list[Polygon] = []
    for shape in sorted(unsure, key=lambda g: (-g.area, g.bounds)):
        if (
            outer.intersection(shape).area >= 0.5 * shape.area
            and shown.intersection(shape).area < 0.9 * shape.area
        ):
            left.append(shape)
            shown = shown.union(shape)
    return holes, pits, left


def extract(ctx: Ctx, plan: Plan, k: float) -> list[El]:
    style = plan.style
    if not style:
        ctx.log["line_warning"] = "no_hatch_consensus"
        return []
    ctx.p = Params(ctx.p.copy_entries(), ctx.p.sha256, ctx.p.version, style.hints())
    foreign: list[Polygon] = []
    shapes = run_hatch(ctx, _sheet(ctx.page), foreign, style=style.signature)
    profile = MaskProfile()
    ctx.log["style_pages"] = list(plan.peers)
    if (
        not ctx.log.get("hatch_signature_matched_hint")
        or ctx.log.get("hatch_cover_median", 0) < profile.hatch_density
        or ctx.log.get("hatch_selected")
        != {"pen": style.pen, "angle": style.angle, "color": list(style.color)}
    ):
        ctx.log["line_warning"] = "weak_hatch"
        return []
    layers = Layers("hatch")
    window, net, sheet = box(*plan.window), box(*plan.net), box(*_sheet(ctx.page))
    separate(
        layers,
        [],
        [g for c in shapes for g in polygons_of(c.poly)],
        sheet,
        net,
        k,
        profile,
    )
    # Обрезанный краем листа контур неполон.
    cut = [g for g in layers.vertical if g.intersects(sheet.boundary)]
    layers.vertical = [g for g in layers.vertical if not g.intersects(sheet.boundary)]
    layers.review.extend(Fragment("vertical", "edge_cut", g) for g in cut)
    layers.review.extend(
        Fragment("vertical", reason, part)
        for reason, face in ctx.doubtful
        for part in polygons_of(face.intersection(sheet))
    )
    walls = union_all(layers.vertical)
    # Зона плиты той же штриховкой с редким шагом: показать, но вертикалью не считать.
    layers.review.extend(
        Fragment("slab", "sparse_hatch", g)
        for g in polygons_of(union_all(foreign).difference(walls))
        if g.area * k * k >= profile.min_vertical_m2 * 1e6
    )
    strokes = strokes_of(ctx)
    own = strokes_of(ctx, underlay=False)
    lines = [(LineString([a, b]), w) for a, b, w in own if 3 <= w / style.pen <= 6]
    round_pens = all(
        tuple(d.get("lineCap") or ()) == (1, 1, 1)
        for d in ctx.drawings
        if d["type"] == "s" and 3 <= d["width"] / style.pen <= 6
    )
    medium = [(LineString([a, b]), w) for a, b, w in own if 1.9 <= w / style.pen < 3]
    # Полоса без штриховки — не бетон, но начерчена: контур плиты обязан накрыть и её.
    edge = union_all([walls, *(g for reason, g in ctx.doubtful if reason == "unhatched_strip")])
    outer, rescued = stable_outline(
        lines, window, edge, round_pens=round_pens, medium=medium, max_gap=_MAX_GAP_MM / k
    )
    borrowed: list[Polygon] = []
    if outer is None:
        gray = [
            (LineString([a, b]), w)
            for a, b, w in strokes_of(ctx, underlay=True)
            if 3 <= w / style.pen <= 6
        ]
        closed = closed_by_underlay(
            lines, gray, window, edge, round_pens=round_pens, max_run=_UNDERLAY_MAX_MM / k
        )
        if closed is not None:
            outer, borrowed = closed
    ctx.log["hatch_far_contours"] = _settle(layers, outer, net, k)
    result = [El(f"v{i}", "vertical", shape) for i, shape in enumerate(layers.vertical, 1)]
    result.extend(
        El(f"r{i}", "review", f.shape, {"reason": f.reason}) for i, f in enumerate(layers.review, 1)
    )
    walls = union_all(layers.vertical)
    stairs = [g for g in stair_runs(strokes, k) if window.covers(g)]
    for i, run in enumerate(stairs, 1):
        conflict = walls.intersection(run).area > 0.05 * run.area
        result.append(El(f"t{i}", "stairs", run, {"vertical_overlap": conflict}))
    if ctx.log.get("mixed_hatch_step"):
        ctx.log["line_warning"] = "mixed_hatch_step"
    if outer is None:
        ctx.log["line_warning"] = "unstable_perimeter"
        shown = unconfirmed_outline(lines, medium, window, edge) if round_pens else None
        if shown is not None:
            # Плиты в результате нет: полосы вдоль края видны в спорных и в объём не идут.
            rim, gaps = shown
            result.append(
                El("e0", "review", rim.exterior.buffer(1), {"reason": "slab_unconfirmed"})
            )
            result.extend(
                El(f"e{i}", "review", g, {"reason": "slab_edge_gap"}) for i, g in enumerate(gaps, 1)
            )
        return result
    if rescued:
        ctx.log["line_warning"] = "contact_perimeter"
    if borrowed:
        ctx.log["line_warning"] = "underlay_perimeter"
        result.extend(
            El(f"e{i}", "review", g, {"reason": "underlay_edge"}) for i, g in enumerate(borrowed, 1)
        )
    for el in result:
        if el.cls == "vertical" and el.geom.difference(outer).area > 0.05 * el.geom.area:
            el.details["outside"] = True
    marked, pits, unsure = _openings(ctx, strokes, walls, outer, k)
    result.extend(
        El(f"p{i}", "review", shape, {"reason": "pit_or_opening"})
        for i, shape in enumerate(pits, 1)
    )
    # Два знака на одной шахте дают один вырез, иначе число колец не сойдётся и плита пропадёт.
    holes = polygons_of(union_all(marked))
    slab = outer.difference(union_all(holes))
    if isinstance(slab, Polygon) and slab.is_valid and len(slab.interiors) == len(holes):
        # Ниша со знаком у стены стала отверстием плиты: второй раз, спорной, она не нужна.
        cut = union_all(holes)
        result = [
            el
            for el in result
            if el.details.get("reason") != "opening_mark"
            or el.geom.intersection(cut).area < 0.9 * el.geom.area
        ]
        result.append(El("s1", SLAB, slab, {"perimeter": "line_candidate"}))
        result.extend(El(f"h{i}", SLAB_HOLE, h) for i, h in enumerate(holes, 1))
    else:
        # Плиты нет из-за вырезов: это важнее сведений о периметре. Сами вырезы не теряем.
        ctx.log["line_warning"] = "slab_holes_conflict"
        unsure = [*holes, *unsure]
    niches = union_all([el.geom for el in result if el.details.get("reason") == "opening_mark"])
    unsure = [g for g in unsure if niches.intersection(g).area < 0.9 * g.area]
    result.extend(
        El(f"u{i}", "review", shape, {"reason": "opening_unconfirmed"})
        for i, shape in enumerate(unsure, 1)
    )
    return result
