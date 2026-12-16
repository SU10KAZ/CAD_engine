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
from cad_monolith.axis_markers import Bubble, Evidence, Marks, circles, refine, region_marks
from cad_monolith.context import Ctx
from cad_monolith.elements import SLAB, SLAB_HOLE, El
from cad_monolith.geom import polygons_of
from cad_monolith.hatch_family import HatchStyle, family_style, leading_style
from cad_monolith.opening_marks import Stroke, shaft_marks, stair_runs
from cad_monolith.params import Params
from cad_monolith.plan_masks import Layers, MaskProfile, separate
from cad_monolith.prefix_grid import closed_ring, isolate_prefix, polygon_marks, prefix_grid
from cad_monolith.scale import load_scale
from cad_monolith.stroke_contacts import round_contacts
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


def locate(page: pymupdf.Page, p: Params) -> Plan | None:
    paths = page_cache.drawings(page, extended=True)
    rect = page.rect * page.derotation_matrix
    clip = (rect.x0, rect.y0, rect.x1, rect.y1)
    ws = words(page)
    dotted = [] if _SCHEME.search(page_cache.text(page)) else _dot_words(ws)
    marks = _dot_marks(paths, dotted, clip) if dotted else polygon_marks(paths, ws, clip)
    grid = prefix_grid(marks, p)
    if not grid:
        if dotted:
            return None
        single = isolate_prefix(marks, p)
        if not single:
            return None
        grid, marks, clip = single
    matched: set[str] = set()
    tracks: DashTracks = {}
    x, y = snap_axes(grid, paths, p, clip_pt=clip, matched=matched, tracks=tracks)
    refine(grid, Evidence(marks), x, y, p, matched, tracks)
    labels = set(grid.x_labels.values()) | set(grid.y_labels.values())
    if labels != matched or matched != set(marks):
        return None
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


def strokes_of(ctx: Ctx) -> list[Stroke]:
    result: list[Stroke] = []
    for path in ctx.drawings:
        if path["type"] != "s" or path.get("dashes") != "[] 0":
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


def _outline(lines: list[LineString], window: Polygon, step: float) -> Polygon | None:
    faces = union_all(list(polygonize(union_all(lines, grid_size=step))))
    outer = union_all(
        [
            Polygon(g.exterior)
            for g in polygons_of(faces)
            if g.area >= 0.02 * window.area and g.intersection(window).area >= 0.8 * g.area
        ]
    )
    if isinstance(outer, Polygon) and outer.is_valid and 0.45 <= outer.area / window.area <= 1.15:
        return outer
    return None


def stable_outline(
    strokes: list[tuple[LineString, float]],
    window: Polygon,
    walls: BaseGeometry,
    *,
    round_pens: bool,
) -> tuple[Polygon | None, bool]:
    """Замкнутая опора на линиях текущего листа, устойчивая к точности узлов."""
    if not strokes or walls.is_empty:
        return None, False
    lines = [g for g, _ in strokes]
    runs: list[Polygon] = []
    for step in (0.12, 0.24, 0.36, 0.48):
        outer = _outline(lines, window, step)
        if outer is not None:
            runs.append(outer)
    if not runs:
        return None, False

    def support(g: Polygon) -> int:
        return sum(g.symmetric_difference(h).area < 0.005 * g.area for h in runs)

    best = max(runs, key=support)
    if support(best) >= 3 and best.intersection(walls).area >= 0.95 * walls.area:
        return best, False
    if not round_pens:
        return None, False
    # Запасной вариант: только физически соприкасающиеся круглые перья.
    # Сравниваем и площадь, и локальное отклонение границы при разных допусках.
    links = round_contacts(strokes, 0.5)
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
            return None, False
        if candidate is None:
            candidate = outline
    return candidate, True


def extract(ctx: Ctx, plan: Plan, k: float) -> list[El]:
    style = plan.style
    if not style:
        ctx.log["line_warning"] = "no_hatch_consensus"
        return []
    ctx.p = Params(ctx.p.copy_entries(), ctx.p.sha256, ctx.p.version, style.hints())
    shapes = run_hatch(ctx)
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
    window = box(*plan.window)
    separate(
        layers,
        [],
        [g for c in shapes for g in polygons_of(c.poly)],
        window,
        box(*plan.net),
        k,
        profile,
    )
    result = [El(f"v{i}", "vertical", shape) for i, shape in enumerate(layers.vertical, 1)]
    result.extend(
        El(f"r{i}", "review", f.shape, {"reason": f.reason}) for i, f in enumerate(layers.review, 1)
    )
    walls = union_all(layers.vertical)
    strokes = strokes_of(ctx)
    stairs = [g for g in stair_runs(strokes, k) if window.covers(g)]
    for i, run in enumerate(stairs, 1):
        conflict = walls.intersection(run).area > 0.05 * run.area
        result.append(El(f"t{i}", "stairs", run, {"vertical_overlap": conflict}))
    lines = [(LineString([a, b]), w) for a, b, w in strokes if 3 <= w / style.pen <= 6]
    round_pens = all(
        tuple(d.get("lineCap") or ()) == (1, 1, 1)
        for d in ctx.drawings
        if d["type"] == "s" and 3 <= d["width"] / style.pen <= 6
    )
    outer, rescued = stable_outline(lines, window, walls, round_pens=round_pens)
    if outer is None:
        ctx.log["line_warning"] = "unstable_perimeter"
        return result
    if rescued:
        ctx.log["line_warning"] = "contact_perimeter"
    for el in result:
        if el.cls == "vertical" and el.geom.difference(outer).area > 0.05 * el.geom.area:
            el.details["outside"] = True
    holes = [
        m.shape
        for m in shaft_marks(strokes, walls, k)
        if outer.contains_properly(m.shape) and m.wall_share >= 0.6 and m.overlap < 0.01
    ]
    slab = outer.difference(union_all(holes))
    if isinstance(slab, Polygon) and slab.is_valid and len(slab.interiors) == len(holes):
        result.append(El("s1", SLAB, slab, {"perimeter": "line_candidate"}))
        result.extend(El(f"h{i}", SLAB_HOLE, h) for i, h in enumerate(holes, 1))
    return result
