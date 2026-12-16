"""Контроль вертикалей по штриховке образца при повреждённой светлой подложке."""

from collections import defaultdict
from dataclasses import dataclass

import pymupdf
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union

from cad_monolith import page_cache
from cad_monolith.axes import Window
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Probe


@dataclass(frozen=True)
class HatchMatch:
    sample: Window
    sample_gray: int
    color_sample_gray: int
    plan_gray: int
    slope: int
    pen_pt: float
    segments: int
    sample_density: float
    component_densities: list[float]


def match_hatch(
    page: pymupdf.Page,
    win: Window,
    probe: Probe,
    samples: list[tuple[int, Window]],
    min_area_pt2: float,
) -> HatchMatch:
    """Одно семейство штрихов должно подтверждать все крупные тёмные заливки и наоборот."""
    if not samples or len(samples) > 8 or probe.unsupported != probe.invalid_light_fills:
        raise ValueError("unsupported_graphics")
    region = box(*win)
    frames = [box(*bounds) for _, bounds in samples]
    if any(f.intersects(region) for f in frames):
        raise ValueError("ambiguous_legend")
    grouped: dict[int, list[Polygon]] = defaultdict(list)
    for paint in probe.paints:
        if paint.gray < 230:
            grouped[paint.gray].extend(polygons_of(paint.shape))
    candidates = {key: polygons_of(unary_union(parts)) for key, parts in grouped.items()}
    large = {key for key, parts in candidates.items() if any(p.area >= min_area_pt2 for p in parts)}
    if len(large) != 1:
        raise ValueError("ambiguous_legend")
    (gray,) = large
    parts = candidates[gray]
    if not parts or len(parts) > 256 or any(p.area < min_area_pt2 for p in parts):
        raise ValueError("weak_hatch")
    matches = [(ref, i) for i, (ref, _) in enumerate(samples) if abs(ref - gray) <= 12]
    if len(matches) != 1:
        raise ValueError("ambiguous_legend")
    color_ref, _ = matches[0]
    groups: dict[tuple[int, float], list[LineString]] = defaultdict(list)
    for path in page_cache.drawings(page):
        if (
            path["type"] != "s"
            or not path["color"]
            or max(path["color"]) > 0.25
            or path["stroke_opacity"] != 1
            or not 0 < path["width"] <= 1
            or path["dashes"] != "[] 0"
        ):
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = item[1:3]
            dx, dy = b.x - a.x, b.y - a.y
            if abs(dx) < 0.05 or abs(abs(dx) - abs(dy)) > 0.04:
                continue
            group = groups[1 if dx * dy > 0 else -1, round(path["width"], 3)]
            group.append(LineString((a, b)))
            if len(group) > 30000:
                raise ValueError("weak_hatch")
    if len(groups) > 32:
        raise ValueError("ambiguous_legend")
    results: list[HatchMatch] = []
    for (slope, width), lines in groups.items():
        if len(lines) < 48:
            continue
        hatches = MultiLineString(lines)
        # Оттенок и штриховка могут указывать на разные марки бетона.
        # Оба образца обязаны обозначать вертикали; марку бетона не выводим.
        densities_by_sample = [hatches.intersection(f).length / f.area for f in frames]
        indices = [i for i, value in enumerate(densities_by_sample) if value > 0.05]
        if len(indices) != 1 or densities_by_sample[indices[0]] < 0.1:
            continue
        index = indices[0]
        sample = frames[index]
        density = densities_by_sample[index]
        local = hatches.intersection(region)
        if local.is_empty or local.length < sample.area * density:
            continue
        if not unary_union(parts).buffer(0.1).covers(local):
            continue
        densities = [local.intersection(p).length / p.area for p in parts]
        if any(abs(v / density - 1) > 0.05 for v in densities):
            continue
        count = sum(region.contains(Point(line.coords[0])) for line in lines)
        if count >= 32:
            results.append(
                HatchMatch(
                    samples[index][1],
                    samples[index][0],
                    color_ref,
                    gray,
                    slope,
                    width,
                    count,
                    density,
                    densities,
                )
            )
    if len(results) != 1:
        raise ValueError("weak_hatch")
    return results[0]
