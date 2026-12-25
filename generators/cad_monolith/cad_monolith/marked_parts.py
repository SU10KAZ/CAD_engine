"""Капители и балки вида плиты по маркам: сечение — из ведомости элементов того же тома.

Марку объясняет сам лист («Кп1 - капитель …»), размеры даёт ведомость, а рамка на плане обязана
их повторить: расхождение рамки с ведомостью — отказ. h — полная высота вместе с плитой.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pymupdf
from shapely import union_all
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from cad_monolith import page_cache, schedule
from cad_monolith.beam_strips import BESIDE_PT, Lines, strip_beside
from cad_monolith.capitals import Capital, extra_volume_m3
from cad_monolith.marked_frames import Frames
from cad_monolith.plan_beams import Beam, BeamNote, joined, overlaps
from cad_monolith.plate_zones import Plate
from cad_monolith.sheet_marks import PointXY, Seg

# Доля рамки внутри плиты: сторона по краю плиты выходит на толщину линии.
_ON_SLAB = 0.97


# Наложенное сечение режет заливку плиты полосой до 0,8 м.
_BAND_MM = 900.0


@dataclass(frozen=True)
class Mark:
    text: str
    box: Polygon
    along: PointXY
    sections: tuple[schedule.Section, ...]


@dataclass
class Marked:
    capitals: list[Capital] = field(default_factory=list)
    columns: list[Polygon] = field(default_factory=list)
    missed: list[dict[str, Any]] = field(default_factory=list)


def marks(
    doc: pymupdf.Document, page: pymupdf.Page, allowed: BaseGeometry, kind: str
) -> list[Mark]:
    """Марки вида kind на плане: вид называет легенда листа или сама ведомость, сечение — она же."""
    rows = [r for r in schedule.rows(page_cache.blocks(page)) if allowed.contains(r.box.centroid)]
    found = [(r, m[1]) for r in rows if (m := schedule.MARK.fullmatch(r.text))]
    if not found:
        return []
    known = schedule.read(doc)
    kinds: dict[str, set[str]] = defaultdict(set)
    for text, sections in known.items():
        if m := schedule.MARK.fullmatch(text):
            kinds[m[1]] |= {s.kind for s in sections}
    # Буквы, которыми в ведомости названо и другое, вид марки не доказывают.
    letters = {name for name, value in kinds.items() if value == {kind}}
    letters |= {name for name, value in schedule.legend(page).items() if value == kind}
    return [
        Mark(
            row.text,
            row.box,
            row.along,
            tuple(s for s in known.get(row.text, ()) if s.kind == kind),
        )
        for row, name in found
        if name in letters
    ]


def _missed(mark: Mark, reason: str) -> dict[str, Any]:
    return {
        "mark": mark.text,
        "reason": reason,
        "label_pt": [round(v, 1) for v in mark.box.bounds],
    }


def _columns(doc: pymupdf.Document, k: float) -> list[tuple[float, float]]:
    """Сечения колонн тома в pt плана, в обоих положениях."""
    known = {
        s.sizes for own in schedule.read(doc).values() for s in own if s.kind == schedule.COLUMN
    }
    return sorted({(a / k, b / k) for size in known for a, b in (size, size[::-1])})


def capitals(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    allowed: BaseGeometry,
    segs: Sequence[Seg],
    plate: Plate,
    k: float,
) -> Marked:
    """Капители по маркам. Без рамки нужного размера марка остаётся в перечне missed."""
    result = Marked()
    found = marks(doc, page, allowed, schedule.CAPITAL)
    if not found:
        return result
    frames = Frames([s for s in segs if s.gray <= 0.7])
    columns = _columns(doc, k)
    taken: BaseGeometry = Polygon()
    for mark in found:
        if not mark.sections:
            result.missed.append(_missed(mark, "not_in_schedule"))
            continue
        fits = []
        for s in mark.sections:
            a, b, _ = s.sizes
            shape = frames.find(mark.box, [(a / k, b / k), (b / k, a / k)], columns)
            if shape:
                fits.append((s, *shape))
        if len(fits) != 1:
            result.missed.append(_missed(mark, "ambiguous_size" if fits else "frame_not_found"))
            continue
        section, shape_, below = fits[0]
        if shape_.intersection(taken).area > 1:
            result.missed.append(_missed(mark, "frame_taken"))
            continue
        if shape_.intersection(plate.shape).area < _ON_SLAB * shape_.area:
            result.missed.append(_missed(mark, "outside_slab"))
            continue
        taken = taken.union(shape_)
        result.columns.extend(below)
        result.capitals.append(_capital(mark, section, shape_, below, plate, k))
    return result


def _capital(
    mark: Mark,
    section: schedule.Section,
    shape: Polygon,
    columns: Iterable[Polygon],
    plate: Plate,
    k: float,
) -> Capital:
    a, b, h = section.sizes
    unit = k * k / 1e6
    under = [p for p in plate.under(shape) if p.shape.area > 0.02 * shape.area]
    slab = under[0].mm if len(under) == 1 else None
    supports = union_all(list(columns))
    # Без колонны под капителью вычитать нечего: её площадь на листе не прочитана.
    occupied = None if supports.is_empty else supports.area * unit
    area = shape.area * unit
    x0, y0, x1, y1 = shape.bounds
    flat = shape.equals_exact(box(x0, y0, x1, y1), 0.1) or shape.area > 0.99 * (x1 - x0) * (y1 - y0)
    along_x = abs((x1 - x0) * k - a) <= abs((x1 - x0) * k - b)
    return Capital(
        shape,
        h,
        mark.box.bounds,
        (),
        True,
        sides_mm=((x1 - x0) * k, (y1 - y0) * k) if flat else None,
        dims_mm=((a, b) if along_x else (b, a)) if flat else (a, b),
        area_m2=area,
        vertical_m2=occupied,
        slab_mm=slab,
        extra_m3=extra_volume_m3(h, slab, area, occupied),
        mark=mark.text,
        schedule_page=section.page,
    )


def sealed(plate: Plate, k: float) -> Plate:
    """Плита без разрезов от наложенных сечений: под ними она продолжается."""
    half = _BAND_MM / k / 2

    def whole(shape: BaseGeometry) -> BaseGeometry:
        closed = shape.buffer(half, join_style="mitre").buffer(-half, join_style="mitre")
        return closed.union(shape)

    others = tuple(replace(p, shape=whole(p.shape)) for p in plate.others)
    return replace(plate, shape=whole(plate.shape), others=others)


def _disputed(beam: Beam) -> Beam:
    return replace(beam, height_mm=None, reason="labels_conflict")


def _beside(beam: Beam, mark: Mark) -> bool:
    """Марка стоит вдоль полосы балки, вплотную к ней."""
    ux, uy = beam.note.along
    turn = abs(ux * mark.along[1] - uy * mark.along[0])
    return turn < 0.1 and beam.shape.distance(mark.box) <= BESIDE_PT


def beams(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    allowed: BaseGeometry,
    segs: Sequence[Seg],
    k: float,
    solid: BaseGeometry | None = None,
) -> tuple[list[Beam], list[Polygon], list[dict[str, Any]]]:
    """Балки по маркам (полоса ширины из ведомости рядом с маркой), колонны под ними, отказы.

    solid — стены и колонны листа; без них колонны под балками ищутся по рамкам.
    """
    found = marks(doc, page, allowed, schedule.BEAM)
    if not found:
        return [], [], []
    lines = Lines.joined([s for s in segs if s.gray <= 0.7])
    result: list[Beam] = []
    missed: list[dict[str, Any]] = []
    for mark in found:
        if not mark.sections:
            missed.append(_missed(mark, "not_in_schedule"))
            continue
        fits = [
            (s, strip)
            for s in mark.sections
            if (
                strip := strip_beside(
                    lines, mark.box, mark.along, s.sizes[0] / k, solid or Polygon()
                )
            )
        ]
        if len(fits) != 1:
            missed.append(_missed(mark, "ambiguous_size" if fits else "no_faces"))
            continue
        section, strip = fits[0]
        width, height = section.sizes
        twin = next((i for i, b in enumerate(result) if overlaps(b.shape, strip.shape)), None)
        if twin is not None:
            if (result[twin].width_mm, result[twin].height_mm) != (width, height):
                result[twin] = _disputed(result[twin])
            continue
        note = BeamNote(mark.text, (width, width), height, mark.box, mark.along)
        result.append(
            Beam(
                strip.shape,
                width,
                height,
                strip.length * k,
                strip.ends,
                strip.seen,
                note,
                strip.tips,
                schedule_page=section.page,
            )
        )
    # Марка без сечения у чужой полосы: где кончается одна балка и начинается другая, неизвестно.
    unknown = [m for m in found if not m.sections]
    result = [_disputed(b) if any(_beside(b, m) for m in unknown) else b for b in result]
    ready = joined(result, k)
    sizes = _columns(doc, k) if solid is None else []
    frames = Frames(segs)
    supports = [g for b in ready for g in frames.crossing(b.shape, sizes)] if sizes else []
    return ready, supports, missed


def summary(found: Marked) -> dict[str, Any]:
    volumes = [c.extra_m3 for c in found.capitals if c.extra_m3 is not None]
    return {
        "count": len(found.capitals),
        "volume_below_slab_m3": round(sum(volumes), 3) if volumes else None,
        "with_volume": len(volumes),
        "by_mark": dict(sorted(Counter(c.mark for c in found.capitals if c.mark).items())),
        "marks_without_frame": found.missed,
    }
