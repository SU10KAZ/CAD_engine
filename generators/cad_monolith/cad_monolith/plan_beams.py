"""Балки линейного плана: подпись «Балка bxh(h)» → выноска → две грани с шагом b → опоры.

Балку доказывает подпись: пунктир под плитой рисует и стены, и колонны нижнего этажа. Сечение —
только из подписи. Пролёт той же балки за колонной показан, но его высота остаётся неизвестной.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from shapely import union_all
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.beam_strips import LOST_PT, STEP_PT, STRONG, Lines, pair_at, strip_at, strip_from
from cad_monolith.geom import polygons_of
from cad_monolith.plate_zones import Plate
from cad_monolith.sheet_marks import PointXY, Row, Seg

_NUMBER = r"\d{3,4}(?:\s*(?:\.\.\.|…|-|–)\s*\d{3,4})?"
_SIZE = re.compile(rf"(?<![\d.,xхX×h])({_NUMBER})\s*[xхX×]\s*({_NUMBER})\s*\(\s*h\s*\)")
_WORD = re.compile(r"\bбалк", re.I)
# Слово «Балка» и сечение стоят по разные стороны полки: просвет строк до 14 pt.
_ROW_PT = 14.0
# Остаток балки после вычета пересечений мельче — не отдельный участок.
_MIN_PART = 0.03
# Уровень плиты держит верх всей балки с этой доли её площади: на СТ и К4 поперечная стена или
# ступень занимает 4–8 % и верх пролёта не меняет. Меньший уровень учтён только в своём куске.
_LEVEL = 0.1
# Опора внутри ряда пролётов: колонна или пилон, а не стена вдоль балки.
_MAX_SUPPORT_MM = 3000.0
# Подпись дальше от плана относится к разрезу или узлу того же листа.
_NEAR_PT = 200.0


@dataclass(frozen=True)
class BeamNote:
    text: str
    widths: tuple[int, int]
    height: int | None
    box: Polygon
    along: PointXY


@dataclass(frozen=True)
class Beam:
    shape: Polygon
    width_mm: int
    height_mm: int | None
    length_mm: float
    ends: tuple[str, str]
    seen: float
    note: BeamNote
    tips: tuple[PointXY, PointXY]
    # Пролёт за опорой без своей подписи: высота соседнего пролёта — только подсказка.
    hint_mm: int | None = None
    reason: str | None = None
    # Сечение по марке: страница ведомости элементов.
    schedule_page: int | None = None

    @property
    def source(self) -> str | None:
        """Откуда взята высота балки; у пролёта без своей подписи её нет."""
        if self.schedule_page is not None:
            return "schedule"
        return None if self.reason == "no_own_label" else "own_label"


def _span(text: str) -> tuple[int, int]:
    found = [int(v) for v in re.findall(r"\d{3,4}", text)]
    return min(found), max(found)


def beam_notes(rows: Sequence[Row]) -> list[BeamNote]:
    """Подписи сечений рядом со словом «Балка». Составное или переменное сечение — без высоты."""
    words = [r for r in rows if _WORD.search(r.text)]
    result: list[BeamNote] = []
    for row in rows:
        sizes = list(_SIZE.finditer(row.text))
        if not sizes:
            continue
        near = [w for w in words if w.box.distance(row.box) < _ROW_PT and _same(w, row)]
        if not near:
            continue
        title = min(near, key=lambda w: w.box.distance(row.box))
        cover = union_all([row.box, title.box]).envelope
        if not isinstance(cover, Polygon):
            continue
        heights = [_span(m[2]) for m in sizes]
        # «700х500(h), 800х500(h)» — два сечения с одной высотой, «…-…» — уступ.
        single = len(set(heights)) == 1 and heights[0][0] == heights[0][1]
        stepped = len(sizes) > 1 and "," not in row.text
        spans = [_span(m[1]) for m in sizes]
        result.append(
            BeamNote(
                row.text,
                (min(a for a, _ in spans), max(b for _, b in spans)),
                heights[0][0] if single and not stepped else None,
                cover,
                row.along,
            )
        )
    return result


def _same(a: Row, b: Row) -> bool:
    return abs(a.along[0] * b.along[0] + a.along[1] * b.along[1]) > 0.98


def find(
    rows: Sequence[Row], segs: Sequence[Seg], walls: BaseGeometry, field: BaseGeometry, k: float
) -> tuple[list[Beam], list[tuple[BeamNote, str]]]:
    """Балки листа и подписи, для которых балка на плане не нашлась (с причиной)."""
    own = [s for s in segs if s.gray <= 0.7]
    lines = Lines.joined(own)
    beams: list[Beam] = []
    outlets: list[tuple[int, PointXY, PointXY, float]] = []
    missed: list[tuple[BeamNote, str]] = []
    for note in beam_notes(rows):
        if note.box.distance(field) > _NEAR_PT:
            missed.append((note, "outside_plan"))
            continue
        tips = [p for p in lines.tips(note.box, note.along) if field.contains(Point(p))]
        if not tips:
            missed.append((note, "no_leader"))
            continue
        shown = False
        for tip in tips:
            low, high = note.widths
            strip = strip_at(lines, tip, (low / k, high / k), walls)
            if strip is None:
                continue
            shown = True
            twin = next((i for i, b in enumerate(beams) if overlaps(b.shape, strip.shape)), None)
            if twin is not None:
                if beams[twin].height_mm != note.height:
                    beams[twin] = replace(beams[twin], height_mm=None, reason="labels_conflict")
                continue
            beams.append(
                Beam(
                    strip.shape,
                    _width(strip.wide * k, note),
                    note.height,
                    strip.length * k,
                    strip.ends,
                    strip.seen,
                    note,
                    strip.tips,
                    reason=None if note.height is not None else "composite_section",
                )
            )
            outlets += [
                (len(beams) - 1, at, way, strip.wide)
                for end, (at, way) in zip(strip.ends, strip.outlets, strict=True)
                if end == "support"
            ]
        if not shown:
            missed.append((note, "no_faces"))
    _continue(lines, beams, outlets, walls, k)
    return joined(beams, k), missed


def overlaps(a: Polygon, b: Polygon) -> bool:
    return a.intersection(b).area > 0.5 * min(a.area, b.area)


def _width(measured: float, note: BeamNote) -> int:
    """Ширина из подписи; у переменной — снятая с плана в её пределах."""
    low, high = note.widths
    return low if low == high else round(min(max(measured, low), high) / 10) * 10


def _continue(
    lines: Lines,
    beams: list[Beam],
    outlets: Iterable[tuple[int, PointXY, PointXY, float]],
    walls: BaseGeometry,
    k: float,
) -> None:
    """Пролёты за колонной: те же две грани без своей подписи."""
    queue = list(outlets)
    while queue:
        source, at, way, wide = queue.pop(0)
        first = beams[source]
        low, high = first.note.widths
        widths = (low / k, high / k) if low < high else (wide, wide)
        inside = 0.0
        point = at
        while walls.contains(Point(point)) and inside * k <= _MAX_SUPPORT_MM:
            inside += STEP_PT
            point = (at[0] + way[0] * inside, at[1] + way[1] * inside)
        if inside * k > _MAX_SUPPORT_MM:
            continue
        found = None
        for extra in (1, 2, 3, 4):
            centre = (point[0] + way[0] * extra * STEP_PT, point[1] + way[1] * extra * STEP_PT)
            pair = pair_at(lines.faces(centre, way, widths[1]), widths, centred=False)
            if (
                pair
                and min(pair[0].pen, pair[1].pen) >= STRONG
                and not walls.contains(Point(centre))
            ):
                shift = (pair[0].offset + pair[1].offset) / 2
                # За колонной ось сдвигается: дуга, наклонный край, ширина «200...400».
                if abs(shift) <= max(0.3 * widths[1], (widths[1] - widths[0]) / 2) + 0.5:
                    found = (centre[0] - way[1] * shift, centre[1] + way[0] * shift)
                    wide = pair[1].offset - pair[0].offset if widths[0] < widths[1] else wide
                    break
        strip = found and strip_from(lines, found, way, wide, widths, walls)
        if not strip or any(overlaps(b.shape, strip.shape) for b in beams):
            continue
        beams.append(
            Beam(
                strip.shape,
                first.width_mm,
                None,
                strip.length * k,
                strip.ends,
                strip.seen,
                first.note,
                strip.tips,
                hint_mm=first.height_mm if first.height_mm is not None else first.hint_mm,
                reason="no_own_label",
            )
        )
        queue += [
            (len(beams) - 1, point_, way_, wide)
            for end, (point_, way_) in zip(strip.ends, strip.outlets, strict=True)
            if end == "support"
        ]


def joined(beams: Sequence[Beam], k: float) -> list[Beam]:
    """Конец без опоры, упёршийся в другую балку, опёрт на неё; на углу — не дальше ширины."""
    result: list[Beam] = []
    for i, beam in enumerate(beams):
        others = [b.shape for j, b in enumerate(beams) if j != i]
        ends = list(beam.ends)
        reach = max(LOST_PT / 2, beam.width_mm / k)
        for n, tip in enumerate(beam.tips):
            if ends[n] != "support" and any(g.distance(Point(tip)) <= reach for g in others):
                ends[n] = "beam"
        result.append(replace(beam, ends=(ends[0], ends[1])))
    return result


def volume(
    beam: Beam, body: BaseGeometry, plate: Plate, k: float
) -> tuple[float | None, str | None, dict[str, Any]]:
    """Объём ниже плиты: площадь балки вне опор на (h − толщина плиты в этом месте)."""
    if beam.height_mm is None:
        return None, beam.reason or "no_height", {}
    if "open" in beam.ends:
        return None, "open_end", {}
    if plate.shape.is_empty:
        return None, "no_slab", {}
    parts = [p for p in plate.under(body) if p.shape.area > 0.02 * body.area]
    if any(p.mm is None for p in parts):
        return None, "slab_thickness_unknown", {}
    on_slab = [p for p in parts if p.mm]
    if not on_slab:
        return None, "outside_slab", {}
    # Опора внутри балки верх её кусков не меняет: заметный уровень плиты общий для всех.
    whole = [p for p in plate.under(beam.shape) if p.shape.area > _LEVEL * beam.shape.area]
    tops = {p.top for p in [*on_slab, *whole] if p.mm}
    if len(tops) > 1 and None in tops:
        return None, "slab_top_unknown", {}
    known = [t for t in tops if t is not None]
    high = max(known, default=0.0)
    total = 0.0
    for p in parts:
        top = p.top if p.top is not None else high
        drop = (high - top) * 1000 if p.mm else 0.0
        total += p.shape.area * max(0.0, beam.height_mm - drop - (p.mm or 0))
    if total <= 0:
        # Плита ниже балки или толще неё: подпись и отметки листа не сходятся.
        return None, "not_below_slab", {}
    return (
        round(total * k * k / 1e9, 3),
        None,
        {"slab_t_mm": sorted({p.mm for p in on_slab if p.mm})},
    )


def elements(
    beams: Sequence[Beam], plate: Plate, k: float, supports: BaseGeometry | None = None
) -> list[tuple[Polygon, dict[str, Any]]]:
    """Контуры балок без взаимных пересечений с сечением, источником и объёмом ниже плиты.

    supports — колонны под балками, если полосы из них ещё не вырезаны.
    """
    result: list[tuple[Polygon, dict[str, Any]]] = []
    taken: BaseGeometry = supports if supports is not None else Polygon()
    for beam in beams:
        parts = polygons_of(beam.shape.difference(taken))
        taken = taken.union(beam.shape)
        for part in parts:
            if part.area < _MIN_PART * beam.shape.area:
                continue
            solid, why, extra = volume(beam, part, plate, k)
            record: dict[str, Any] = {
                "b_mm": beam.width_mm,
                "h_mm": beam.height_mm,
                "section_source": beam.source,
                "label": beam.note.text,
                "label_pt": [round(v, 1) for v in beam.note.box.bounds],
                "length_mm": round(beam.length_mm * part.area / beam.shape.area),
                "ends": list(beam.ends),
                "seen_share": round(beam.seen, 2),
                "volume_below_slab_m3": solid,
                **extra,
            }
            if beam.schedule_page is not None:
                record["schedule_page"] = beam.schedule_page
            if why:
                record["reason"] = why
            if beam.hint_mm is not None:
                # Объём с высотой соседнего пролёта — оценка, в итог листа не входит.
                record["h_candidate_mm"] = beam.hint_mm
                guess = replace(beam, height_mm=beam.hint_mm)
                record["volume_candidate_m3"] = volume(guess, part, plate, k)[0]
            result.append((part, record))
    return result


def summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Итог по балкам: сколько с объёмом и почему у остальных его нет."""
    volumes = [v for d in records if (v := d["volume_below_slab_m3"]) is not None]
    return {
        "count": len(records),
        "volume_below_slab_m3": round(sum(volumes), 3) if volumes else None,
        "with_volume": len(volumes),
        "without_volume": dict(Counter(d["reason"] for d in records if "reason" in d)),
    }
