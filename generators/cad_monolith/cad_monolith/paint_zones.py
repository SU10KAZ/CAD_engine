"""Заливки на плане плиты: зоны разных отметок и сечение, наложенное поверх плана.

Зону своей отметки чертёж красит одним тоном, и подпись толщины в ней делает её плитой.
Сечение — узкая тёмная полоса шириной в толщину плиты: она режет обводку, но краем не является.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from shapely import maximum_inscribed_circle, union_all
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint
from cad_monolith.label_anchors import Tag

BOLD_PT: Final = 1.0
# Скрытые грани; тоньше — размеры, оси и выноски.
_HIDDEN_PT: Final = 0.4
TOUCH_PT: Final = 0.8
MIN_PLATE_MM2: Final = 5e6
_MIN_PIECE_MM2: Final = 1e6
_CUT_TOL: Final = 0.03
_CUT_LONG: Final = 4.0
_CUT_EDGE: Final = 0.85
_SEAM_PT: Final = 5.0
_JOIN_PT: Final = 0.5
_ZONE_EDGE: Final = 0.9
_ZONE_BOLD: Final = 0.5

type Pen = tuple[LineString, float]


def width(shape: Polygon) -> float:
    return 2 * float(maximum_inscribed_circle(shape).length)


def sections(
    paints: Sequence[Paint], bold: BaseGeometry, tags: Sequence[Tag], k: float
) -> list[Polygon]:
    """Сечения плиты, наложенные на план: залитая полоса шириной в подписанную толщину.

    Полоса обведена толстой линией. Её контур режет плиту на части, но краем не является.
    """
    if bold.is_empty:
        return []
    near = bold.buffer(TOUCH_PT)
    strips = [
        (paint.gray, g, width(g) * k)
        for paint in paints
        for g in polygons_of(paint.shape)
        if g.exterior.intersection(near).length >= _CUT_EDGE * g.exterior.length
    ]
    sizes = sorted({tag.mm for tag in tags})
    found = [
        (gray, g)
        for gray, g, wide in strips
        if any(abs(wide - mm) <= _CUT_TOL * mm for mm in sizes)
        and g.length / 2 * k >= (1 + _CUT_LONG) * wide
    ]
    if not found:
        return []
    # Ступени того же сечения шире и короче, но касаются полосы и залиты её тоном.
    limit = 2 * max(sizes)
    grown = True
    while grown:
        fresh = [
            (gray, g)
            for gray, g, wide in strips
            if wide <= limit
            and all(g is not h for _, h in found)
            and any(gray == tone and g.distance(h) < TOUCH_PT for tone, h in found)
        ]
        found += fresh
        grown = bool(fresh)
    return [g for _, g in found]


def _merged(
    paints: Sequence[Paint], cuts: Sequence[Polygon], bold: BaseGeometry, k: float
) -> list[tuple[int, Polygon]]:
    """Залитые зоны вида; куски одного тона без толстой линии между ними — одна зона."""
    tones: dict[int, list[Polygon]] = {}
    for paint in paints:
        for g in polygons_of(paint.shape):
            if g.area * k * k >= _MIN_PIECE_MM2 and all(
                g.intersection(cut).area < 0.5 * g.area for cut in cuts
            ):
                tones.setdefault(paint.gray, []).append(g)
    found = []
    for tone, pieces in tones.items():
        rest = list(pieces)
        while rest:
            zone = rest.pop(0)
            grown = True
            while grown:
                grown = False
                for piece in list(rest):
                    seam = piece.exterior.intersection(zone.buffer(TOUCH_PT))
                    if (
                        seam.length > _SEAM_PT
                        and seam.difference(bold).length > 0.8 * seam.length
                        and isinstance(
                            joined := union_all(
                                [zone.buffer(_JOIN_PT), piece.buffer(_JOIN_PT)]
                            ).buffer(-_JOIN_PT),
                            Polygon,
                        )
                    ):
                        zone = joined
                        rest.remove(piece)
                        grown = True
            if zone.area * k * k >= MIN_PLATE_MM2:
                found.append((tone, zone))
    return found


def zones(
    paints: Sequence[Paint],
    cuts: Sequence[Polygon],
    pens: Sequence[Pen],
    tags: Sequence[Tag],
    k: float,
) -> tuple[list[Polygon], list[Polygon]]:
    """Залитые зоны плиты и зоны, про которые лист не говорит, что это.

    Заливку с подписью толщины показал сам чертёж, поэтому границе с соседним томом хватает её
    края. Зона без подписи — плита, если её тон в этом виде подписан и означает одно и то же.
    """
    bold = union_all([g for g, w in pens if w >= BOLD_PT]).buffer(TOUCH_PT)
    lined = union_all([g for g, w in pens if w >= _HIDDEN_PT]).buffer(TOUCH_PT)
    painted = _merged(paints, cuts, bold, k)
    named: dict[int, set[tuple[int, str]]] = {}
    own = []
    for tone, zone in painted:
        inside = [t for t in tags if any(zone.contains(p) for p in t.points)]
        own.append(any(t.own for t in inside))
        named.setdefault(tone, set()).update((t.mm, t.level) for t in inside)
    sure_tones = {
        tone
        for (tone, _), labelled in zip(painted, own, strict=True)
        if labelled and len(named[tone]) == 1
    }
    sure, unsure = [], []
    for (tone, zone), labelled in zip(painted, own, strict=True):
        edge = zone.exterior
        others = union_all([g for _, g in painted if g is not zone]).buffer(TOUCH_PT)
        drawn = edge.intersection(union_all([lined, others])).length / edge.length
        if edge.intersection(bold).length < _ZONE_BOLD * edge.length:
            continue
        if labelled or (tone in sure_tones and drawn >= _ZONE_EDGE):
            sure.append(zone)
        elif drawn >= _ZONE_EDGE:
            unsure.append(zone)
    return sure, unsure
