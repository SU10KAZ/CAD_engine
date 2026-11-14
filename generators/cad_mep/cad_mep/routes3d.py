"""routes3d.json (cad_mep_routes3d.v2): 3D-полилинии трасс и стояков с сечением, уклоном и изоляцией
и массив элементов (фасонина и оконечные приборы; арматура и гильзы добавляются через
build(extra_elements))."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from cad_mep import fittings3d, terminals3d
from cad_mep.layers import SYSTEM_OF_LAYER
from cad_mep.levels import Levels
from cad_mep.params import Params
from cad_mep.result import Line3D, Result
from cad_mep.routes3d_types import Element, IPt3, RoutePolyline

ROUTES3D_SCHEMA = "cad_mep_routes3d.v2"
ROUTES3D_FRAME = "view_dxf_mm"

DUCT_SYSTEMS = ("vent", "smoke")  # воздуховоды: слои M-OV-VZH/MO/VMOP/PMOP/TR и M-PD-*
VENT_SYSTEM = "vent"
MARK_MAX = 32  # длина марки стояка и прибора в routes3d
_RECT = re.compile(r"^\s*(\d+)\s*[xXхХ×]\s*(\d+)\s*$")  # «ШxВ» (ширина × высота)
_ROUND = re.compile(r"^\s*[Øø]\s*(\d+)\s*$")  # «ØD»


@dataclass(frozen=True)
class Routes3d:
    floor_elevation_mm: int
    floor_height_mm: int
    slab_bottom_mm: int  # относительно чистого пола, как Z полилиний
    ceiling_mm: int
    polylines: list[RoutePolyline]
    elements: list[Element] = field(default_factory=list)


def default_duct_w(layer: str, params: Params) -> int:
    """Ширина короба без сечения в реестре: vent_duct_w_by_layer_mm по слою или vent_duct_w_mm."""
    by_layer = params.num_map("vent_duct_w_by_layer_mm")
    return round(by_layer.get(layer, params.num("vent_duct_w_mm")))


def parse_size(size: str | None) -> tuple[str, int, int | None] | None:
    """Сечение движка: «ШxВ» -> ("rect", ширина, высота), «ØD» -> ("round", D, None); иначе None."""
    if size is None:
        return None
    m = _RECT.match(size)
    if m:
        return "rect", int(m.group(1)), int(m.group(2))
    m = _ROUND.match(size)
    if m:
        return "round", int(m.group(1)), None
    return None


def _apt_label(res: Result, idx: int | None) -> str | None:
    """Номер квартиры из сведений планировщика; нет сведений — индекс квартиры."""
    if idx is None:
        return None
    number = res.per_apt.get(idx, {}).get("number")
    return str(number) if number else str(idx)


def _default_dn(ln: Line3D, params: Params) -> int:
    """Ø по умолчанию: слой -> роль участка (part или kind) -> route; нет — default_dn_mm."""
    row = params.nested_num_map("default_dn_by_layer").get(ln.layer, {})
    for key in (ln.part or ln.kind, "route"):
        if key in row:
            return round(row[key])
    return params.count("default_dn_mm")


def _section(ln: Line3D, params: Params) -> tuple[str, int | None, int | None, int | None, str]:
    """shape, dn_mm, w_mm, h_mm и dn_source линии (line | registry | rule)."""
    system = SYSTEM_OF_LAYER.get(ln.layer)
    if system not in DUCT_SYSTEMS:
        if ln.dn_mm is not None:
            return "round", ln.dn_mm, None, None, "line"
        if ln.stack_dn_mm is not None:
            return "round", ln.stack_dn_mm, None, None, "registry"
        return "round", _default_dn(ln, params), None, None, "rule"
    # Ввод в квартиру — линии вентиляции с apt: aptvent строит их от МОП-стороны входной двери
    # до решёток (apt=None только у коридорных линий и подводки kind=leadin от стояка). Круглая
    # труба Ø vent_leadin_dn_mm; сечение коридорной магистрали и подводки (kind=leadin) — rect.
    if system == VENT_SYSTEM and ln.apt is not None and ln.kind != "riser":
        return "round", params.count("vent_leadin_dn_mm"), None, None, "rule"
    # сечение линии (подводка от стояка) — «line», сечение стояка по реестру — «registry»
    if ln.size is not None:
        parsed, source = parse_size(ln.size), "line"
    else:
        parsed, source = parse_size(ln.stack_size), "registry"
    if parsed is not None and parsed[0] == "round":
        return "round", parsed[1], None, None, source
    if parsed is not None and parsed[2] is not None:
        return "rect", None, parsed[1], parsed[2], source
    return "rect", None, default_duct_w(ln.layer, params), params.count("vent_duct_h_mm"), "rule"


def _insulation(ln: Line3D, params: Params) -> int:
    """Стояки — riser_insulation_mm; горизонтали — insulation_mm_by_layer; нет слоя — 0."""
    name = "riser_insulation_mm" if ln.kind == "riser" else "insulation_mm_by_layer"
    return round(params.num_map(name).get(ln.layer, 0.0))


def half_extent(ln: Line3D, params: Params) -> tuple[float, float]:
    """Половина габарита горизонтали с изоляцией: (в плане, по высоте), мм — как в routes3d."""
    shape, dn, w, h, _src = _section(ln, params)
    ins = float(_insulation(ln, params))
    if shape == "rect" and w is not None and h is not None:
        return w / 2 + ins, h / 2 + ins
    d = float(dn or 0)
    return d / 2 + ins, d / 2 + ins


def polylines_of(
    res: Result, shift: tuple[float, float], levels: Levels, params: Params
) -> list[RoutePolyline]:
    """Полилинии v2: те же линии и в тех же координатах (мм DXF вида), что пишет dxfout.

    z_rel - высота над отметкой этажа (верх плиты = чистый пол).
    """
    sx, sy = shift
    floor_elevation_mm = levels.floor_mm
    polylines: list[RoutePolyline] = []
    for ln in res.lines:
        if len(ln.pts) < 2:  # как в dxfout: вырожденные линии в DXF не попадают
            continue
        pts: list[IPt3] = [
            (round(x + sx), round(y + sy), round(z - floor_elevation_mm)) for x, y, z in ln.pts
        ]
        shape, dn, w, h, dn_source = _section(ln, params)
        polylines.append(
            RoutePolyline(
                ln.layer,
                pts,
                ln.kind,
                shape,
                dn,
                w,
                h,
                _insulation(ln, params),
                ln.slope,
                _apt_label(res, ln.apt),
                dn_source,
                ln.mark[:MARK_MAX] if ln.kind == "riser" and ln.mark else None,
            )
        )
    return polylines


def build(
    res: Result,
    shift: tuple[float, float],
    levels: Levels,
    params: Params,
    extra_elements: Iterable[Element] = (),
    polylines: list[RoutePolyline] | None = None,
) -> Routes3d:
    """Полилинии и элементы routes3d.v2.

    Оконечные приборы (type = terminal) берутся из узлов res.nodes.
    extra_elements - точка расширения: элементы других источников (арматура, гильзы).
    polylines - уже построенные polylines_of (их используют valves3d и sleeves3d); нет - строятся.
    """
    floor_elevation_mm = levels.floor_mm
    lines = polylines if polylines is not None else polylines_of(res, shift, levels, params)
    fittings = fittings3d.build_fittings(lines, round(params.num("k1_cleanout_z_mm")))
    ceiling = round(levels.ceiling_mm - floor_elevation_mm)
    terminals = terminals3d.build_terminals(res, shift, floor_elevation_mm, ceiling, params, lines)
    return Routes3d(
        round(floor_elevation_mm),
        round(levels.height_mm),
        round(levels.slab_bottom_mm - floor_elevation_mm),
        ceiling,
        lines,
        collect_elements(fittings, terminals, extra_elements),
    )


def collect_elements(*groups: Iterable[Element]) -> list[Element]:
    """Сборка элементов из нескольких источников (фасонина, арматура, гильзы) в стабильном порядке.

    Точка расширения: следующие источники отдают список Element и подаются в build(extra_elements).
    """
    merged = [e for group in groups for e in group]
    return sorted(merged, key=lambda e: (e.type, e.subtype, e.layer, e.pos, e.axis))


def _polyline_row(p: RoutePolyline) -> dict[str, object]:
    return {
        "layer": p.layer,
        "pts": [list(q) for q in p.pts],
        "kind": p.kind,
        "shape": p.shape,
        "dn_mm": p.dn_mm,
        "w_mm": p.w_mm,
        "h_mm": p.h_mm,
        "insulation_mm": p.insulation_mm,
        "slope": p.slope,
        "apt": p.apt,
        "dn_source": p.dn_source,
        "mark": p.mark,
    }


def _element_row(e: Element) -> dict[str, object]:
    return {
        "type": e.type,
        "subtype": e.subtype,
        "layer": e.layer,
        "pos": list(e.pos),
        "axis": list(e.axis),
        "dn_mm": e.dn_mm,
        "w_mm": e.w_mm,
        "h_mm": e.h_mm,
        "length_mm": e.length_mm,
        "outer_d_mm": e.outer_d_mm,
        "apt": e.apt,
        "mark": e.mark,
    }


def _rows(rows: Iterable[dict[str, object]]) -> str:
    return ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)


def write(path: Path, routes: Routes3d) -> None:
    """Шапка и по одному объекту на строку: файл крупный, построчно читается и сравнивается."""
    head = {
        "schema": ROUTES3D_SCHEMA,
        "frame": ROUTES3D_FRAME,
        "floor_elevation_mm": routes.floor_elevation_mm,
        "floor_height_mm": routes.floor_height_mm,
        "slab_bottom_mm": routes.slab_bottom_mm,
        "ceiling_mm": routes.ceiling_mm,
    }
    polylines = _rows(_polyline_row(p) for p in routes.polylines)
    elements = _rows(_element_row(e) for e in routes.elements)
    head_text = json.dumps(head, ensure_ascii=False, separators=(",", ":"))
    path.write_text(
        f'{head_text[:-1]},"polylines":[\n{polylines}\n],"elements":[\n{elements}\n]}}\n',
        encoding="utf-8",
    )
