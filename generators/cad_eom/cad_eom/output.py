"""Файлы выхода: eom_routes3d.json (cad_eom_routes3d.v1), eom_routes.dxf (R2018), eom_candidate.json.

Координаты выхода — мм DXF вида (локальные + (fx0, fy0)); z в JSON — от чистого пола этажа, как в
routes3d.json механики; z в DXF — абсолютная отметка (отметка пола + z), как в mep_routes.dxf.
"""

from __future__ import annotations

import json
from pathlib import Path

from ezdxf._options import options
from ezdxf.filemanagement import new

from cad_eom.model import LAYERS, Elem, Poly, Pt, Result

ROUTES3D_SCHEMA = "cad_eom_routes3d.v1"
CANDIDATE_SCHEMA = "quantor.cad_eom.candidate.v1"
FRAME = "view_dxf_mm"
DXF_UNITS_MM = 4

JsonObj = dict[str, object]


def poly_json(q: Poly, shift: Pt) -> JsonObj:
    return {
        "layer": q.layer,
        "pts": [[round(x + shift[0]), round(y + shift[1]), round(z)] for x, y, z in q.pts],
        "shape": q.shape,
        "dn_mm": q.dn_mm,
        "w_mm": q.w_mm,
        "h_mm": q.h_mm,
        "item": q.item,
        "apt": q.apt,
    }


def elem_json(e: Elem, shift: Pt) -> JsonObj:
    return {
        "type": e.type,
        "subtype": e.subtype,
        "layer": e.layer,
        "pos": [round(e.pos[0] + shift[0]), round(e.pos[1] + shift[1]), round(e.pos[2])],
        "axis": [round(v, 4) + 0.0 for v in e.axis],
        "w_mm": e.w_mm,
        "h_mm": e.h_mm,
        "d_mm": e.d_mm,
        "outer_d_mm": e.outer_d_mm,
        "length_mm": e.length_mm,
        "name": e.name,
        "apt": e.apt,
    }


def write_routes3d(path: Path, res: Result, shift: Pt, head: JsonObj) -> None:
    """Шапка и по одной полилинии/прибору на строку: файл построчно читается и сравнивается."""
    head = {"schema": ROUTES3D_SCHEMA, "frame": FRAME, **head}
    polys = [p for p in res.polys if len(p.pts) >= 2]

    def rows(items: list[JsonObj]) -> str:
        return ",\n".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in items)

    head_text = json.dumps(head, ensure_ascii=False, separators=(",", ":"))
    text = (
        f'{head_text[:-1]},"polylines":[\n{rows([poly_json(p, shift) for p in polys])}\n],'
        f'"elements":[\n{rows([elem_json(e, shift) for e in res.elems])}\n]}}\n'
    )
    path.write_text(text, encoding="utf-8")


def write_dxf(path: Path, res: Result, shift: Pt, floor_mm: float) -> dict[str, int]:
    """Линии — 3D-полилинии слоёв; прибор — точка и контур лицевой грани (настенный — в плоскости
    стены, потолочный — в плане); щиты и шкафы подписаны."""
    options.write_fixed_meta_data_for_testing = True  # файл воспроизводим побайтно
    sx, sy = shift
    doc = new("R2018")
    doc.units = DXF_UNITS_MM
    for name, aci in LAYERS.items():
        doc.layers.new(name, dxfattribs={"color": aci})
    msp = doc.modelspace()
    n_lines = 0
    for q in res.polys:
        if len(q.pts) < 2:
            continue
        msp.add_polyline3d(
            [(x + sx, y + sy, z + floor_mm) for x, y, z in q.pts], dxfattribs={"layer": q.layer}
        )
        n_lines += 1
    for e in res.elems:
        x, y, z = e.pos[0] + sx, e.pos[1] + sy, e.pos[2] + floor_mm
        msp.add_point((x, y, z), dxfattribs={"layer": e.layer})
        ax, ay, az = e.axis
        if abs(az) > 0.5:  # потолочный прибор или гильза в плите: контур w × h в плане
            hw, hh = e.w_mm / 2, e.h_mm / 2
            ring = [
                (x - hw, y - hh, z),
                (x + hw, y - hh, z),
                (x + hw, y + hh, z),
                (x - hw, y + hh, z),
            ]
        elif e.type == "sleeve":  # гильза в стене: контур вдоль оси
            hl, hr = (e.length_mm or e.d_mm) / 2, (e.outer_d_mm or e.w_mm) / 2
            tx, ty = -ay, ax
            ring = [
                (x - ax * hl - tx * hr, y - ay * hl - ty * hr, z),
                (x + ax * hl - tx * hr, y + ay * hl - ty * hr, z),
                (x + ax * hl + tx * hr, y + ay * hl + ty * hr, z),
                (x - ax * hl + tx * hr, y - ay * hl + ty * hr, z),
            ]
        else:  # настенный: лицевая грань w × h в плоскости стены
            tx, ty = -ay, ax
            hw, hh = e.w_mm / 2, e.h_mm / 2
            ring = [
                (x - tx * hw, y - ty * hw, z - hh),
                (x + tx * hw, y + ty * hw, z - hh),
                (x + tx * hw, y + ty * hw, z + hh),
                (x - tx * hw, y - ty * hw, z + hh),
            ]
        msp.add_polyline3d(ring, close=True, dxfattribs={"layer": e.layer})
        if e.subtype in ("panel_floor", "ss_floor_cabinet", "panel_shell"):
            msp.add_text(e.name, height=150, dxfattribs={"layer": e.layer, "insert": (x, y, z)})
    doc.saveas(str(path))
    return {"polylines": n_lines, "elements": len(res.elems)}


def dump(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
