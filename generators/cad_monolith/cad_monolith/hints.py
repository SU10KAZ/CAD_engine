"""Подсказки полистовой ИИ-петли (`cad_monolith.sheet_hints.v1`) и рендер PNG-наложения."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageDraw

from cad_monolith.errors import MonolithError

HINTS_SCHEMA = "cad_monolith.sheet_hints.v1"


@dataclass(frozen=True)
class SheetHints:
    """Геометрические подсказки для точечной доработки одного листа (только MediaBox pt)."""

    exclude_bboxes_pt: tuple[tuple[float, float, float, float], ...] = ()
    missing_wall_bboxes_pt: tuple[tuple[float, float, float, float], ...] = ()
    close_gap_px: int | None = None
    max_cell_m2: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return (
            not self.exclude_bboxes_pt
            and not self.missing_wall_bboxes_pt
            and self.close_gap_px is None
            and self.max_cell_m2 is None
        )


def _parse_bboxes(items: Any, name: str) -> tuple[tuple[float, float, float, float], ...]:
    if items is None:
        return ()
    if not isinstance(items, list):
        raise MonolithError("bad_hints", f"{name}: ожидается список рамок")
    out: list[tuple[float, float, float, float]] = []
    for idx, box in enumerate(items):
        if not isinstance(box, list) or len(box) != 4:
            raise MonolithError("bad_hints", f"{name}[{idx}]: рамка должна иметь 4 числа")
        x0, y0, x1, y1 = (float(v) for v in box)
        if x1 <= x0 or y1 <= y0:
            continue
        out.append((x0, y0, x1, y1))
    return tuple(out)


def load_hints(path: Path | None) -> SheetHints:
    """Загружает `sheet_hints.json` или возвращает пустой `SheetHints`."""
    if path is None:
        return SheetHints()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MonolithError("bad_hints", f"не удалось прочитать hints {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise MonolithError("bad_hints", "hints должен быть JSON-объектом")
    close_gap = data.get("close_gap_px")
    if close_gap is not None:
        close_gap = max(1, min(15, int(close_gap)))
        if close_gap % 2 == 0:
            close_gap += 1
    max_cell = data.get("max_cell_m2")
    if max_cell is not None:
        max_cell = max(0.3, min(30.0, float(max_cell)))
    return SheetHints(
        exclude_bboxes_pt=_parse_bboxes(data.get("exclude_bboxes_pt"), "exclude_bboxes_pt"),
        missing_wall_bboxes_pt=_parse_bboxes(
            data.get("missing_wall_bboxes_pt"), "missing_wall_bboxes_pt"
        ),
        close_gap_px=close_gap,
        max_cell_m2=max_cell,
        raw=data,
    )


def render_sheet_overlay(
    doc: pymupdf.Document,
    rec: dict[str, Any],
    out_dir: Path,
    *,
    max_dim_px: int = 2000,
) -> tuple[Path, Path]:
    """Сохраняет `pXXXX_clean.png` (исходный PDF) и `pXXXX_overlay.png` (маски поверх PDF)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pno = int(rec["page"])
    page = doc[pno - 1]
    scale = float(max_dim_px) / max(1.0, max(page.rect.width, page.rect.height))
    mat = pymupdf.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    clean_path = out_dir / f"p{pno:04d}_clean.png"
    base.save(clean_path)

    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    rot_mat = page.rotation_matrix * mat

    colors = {
        "slab": (37, 99, 235, 70),
        "foundation": (37, 99, 235, 80),
        "slab_hole": (234, 88, 12, 130),
        "column": (220, 38, 38, 175),
        "pillar": (234, 88, 12, 175),
        "wall": (124, 58, 237, 165),
        "core": (124, 58, 237, 165),
    }
    outline = {
        "slab": (37, 99, 235, 220),
        "foundation": (37, 99, 235, 230),
        "slab_hole": (234, 88, 12, 255),
        "column": (185, 28, 28, 255),
        "pillar": (194, 65, 12, 255),
        "wall": (109, 40, 217, 255),
        "core": (109, 40, 217, 255),
    }
    order = {
        "slab": 0,
        "foundation": 0,
        "slab_hole": 1,
        "wall": 2,
        "core": 2,
        "pillar": 3,
        "column": 3,
    }

    def xform(ring: list[list[float]]) -> list[tuple[float, float]]:
        return [(pt.x, pt.y) for x, y in ring for pt in (pymupdf.Point(x, y) * rot_mat,)]

    for el in sorted(rec.get("elements", []), key=lambda e: order.get(str(e.get("class")), 4)):
        cls = str(el.get("class") or "")
        if cls not in colors:
            continue
        for poly in el.get("polygons_pt", []):
            if not poly:
                continue
            ext = xform(poly[0])
            if len(ext) < 3:
                continue
            if len(poly) == 1:
                dr.polygon(ext, fill=colors[cls], outline=outline[cls])
                continue
            # Полигон с вырезами: дыры прозрачны, не закрашивают нижние слои (`slab_hole`).
            layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            ldr = ImageDraw.Draw(layer, "RGBA")
            ldr.polygon(ext, fill=colors[cls], outline=outline[cls])
            for hole in poly[1:]:
                hr = xform(hole)
                if len(hr) >= 3:
                    ldr.polygon(hr, fill=(0, 0, 0, 0), outline=outline[cls])
            ov = Image.alpha_composite(ov, layer)
            dr = ImageDraw.Draw(ov, "RGBA")

    overlay_path = out_dir / f"p{pno:04d}_overlay.png"
    Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB").save(overlay_path)
    return clean_path, overlay_path
