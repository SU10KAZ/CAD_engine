"""Привязка листов к единой координатной базе проекта (`*.coordinate_base.v1`).

Позволяет передавать `--coord-base coordinate_base.json` в `cad_monolith`:
- вычислять детерминированный масштаб `k` (мм/pt) по канонической сетке осей (`axis_grid`,
  ADR-0057) с проверкой сходимости всех пролётов;
- строить канонический `Frame` с учётом поворота листа (`0° / 90°`) и составных осей корпусов;
- корректно задавать окно плана (включая мультикорпусные листы стилобата в координатах MediaBox).
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pymupdf

from cad_monolith.axes import Axes, Frame, Window, _page_bounds
from cad_monolith.errors import MonolithError
from cad_monolith.scale import STATUS_CONFIRMED, STATUS_UNCONFIRMED, ScaleInfo

COORD_BASE_SCHEMA_SUFFIX: Final = "coordinate_base.v1"
_PT_TO_MM: Final = 25.4 / 72.0
_MAX_SPAN_SPREAD_REL: Final = 0.02


@dataclass(frozen=True)
class BuildingGrid:
    key: str
    name: str
    digit_axes: tuple[str, ...]
    digit_steps_mm: tuple[float, ...]
    letter_axes: tuple[str, ...]
    letter_steps_mm: tuple[float, ...]

    def digit_coords_mm(self) -> dict[str, float]:
        out: dict[str, float] = {}
        acc = 0.0
        for i, ax in enumerate(self.digit_axes):
            if i > 0:
                acc += self.digit_steps_mm[i - 1]
            out[ax] = acc
        return out

    def letter_coords_mm(self) -> dict[str, float]:
        out: dict[str, float] = {}
        acc = 0.0
        for i, ax in enumerate(self.letter_axes):
            if i > 0:
                acc += self.letter_steps_mm[i - 1]
            out[ax] = acc
        return out


@dataclass(frozen=True)
class SheetCoordBind:
    page: int
    volume: str
    primary_building: str
    buildings: tuple[str, ...]
    rotation_deg: int
    axes: Axes
    frame: Frame
    window: Window
    scale: ScaleInfo
    buildings_meta: dict[str, Any]


def _split_axis_label(lbl: str) -> tuple[str, str | None]:
    if "/" in lbl:
        head, tail = lbl.split("/", 1)
        return head, tail
    return lbl, None


def _parse_int_axis(lbl: str) -> int | None:
    head, _ = _split_axis_label(lbl)
    m = re.fullmatch(r"\d+", head)
    return int(head) if m else None


class CoordinateBase:
    """Загруженная координатная база `coordinate_base.v1`."""

    def __init__(self, path: Path, raw: dict[str, Any]) -> None:
        self.path = path
        self.raw = raw
        self.schema: str = str(raw.get("schema", ""))
        self.project: str = str(raw.get("project", ""))
        self.project_id: str = str(raw.get("project_id", ""))
        self.grids: dict[str, BuildingGrid] = {}
        for bkey, g in (raw.get("canonical_grids") or {}).items():
            self.grids[bkey] = BuildingGrid(
                key=bkey,
                name=str(g.get("name", bkey)),
                digit_axes=tuple(str(x) for x in g.get("digit_axes", [])),
                digit_steps_mm=tuple(float(x) for x in g.get("digit_steps_mm", [])),
                letter_axes=tuple(str(x) for x in g.get("letter_axes", [])),
                letter_steps_mm=tuple(float(x) for x in g.get("letter_steps_mm", [])),
            )
        self.volumes: dict[str, dict[str, Any]] = dict(raw.get("volumes") or {})

    def match_volume(self, pdf_path: Path, page_count: int) -> str | None:
        """Подбирает том в `volumes` по имени файла PDF или количеству страниц."""
        fname = pdf_path.name.lower()
        stem = pdf_path.stem.lower()
        for vkey, vdata in self.volumes.items():
            src = str(vdata.get("source_file", "")).lower()
            if src and (src == fname or Path(src).stem == stem):
                return vkey
        for vkey, vdata in self.volumes.items():
            if int(vdata.get("page_count", -1)) == page_count:
                return vkey
        for vkey in self.volumes:
            if vkey.lower() in stem:
                return vkey
        return None

    def sheet_entry(self, volume: str, page_number: int) -> dict[str, Any] | None:
        vdata = self.volumes.get(volume)
        if not vdata:
            return None
        for s in vdata.get("sheets", []):
            if isinstance(s, dict) and int(s.get("page", -1)) == page_number:
                return s
        return None

    def compute_axis_scale(
        self, bkey: str, digits_pt: dict[str, float], letters_pt: dict[str, float]
    ) -> ScaleInfo:
        """Детерминированный масштаб `k` (мм/pt) по каноническим шагам осей."""
        grid = self.grids.get(bkey)
        if grid is None:
            return ScaleInfo(STATUS_UNCONFIRMED, None, None, None, "coord_base_no_grid")
        d_mm = grid.digit_coords_mm()
        l_mm = grid.letter_coords_mm()
        ratios: list[float] = []
        for axes_mm, axes_pt in ((d_mm, digits_pt), (l_mm, letters_pt)):
            present = [ax for ax in axes_mm if ax in axes_pt]
            for i in range(len(present) - 1):
                a, b = present[i], present[i + 1]
                dm = abs(axes_mm[b] - axes_mm[a])
                dp = abs(float(axes_pt[b]) - float(axes_pt[a]))
                if dm > 100.0 and dp > 5.0:
                    ratios.append(dm / dp)
        if len(ratios) < 2:
            return ScaleInfo(STATUS_UNCONFIRMED, None, None, None, "coord_base_too_few_spans")
        k_med = statistics.median(ratios)
        inliers = [r for r in ratios if abs(r - k_med) / k_med <= _MAX_SPAN_SPREAD_REL]
        if len(inliers) < 2 or len(inliers) / len(ratios) < 0.6:
            return ScaleInfo(STATUS_UNCONFIRMED, None, None, None, "coord_base_span_mismatch")
        k_fit = statistics.median(inliers)
        return ScaleInfo(
            status=STATUS_CONFIRMED,
            mm_per_pt=k_fit,
            source="axis_grid",
            engine_status="dimension_checks_passed",
            reason=None,
        )

    def bind_page(
        self, page: pymupdf.Page, volume: str, page_number: int, *, require_grid_axes: bool = False
    ) -> SheetCoordBind | None:
        """Строит полную привязку листа (Axes, Frame, Window, ScaleInfo) из базы."""
        entry = self.sheet_entry(volume, page_number)
        if not entry:
            return None
        bmap: dict[str, Any] = entry.get("buildings") or {}
        if not bmap:
            return None
        bkeys = sorted(bmap.keys())
        primary_key = bkeys[0]
        primary = bmap[primary_key]
        rot = int(primary.get("rotation_deg", 0))
        digits_pt: dict[str, float] = {
            k: float(v) for k, v in (primary.get("digits_pt") or {}).items()
        }
        letters_pt: dict[str, float] = {
            k: float(v) for k, v in (primary.get("letters_pt") or {}).items()
        }

        scale = self.compute_axis_scale(primary_key, digits_pt, letters_pt)
        k = scale.mm_per_pt if scale.confirmed else None

        # Строим Axes для основного корпуса
        x_by_num: dict[int, float] = {}
        x_labels: dict[int, str] = {}
        suffix: str | None = None
        for lbl, val in digits_pt.items():
            num = _parse_int_axis(lbl)
            if num is not None:
                x_by_num[num] = val
                x_labels[num] = lbl
                _, sfx = _split_axis_label(lbl)
                if sfx:
                    suffix = sfx

        y_by_let: dict[str, float] = {}
        y_labels: dict[str, str] = {}
        for lbl, val in letters_pt.items():
            head, _ = _split_axis_label(lbl)
            y_by_let[head] = val
            y_labels[head] = lbl

        if require_grid_axes and (
            len(set(x_by_num.values())) < 2 or len(set(y_by_let.values())) < 2
        ):
            return None  # Неполная сетка: пусть вызывающий попробует метки самого листа.

        # Знаки направления роста осей и робастное начало координат (медиана по всем осям,
        # устойчивая к одиночным выбросам от мини-схемы на листе).
        grid = self.grids.get(primary_key)
        sx, sy = 1.0, -1.0
        x0_lbl, y0_lbl = "", ""
        x0_pt, y0_pt = 0.0, 0.0
        if grid is not None:
            d_present = [ax for ax in grid.digit_axes if ax in digits_pt]
            l_present = [ax for ax in grid.letter_axes if ax in letters_pt]
            if d_present:
                x0_lbl = grid.digit_axes[0]
                if len(d_present) >= 2:
                    diffs_d = [
                        digits_pt[d_present[i + 1]] - digits_pt[d_present[i]]
                        for i in range(len(d_present) - 1)
                    ]
                    sx = -1.0 if sum(1 for dv in diffs_d if dv < 0) > len(diffs_d) / 2 else 1.0
                if k is not None:
                    d_mm = grid.digit_coords_mm()
                    x0_pt = statistics.median(
                        digits_pt[ax] - sx * (d_mm[ax] / k) for ax in d_present if ax in d_mm
                    )
                else:
                    x0_pt = digits_pt[d_present[0]]
            if l_present:
                y0_lbl = grid.letter_axes[0]
                if len(l_present) >= 2:
                    diffs_l = [
                        letters_pt[l_present[i + 1]] - letters_pt[l_present[i]]
                        for i in range(len(l_present) - 1)
                    ]
                    sy = 1.0 if sum(1 for dv in diffs_l if dv > 0) > len(diffs_l) / 2 else -1.0
                if k is not None:
                    l_mm = grid.letter_coords_mm()
                    y0_pt = statistics.median(
                        letters_pt[ax] - sy * (l_mm[ax] / k) for ax in l_present if ax in l_mm
                    )
                else:
                    y0_pt = letters_pt[l_present[0]]

        frame = Frame(
            x_label=x0_lbl,
            y_label=y0_lbl,
            x0=x0_pt,
            y0=y0_pt,
            k=k,
            rotation_deg=rot,
            sx=sx,
            sy=sy,
        )

        # Строим корректное окно в координатах MediaBox (по всем корпусам листа)
        pw, ph = _page_bounds(page)
        margin = 95.0
        all_d: list[float] = []
        all_l: list[float] = []
        for binfo in bmap.values():
            all_d.extend(float(v) for v in (binfo.get("digits_pt") or {}).values())
            all_l.extend(float(v) for v in (binfo.get("letters_pt") or {}).values())

        top_margin = margin * 2.4 if len(bkeys) > 1 else margin
        if rot == 90:
            # В MediaBox при rot=90: буквы вдоль X, цифры вдоль Y.
            # Учитываем возможный выступ стилобата выше Ж/1 или ниже А/1 (оси А, Б).
            x0 = max(0.0, min(all_l) - top_margin)
            x1 = min(pw, max(all_l) + margin * 1.4)
            y0 = max(0.0, min(all_d) - margin * 1.2)
            y1 = min(ph, max(all_d) + margin * 1.2)
        else:
            x0 = max(0.0, min(all_d) - margin * 1.2)
            x1 = min(pw, max(all_d) + margin * 1.2)
            y0 = max(0.0, min(all_l) - top_margin)
            y1 = min(ph, max(all_l) + margin * 1.2)

        axes = Axes(
            x_by_num=x_by_num,
            y_by_let=y_by_let,
            row_ys=[x0, x1] if rot == 90 else [y0, y1],
            col_xs=[y0, y1] if rot == 90 else [x0, x1],
            adaptive_fallback=True,
            rotation_deg=rot,
            building_suffix=suffix,
            x_labels=x_labels,
            y_labels=y_labels,
        )

        buildings_meta: dict[str, Any] = {}
        for bk, binfo in bmap.items():
            b_scale = self.compute_axis_scale(
                bk,
                {kk: float(vv) for kk, vv in (binfo.get("digits_pt") or {}).items()},
                {kk: float(vv) for kk, vv in (binfo.get("letters_pt") or {}).items()},
            )
            buildings_meta[bk] = {
                "rotation_deg": int(binfo.get("rotation_deg", 0)),
                "digits_pt": binfo.get("digits_pt", {}),
                "letters_pt": binfo.get("letters_pt", {}),
                "k_mm_per_pt": round(b_scale.mm_per_pt, 6) if b_scale.mm_per_pt else None,
            }

        return SheetCoordBind(
            page=page_number,
            volume=volume,
            primary_building=primary_key,
            buildings=tuple(bkeys),
            rotation_deg=rot,
            axes=axes,
            frame=frame,
            window=(x0, y0, x1, y1),
            scale=scale,
            buildings_meta=buildings_meta,
        )


def load_coord_base(path: Path | None) -> CoordinateBase | None:
    if path is None:
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MonolithError("coord_base_invalid", f"не читается координатная база: {exc}") from exc
    schema = raw.get("schema") if isinstance(raw, dict) else None
    if not isinstance(raw, dict) or not isinstance(schema, str) or not schema.endswith(
        COORD_BASE_SCHEMA_SUFFIX
    ):
        raise MonolithError(
            "coord_base_invalid",
            f"координатная база: ожидалась schema *."
            f"{COORD_BASE_SCHEMA_SUFFIX!r}",
        )
    return CoordinateBase(path, raw)
