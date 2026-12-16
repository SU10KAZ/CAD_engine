"""Масштаб листа — только из внешнего файла масштаба движка (`Масштаб.json`, ADR-0045 и ADR-0057).

Правило приёма то же, что у разрезов и трасс движка: `mm_per_pdf_point_fitted` положителен,
источник — размерные цепочки или сетка осей, статус — `dimension_checks_passed`. Своего подбора
масштаба нет; надпись «М 1:NN» не источник, а поле проверки (`printed_scale_check`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from cad_monolith import page_cache
from cad_monolith.params import Params

STATUS_CONFIRMED = "confirmed"
STATUS_UNCONFIRMED = "unconfirmed"
PT_PER_INCH = 72.0
MM_PER_INCH = 25.4


@dataclass(frozen=True)
class ScaleInfo:
    """Масштаб страницы: `mm_per_pt` задан только у подтверждённого."""

    status: str
    mm_per_pt: float | None
    source: str | None
    engine_status: str | None
    reason: str | None
    file_sha256: str | None = None

    @property
    def confirmed(self) -> bool:
        return self.status == STATUS_CONFIRMED and self.mm_per_pt is not None

    def out(self) -> dict[str, object]:
        return {
            "status": self.status,
            "mm_per_pt": self.mm_per_pt,
            "source": self.source,
            "engine_status": self.engine_status,
            "reason": self.reason,
            "file_sha256": self.file_sha256,
        }


def _unconfirmed(
    reason: str,
    source: str | None = None,
    status: str | None = None,
    digest: str | None = None,
) -> ScaleInfo:
    return ScaleInfo(STATUS_UNCONFIRMED, None, source, status, reason, digest)


def _positive(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value > 0 and math.isfinite(value) else None


def load_scale(path: Path | None, p: Params) -> ScaleInfo:
    """Читает файл масштаба страницы; нет файла или масштаб не подтверждён — `unconfirmed`."""
    if path is None:
        return _unconfirmed("файл масштаба для страницы не передан")
    try:
        blob = path.read_bytes()
        raw = json.loads(blob.decode("utf-8"))
    except (OSError, ValueError) as exc:
        return _unconfirmed(f"файл масштаба не читается: {exc}")
    digest = hashlib.sha256(blob).hexdigest()
    if not isinstance(raw, dict):
        return _unconfirmed("файл масштаба: ожидался объект", digest=digest)
    source = raw.get("source") if isinstance(raw.get("source"), str) else None
    status = raw.get("status") if isinstance(raw.get("status"), str) else None
    fitted = _positive(raw.get("mm_per_pdf_point_fitted"))
    if fitted is None:
        grid = raw.get("axis_grid")
        why = grid.get("reason") if isinstance(grid, dict) else None
        note = f" (сетка осей: {why})" if isinstance(why, str) and why else ""
        return _unconfirmed(
            f"нет положительного mm_per_pdf_point_fitted{note}", source, status, digest
        )
    if source not in p.texts("scale_accepted_sources"):
        return _unconfirmed(f"источник масштаба {source!r} не принят", source, status, digest)
    if status != p.text("scale_accepted_status"):
        return _unconfirmed(f"статус масштаба {status!r} не подтверждён", source, status, digest)
    return ScaleInfo(STATUS_CONFIRMED, fitted, source, status, None, digest)


def printed_scale_check(page: pymupdf.Page, scale: ScaleInfo, p: Params) -> dict[str, object]:
    """Подписи «М 1:NN» листа против масштаба движка. Только проверка: масштаб не меняет."""
    rx = re.compile(p.text("printed_scale_regex"))
    found = sorted({int(m.group(1)) for m in rx.finditer(page_cache.text(page))})
    out: dict[str, object] = {"printed_denominators": found, "engine_denominator": None}
    if scale.mm_per_pt is None:
        out["matches_any"] = None
        return out
    den = scale.mm_per_pt * PT_PER_INCH / MM_PER_INCH
    out["engine_denominator"] = round(den, 2)
    tol = p.num("printed_scale_tolerance")
    out["matches_any"] = any(abs(den / q - 1) <= tol for q in found) if found else None
    return out
