"""Векторный зонд тома КР и подготовка пакета для ИИ-калибровщика `volume_profile.v1`.

Вместо ручной подгонки `params/v1.json` под новый объект зонд за <2 с снимает паспорт
векторных примитивов с 1–3 опорных листов (вертикали, плита, фундамент), строит
детерминированный черновик `volume_profile.draft.json` (валидный сразу, без LLM) и формирует
компактный пакет (JSON-зонд + превью PNG + промт) для одного вызова ИИ-калибровщика на весь том.
"""

from __future__ import annotations

import collections
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pymupdf

from cad_monolith import page_cache
from cad_monolith.axes import GOST_AXIS_LETTERS, PlanNotFoundError, locate_plan
from cad_monolith.errors import MonolithError
from cad_monolith.params import Params, load_params
from cad_monolith.pipeline import sha256_file, sheet_kind
from cad_monolith.profile import (
    PROFILE_ALLOWED_KEYS,
    PROFILE_OPTIONAL_HINTS,
    PROFILE_SCHEMA,
    validate_profile,
)
from cad_monolith.scale import STATUS_UNCONFIRMED, ScaleInfo, printed_scale_check

PROBE_SCHEMA: Final = "cad_monolith.volume_probe.v1"

# Общие регулярки для разведки форматов подписей толщин и марок на неизвестном томе КР.
_THICKNESS_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    ("t=", r"^t=(\d{2,4})$"),
    ("h=", r"^h=(\d{2,4})$"),
    ("H=", r"^H=(\d{2,4})$"),
    ("δ=", r"^[δб]=(\d{2,4})$"),
    ("t ", r"^t\s*=\s*(\d{2,4})$"),
)
_CONCRETE_RE: Final = re.compile(r"^[BВ]\d{2}(?:[.,]\d)?$")
_MARK_RE: Final = re.compile(r"^(?:См|Км|Пм|Бм|Пл|Дм|Фм)[-–]?\d+[а-яА-Яa-zA-Z]?$")

# Расширенные синонимы заголовков листов КР, которые встречаются у разных КБ,
# но отсутствуют в базовом `params/v1.json`.
_EXTRA_TITLE_KIND: Final[dict[str, str]] = {
    "плиты перекрытия": "horizontal",
    "плит перекрытия": "horizontal",
    "плиты покрытия": "horizontal",
    "перекрытия": "horizontal",
    "стен и колонн": "vertical",
    "колонн и стен": "vertical",
    "вертикальных элементов": "vertical",
}


def _detect_kind_extended(
    page: pymupdf.Page, p: Params
) -> tuple[str | None, str | None, str | None]:
    """Определяет тип листа: сначала базовым `sheet_kind`, затем по расширенным синонимам КР.
    Возвращает `(kind, title, matched_extra_phrase)`.
    """
    kind, title = sheet_kind(page, p)
    if kind is not None:
        return kind, title, None
    extra_alts = "|".join(re.escape(k) for k in _EXTRA_TITLE_KIND)
    rx = re.compile(rf"(?:Схема расположения|План|план)\s+({extra_alts})", re.IGNORECASE)
    cands: list[tuple[float, str, str]] = []
    for b in page_cache.blocks(page):
        for line in b.get("lines", []):
            spans = line["spans"]
            if not spans:
                continue
            t = "".join(s["text"] for s in spans).strip()
            size = max(s["size"] for s in spans)
            m = rx.search(t)
            if m:
                cands.append((size, t, m.group(1).lower()))
    if not cands:
        return None, None, None
    _, best_title, phrase = max(cands)
    return _EXTRA_TITLE_KIND.get(phrase), best_title, phrase


def _select_sample_pages(doc: pymupdf.Document, p: Params, max_pages: int = 3) -> list[int]:
    """Выбирает до 3 опорных листов тома (vertical, horizontal, foundation)."""
    by_kind: dict[str, int] = {}
    fallback: list[int] = []
    for n in range(1, doc.page_count + 1):
        kind, _, _ = _detect_kind_extended(doc[n - 1], p)
        if kind is not None and kind not in by_kind:
            by_kind[kind] = n
        elif kind is not None and len(fallback) < max_pages:
            fallback.append(n)
    picked = [by_kind[k] for k in ("vertical", "horizontal", "foundation") if k in by_kind]
    for n in fallback:
        if len(picked) >= max_pages:
            break
        if n not in picked:
            picked.append(n)
    if not picked and doc.page_count > 0:
        picked = list(range(1, min(doc.page_count, max_pages) + 1))
    return picked


def _probe_page(page: pymupdf.Page, number: int, p: Params) -> dict[str, Any]:
    kind, title, extra_phrase = _detect_kind_extended(page, p)
    dummy_scale = ScaleInfo(STATUS_UNCONFIRMED, None, None, None, "probe")
    printed = printed_scale_check(page, dummy_scale, p)

    axes_info: dict[str, Any] = {"found": False}
    win: tuple[float, float, float, float] = (
        0.0,
        0.0,
        float(page.rect.width),
        float(page.rect.height),
    )
    try:
        ax, win, plan_info = locate_plan(page, p)
        axes_info = {
            "found": True,
            "digits": sorted(ax.x_by_num),
            "letters": sorted(
                ax.y_by_let,
                key=lambda ch: (
                    GOST_AXIS_LETTERS.index(ch)
                    if ch in GOST_AXIS_LETTERS
                    else len(GOST_AXIS_LETTERS)
                ),
            ),
            "window_pt": [round(v, 1) for v in win],
            "plan": plan_info,
        }
    except PlanNotFoundError as exc:
        axes_info = {"found": False, "reason": str(exc)}

    drawings = page_cache.drawings(page, extended=True)
    pen_total: dict[float, float] = collections.defaultdict(float)
    pen_ortho: dict[float, float] = collections.defaultdict(float)
    pen_count: collections.Counter[float] = collections.Counter()
    hatch_sig: collections.Counter[tuple[float, int, tuple[float, ...]]] = collections.Counter()
    fill_colors: collections.Counter[tuple[float, ...]] = collections.Counter()
    fill_area: dict[tuple[float, ...], float] = collections.defaultdict(float)

    for d in drawings:
        dtype = d["type"]
        if dtype == "s":
            w = round(float(d.get("width") or 0.0), 2)
            col = tuple(round(float(c), 2) for c in (d.get("color") or (0.0, 0.0, 0.0)))
            for it in d["items"]:
                if it[0] == "l":
                    a, b = it[1], it[2]
                    mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
                    if not (win[0] <= mx <= win[2] and win[1] <= my <= win[3]):
                        continue
                    length = math.hypot(b.x - a.x, b.y - a.y)
                    if length < 0.2:
                        continue
                    pen_total[w] += length
                    pen_count[w] += 1
                    ang = round(math.degrees(math.atan2(b.y - a.y, b.x - a.x)) % 180)
                    if ang in (0, 90, 180):
                        pen_ortho[w] += length
                    elif length < p.num("hatch_len_max_pt") and w <= max(
                        p.num("hatch_pen_max"), 0.5
                    ):
                        hatch_sig[(w, ang, col)] += 1
                elif it[0] == "re":
                    r = it[1]
                    cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                    if not (win[0] <= cx <= win[2] and win[1] <= cy <= win[3]):
                        continue
                    perim = 2.0 * (abs(r.width) + abs(r.height))
                    if perim < 0.4:
                        continue
                    pen_total[w] += perim
                    pen_ortho[w] += perim
                    pen_count[w] += 4
        elif dtype in ("f", "fs") and d.get("fill") is not None:
            rect = d.get("rect")
            if rect is None:
                continue
            cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
            if not (win[0] <= cx <= win[2] and win[1] <= cy <= win[3]):
                continue
            fcol = tuple(round(float(c), 2) for c in d["fill"])
            if fcol == (1.0, 1.0, 1.0):
                continue
            area = max(0.0, float(rect.width) * float(rect.height))
            fill_colors[fcol] += 1
            fill_area[fcol] += area

    top_pens = [
        {
            "pen_pt": w,
            "total_len_pt": round(tot, 1),
            "ortho_ratio": round(pen_ortho[w] / tot, 3) if tot > 0 else 0.0,
            "segments": pen_count[w],
        }
        for w, tot in sorted(pen_total.items(), key=lambda kv: -kv[1])[:10]
    ]
    top_hatches = [
        {"pen_pt": w, "angle_deg": ang, "color": list(col), "count": cnt}
        for (w, ang, col), cnt in hatch_sig.most_common(10)
    ]
    top_fills = [
        {"color": list(col), "count": cnt, "bbox_area_pt2": round(fill_area[col], 1)}
        for col, cnt in fill_colors.most_common(10)
    ]

    words_in_win = [
        str(w[4])
        for w in page_cache.words(page)
        if win[0] <= (w[0] + w[2]) / 2 <= win[2] and win[1] <= (w[1] + w[3]) / 2 <= win[3]
    ]
    thickness_hits: dict[str, list[str]] = {}
    for label, rx_str in _THICKNESS_PATTERNS:
        rx = re.compile(rx_str)
        matched = sorted({t for t in words_in_win if rx.fullmatch(t)})[:8]
        if matched:
            thickness_hits[label] = matched
    concrete_hits = sorted({t for t in words_in_win if _CONCRETE_RE.fullmatch(t)})[:8]
    mark_hits = sorted({t for t in words_in_win if _MARK_RE.fullmatch(t)})[:12]

    return {
        "page": number,
        "kind": kind,
        "title": title,
        "extra_title_phrase": extra_phrase,
        "page_size_pt": [round(float(page.rect.width), 1), round(float(page.rect.height), 1)],
        "printed_denominators": printed["printed_denominators"],
        "axes": axes_info,
        "top_pens": top_pens,
        "top_hatches": top_hatches,
        "top_fills": top_fills,
        "text_samples": {
            "thickness": thickness_hits,
            "concrete": concrete_hits,
            "marks": mark_hits,
        },
    }


def draft_profile_from_probe(probe: dict[str, Any], base: Params, name: str) -> dict[str, Any]:
    """Строит детерминированный, валидный черновик `volume_profile.v1` из векторного зонда."""
    overrides: dict[str, Any] = {}
    hints: dict[str, float] = {}

    all_letters: list[str] = []
    min_digits: int | None = None
    min_letters: int | None = None
    max_digit_val: int = 0
    thickness_counter: collections.Counter[str] = collections.Counter()
    extra_phrases: dict[str, str] = {}
    slab_shades: list[int] = []

    for sp in probe["pages"]:
        ep = sp.get("extra_title_phrase")
        if ep and sp.get("kind"):
            extra_phrases[str(ep)] = str(sp["kind"])
        ax = sp["axes"]
        if ax.get("found"):
            digits = ax["digits"]
            letters = ax["letters"]
            if digits:
                min_digits = len(digits) if min_digits is None else min(min_digits, len(digits))
                max_digit_val = max(max_digit_val, max(digits))
            if letters:
                min_letters = (
                    len(letters) if min_letters is None else min(min_letters, len(letters))
                )
                for ch in letters:
                    if ch not in all_letters:
                        all_letters.append(ch)
        for prefix, samples in sp["text_samples"]["thickness"].items():
            thickness_counter[prefix] += len(samples)

        if sp["kind"] == "vertical" and sp["top_hatches"]:
            # Берём подсказку штриховки только если это выраженная косая штриховка
            # (не случайные выноски на листе с заливками/легендой).
            top_h = sp["top_hatches"][0]
            ang = float(top_h["angle_deg"])
            is_diag_hatch = any(
                abs(ang - std) <= 5.0 for std in (30.0, 45.0, 60.0, 120.0, 135.0, 150.0)
            )
            if int(top_h["count"]) >= 12 and is_diag_hatch:
                hints["hatch_target_angle_deg"] = ang
                hints["hatch_target_pen_pt"] = float(top_h["pen_pt"])
                if float(top_h["pen_pt"]) >= base.num("hatch_pen_max"):
                    overrides["hatch_pen_max"] = round(float(top_h["pen_pt"]) + 0.08, 2)

        if sp["kind"] == "horizontal" and sp["top_pens"]:
            # Только доминирующий нейтральный фон нескольких планов. Конкурирующие
            # тона, образцы легенды и штриховка не задают палитру всего тома.
            fills = sorted(
                (
                    (float(f["bbox_area_pt2"]), round(255 * f["color"][0]))
                    for f in sp.get("top_fills", [])
                    if f["color"] and max(f["color"]) - min(f["color"]) <= .01
                    and .60 <= f["color"][0] <= .96
                ),
                reverse=True,
            )
            if fills and sp.get("page_size_pt"):
                width, height = sp["page_size_pt"]
                area, tone = fills[0]
                if area >= width * height * .1 and area > 4 * sum(a for a, _ in fills[1:]):
                    slab_shades.append(tone)
            # Контур плиты: наиболее заметные толстые ортогональные перья (>= 0.45 pt).
            thick_ortho = [
                (float(pen["pen_pt"]), float(pen["total_len_pt"]))
                for pen in sp["top_pens"]
                if float(pen["pen_pt"]) >= 0.45 and float(pen["ortho_ratio"]) >= 0.7
            ]
            if thick_ortho:
                base_primary = set(base.nums("slab_pens_primary"))
                chosen_pens = [w for w, _ in thick_ortho[:2]]
                if not (set(chosen_pens) & base_primary):
                    overrides["slab_pens_primary"] = sorted(chosen_pens)
                    overrides["slab_pens_secondary"] = sorted(chosen_pens)
                    min_len = min(length for _, length in thick_ortho[:2])
                    if min_len <= base.num("slab_pen_probe_len_pt"):
                        overrides["slab_pen_probe_len_pt"] = round(max(10.0, min_len * 0.25), 1)

    if (
        len(slab_shades) >= 2
        and max(slab_shades) - min(slab_shades) <= 5
        and (max(slab_shades) < 205 or min(slab_shades) > 243)
    ):
        hints["slab_gray_min"] = min(slab_shades) - 5
        hints["slab_gray_max"] = max(slab_shades) + 5
    if all_letters:
        ordered = [ch for ch in GOST_AXIS_LETTERS if ch in all_letters] + [
            ch for ch in all_letters if ch not in GOST_AXIS_LETTERS
        ]
        overrides["axis_letters"] = "".join(ordered)
    if min_digits is not None and min_digits < base.count("axis_digit_row_min"):
        overrides["axis_digit_row_min"] = max(3, min_digits)
    if min_letters is not None and min_letters < base.count("axis_letter_col_min"):
        overrides["axis_letter_col_min"] = max(3, min_letters)
    if max_digit_val > base.count("axis_digit_max"):
        overrides["axis_digit_max"] = max_digit_val + 4

    if thickness_counter:
        best_prefix = thickness_counter.most_common(1)[0][0]
        rx_map = dict(_THICKNESS_PATTERNS)
        if best_prefix != "t=" and best_prefix in rx_map:
            overrides["label_t_regex"] = rx_map[best_prefix]

    if extra_phrases:
        merged_kind = dict(base.mapping("title_kind"))
        merged_kind.update(extra_phrases)
        alts = "|".join(re.escape(k) for k in sorted(merged_kind, key=len, reverse=True))
        overrides["title_kind"] = merged_kind
        overrides["title_regex"] = rf"(?:Схема расположения|План|план)\s+({alts})"

    draft: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "name": name,
        "source": "auto_probe",
        "overrides": overrides,
        "hints": hints,
    }
    # Самопроверка схемой перед возвратом.
    validate_profile(draft, base)
    return draft


def build_ai_calibration_prompt(probe: dict[str, Any], draft: dict[str, Any]) -> str:
    """Компактный промт для 1 вызова ИИ-калибровщика (Opus 5.5 / Gemini) по новому тому КР."""
    allowed = ", ".join(sorted(PROFILE_ALLOWED_KEYS))
    hints = ", ".join(sorted(PROFILE_OPTIONAL_HINTS))
    return (
        "Ты калибруешь профиль стиля тома КР для детерминированного генератора cad_monolith.\n"
        "НЕ вычисляй геометрию, длины, площади и объёмы — только сопоставь векторные сигнатуры\n"
        "опорных листов (оси, перья контуров плит, штриховку монолита, форматы подписей).\n\n"
        "Вход:\n"
        "1. volume_probe.json — векторная сводка опорных листов (перья, штриховки, оси).\n"
        "2. preview_pN.png — растровые превью опорных листов для визуальной проверки.\n"
        "3. volume_profile.draft.json — автоматический черновик профиля.\n\n"
        f"Разрешённые ключи overrides: {allowed}\n"
        f"Разрешённые ключи hints: {hints}\n\n"
        "Верни ТОЛЬКО валидный JSON по схеме:\n"
        "{\n"
        f'  "schema": "{PROFILE_SCHEMA}",\n'
        f'  "name": "{draft["name"]}",\n'
        '  "source": "ai_calibrated",\n'
        '  "overrides": { ... только ключи, отличающиеся от базового params/v1.json ... },\n'
        '  "hints": { "hatch_target_angle_deg": ..., "hatch_target_pen_pt": ... }\n'
        "}\n\n"
        "Краткая сводка зонда:\n" + json.dumps(probe["pages"], ensure_ascii=False, indent=1) + "\n"
    )


def probe_volume(
    pdf: Path,
    sample_pages: Sequence[int] | None = None,
    params_path: Path | None = None,
    out_dir: Path | None = None,
    profile_name: str | None = None,
    render_previews: bool = True,
) -> dict[str, Any]:
    """Запускает зонд по опорным листам тома КР и (опционально) сохраняет пакет калибровки."""
    base = load_params(params_path)
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise MonolithError("pdf_unreadable", f"PDF не открывается: {exc}") from exc

    try:
        if sample_pages is None:
            picked = _select_sample_pages(doc, base)
        else:
            bad = [n for n in sample_pages if not 1 <= n <= doc.page_count]
            if bad:
                raise MonolithError(
                    "bad_page", f"в PDF нет страниц с номерами {bad} (нумерация с 1)"
                )
            picked = list(dict.fromkeys(sample_pages))

        page_probes = [_probe_page(doc[n - 1], n, base) for n in picked]
        probe: dict[str, Any] = {
            "schema": PROBE_SCHEMA,
            "pdf_sha256": sha256_file(pdf),
            "sample_pages": picked,
            "pages": page_probes,
        }
        name = profile_name or pdf.stem
        draft = draft_profile_from_probe(probe, base, name=name)
        prompt = build_ai_calibration_prompt(probe, draft)

        preview_files: list[str] = []
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "volume_probe.json").write_text(
                json.dumps(probe, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
            (out_dir / "volume_profile.draft.json").write_text(
                json.dumps(draft, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
            (out_dir / "ai_calibrate_prompt.txt").write_text(prompt, encoding="utf-8")
            if render_previews:
                mat = pymupdf.Matrix(120 / 72, 120 / 72)
                for n in picked:
                    fname = f"preview_p{n}.png"
                    doc[n - 1].get_pixmap(matrix=mat, alpha=False).save(str(out_dir / fname))
                    preview_files.append(fname)
    finally:
        doc.close()

    return {
        "probe": probe,
        "draft_profile": draft,
        "preview_files": preview_files,
    }
