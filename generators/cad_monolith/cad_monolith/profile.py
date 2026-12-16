"""Профиль стиля тома КР (`volume_profile.v1`): компактный слой поверх `params/v1.json`.

Отделяет параметры оформления конкретного проектного тома (оси, перья контуров, штриховки,
форматы подписей) от алгоритмических инвариантов генератора. Профиль генерируется 1 раз на том
(детерминированным зондом или ИИ-калибровщиком), валидируется по белому списку ключей и типам
и фиксируется в результате по `sha256`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from cad_monolith.errors import MonolithError
from cad_monolith.params import Entry, JsonValue, Params, canonical_sha256

PROFILE_SCHEMA: Final = "cad_monolith.volume_profile.v1"

# Белый список ключей `params/v1.json`, которые разрешено переопределять профилем тома.
# Геометрические инварианты (допуски, правила двойного счёта, номиналы) сюда не входят.
PROFILE_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        # Оси и окно плана
        "axis_letters",
        "axis_digit_max",
        "axis_digit_row_min",
        "axis_letter_col_min",
        "plan_window_left_pt",
        "plan_window_right_letters_pt",
        "plan_window_right_digits_pt",
        "plan_window_bottom_pt",
        "two_plans_gap_pt",
        # Заголовки и подписи
        "title_regex",
        "title_kind",
        "title_elev_regex",
        "label_t_regex",
        "label_concrete_regex",
        # Вертикали: штриховка и контур
        "hatch_len_max_pt",
        "hatch_pen_max",
        "hatch_angle_tol_deg",
        # Плиты: перья контура
        "slab_pens_primary",
        "slab_pens_secondary",
        "slab_pen_probe_len_pt",
    }
)

# Опциональные подсказки профиля, которых нет в базовом v1.json (используются адресно в парсере).
PROFILE_OPTIONAL_HINTS: Final[frozenset[str]] = frozenset(
    {
        "hatch_target_angle_deg",
        "hatch_target_pen_pt",
        "slab_gray_min",
        "slab_gray_max",
        "slab_chroma",
    }
)

_REGEX_KEYS: Final[frozenset[str]] = frozenset(
    {"title_regex", "title_elev_regex", "label_t_regex", "label_concrete_regex"}
)


@dataclass(frozen=True)
class VolumeProfileMeta:
    """Метаданные применённого профиля тома для записи в monolith_pages.json."""

    schema: str
    name: str
    source: str
    sha256: str
    overridden_keys: tuple[str, ...]
    hints: dict[str, float]

    def out(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "name": self.name,
            "source": self.source,
            "sha256": self.sha256,
            "overridden_keys": list(self.overridden_keys),
            "hints": dict(self.hints),
        }


def _check_same_kind(key: str, new_val: Any, base_val: JsonValue) -> None:
    if isinstance(base_val, bool):
        if not isinstance(new_val, bool):
            raise MonolithError("profile_invalid", f"ключ {key}: ожидался bool")
    elif isinstance(base_val, int | float):
        if isinstance(new_val, bool) or not isinstance(new_val, int | float):
            raise MonolithError("profile_invalid", f"ключ {key}: ожидалось число")
    elif isinstance(base_val, str):
        if not isinstance(new_val, str) or not new_val:
            raise MonolithError("profile_invalid", f"ключ {key}: ожидалась непустая строка")
        if key in _REGEX_KEYS:
            try:
                re.compile(new_val)
            except re.error as exc:
                raise MonolithError(
                    "profile_invalid", f"ключ {key}: неверный regex ({exc})"
                ) from exc
    elif isinstance(base_val, list):
        if not isinstance(new_val, list) or not new_val:
            raise MonolithError("profile_invalid", f"ключ {key}: ожидался непустой список")
        if all(isinstance(x, int | float) and not isinstance(x, bool) for x in base_val):
            if any(isinstance(x, bool) or not isinstance(x, int | float) for x in new_val):
                raise MonolithError("profile_invalid", f"ключ {key}: ожидался список чисел")
        elif all(isinstance(x, str) for x in base_val) and any(
            not isinstance(x, str) for x in new_val
        ):
            raise MonolithError("profile_invalid", f"ключ {key}: ожидался список строк")
    elif isinstance(base_val, dict) and (
        not isinstance(new_val, dict)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in new_val.items())
    ):
        raise MonolithError("profile_invalid", f"ключ {key}: ожидался словарь строк")


def validate_profile(
    raw: object, base: Params
) -> tuple[dict[str, JsonValue], dict[str, float], str, str]:
    """Проверяет JSON профиля тома. Возвращает (overrides, hints, name, source)."""
    if not isinstance(raw, dict):
        raise MonolithError("profile_invalid", "профиль тома: ожидался JSON-объект")
    if raw.get("schema") != PROFILE_SCHEMA:
        raise MonolithError(
            "profile_invalid",
            f"профиль тома: ожидалась schema={PROFILE_SCHEMA!r}, получено {raw.get('schema')!r}",
        )
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise MonolithError("profile_invalid", "профиль тома: требуется непустое поле name")
    source = raw.get("source", "manual")
    if source not in ("auto_probe", "ai_calibrated", "manual"):
        raise MonolithError(
            "profile_invalid",
            f"профиль тома: неверный source={source!r} (auto_probe | ai_calibrated | manual)",
        )
    overrides_raw = raw.get("overrides", {})
    if not isinstance(overrides_raw, dict):
        raise MonolithError("profile_invalid", "профиль тома: overrides должен быть объектом")

    overrides: dict[str, JsonValue] = {}
    for key, val in overrides_raw.items():
        if key not in PROFILE_ALLOWED_KEYS:
            raise MonolithError(
                "profile_invalid",
                f"профиль тома: ключ {key!r} не разрешён для переопределения профилем",
            )
        base_entry = base.entry(key)
        _check_same_kind(key, val, base_entry.value)
        overrides[key] = val

    hints_raw = raw.get("hints", {})
    if not isinstance(hints_raw, dict):
        raise MonolithError("profile_invalid", "профиль тома: hints должен быть объектом")
    hints: dict[str, float] = {}
    for key, val in hints_raw.items():
        if key not in PROFILE_OPTIONAL_HINTS:
            raise MonolithError(
                "profile_invalid",
                f"профиль тома: неизвестная подсказка {key!r}",
            )
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(val):
            raise MonolithError("profile_invalid", f"подсказка {key}: ожидалось число")
        if key.startswith("slab_") and (not 0 <= val <= 255 or int(val) != val):
            raise MonolithError("profile_invalid", f"подсказка {key}: ожидался канал 0…255")
        hints[key] = float(val)

    if not 0 < hints.get("slab_gray_min", 205) < hints.get("slab_gray_max", 243) < 255:
        raise MonolithError("profile_invalid", "неверный диапазон заливки плиты")
    return overrides, hints, name.strip(), str(source)


def apply_profile(
    base: Params, profile_path: Path | None
) -> tuple[Params, VolumeProfileMeta | None]:
    """Применяет `volume_profile.json` поверх базовых параметров `Params`."""
    if profile_path is None:
        return base, None
    try:
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MonolithError("profile_invalid", f"не читается профиль тома: {exc}") from exc

    overrides, hints, name, source = validate_profile(raw, base)
    merged = base.copy_entries()
    for key, val in overrides.items():
        orig = merged[key]
        merged[key] = Entry(
            value=val,
            unit=orig.unit,
            source="observed",
            status="confirmed" if source == "manual" else "assumption",
            note=f"{orig.note} [profile:{name}]",
        )
    profile_sha = canonical_sha256(raw)
    meta = VolumeProfileMeta(
        schema=PROFILE_SCHEMA,
        name=name,
        source=source,
        sha256=profile_sha,
        overridden_keys=tuple(sorted(overrides)),
        hints=hints,
    )
    new_params = Params(merged, base.sha256, base.version, hints=hints)
    return new_params, meta
