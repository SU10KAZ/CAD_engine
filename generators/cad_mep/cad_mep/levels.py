"""Вертикальные отметки трасс под потолком коридора: от низа плиты, два яруса.

Отметка этажа — чистый пол. Низ плиты следующего этажа = пол + высота этажа − конструкция пола −
толщина плиты; либо пол + чистая высота по разрезу (--clear-height-mm): тогда пол и плиту по
отдельности не знаем, толщина плиты и конструкция пола — null. Порядок сетей от плиты вниз
(решение владельца 2026-11-16): ярус 1 (у плиты) — вода В1, Т3, Т4 и узел учёта воды при
meter_place = corridor_ceiling; ярус 2 — пожарка (АУП, ВПВ, ПК); между ярусами не менее 50 мм в
свету. Вентиляция и ДП выше воды, фреон ниже пожарки — их разводит layering.py. Отопление (в стяжке)
и узел учёта в квартире (meter_place = apartment_wall) сюда не входят: их отметки — от пола
(z_heat_mm, z_meter_mm).

Подвесной потолок коридора: высота от чистого пола по проекту (--ceiling-height-mm, 2000–4500);
не задана — ceiling_height_mm из params как допущение с замечанием ceiling_height_assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

from cad_mep.errors import MepError
from cad_mep.issues import Issue
from cad_mep.params import Params

SLAB_MIN_MM = 100
SLAB_MAX_MM = 600
CLEAR_MIN_MM = 1500
CLEAR_MAX_MM = 6000
CEILING_MIN_MM = 2000
CEILING_MAX_MM = 4500


@dataclass(frozen=True)
class Levels:
    """Абсолютные отметки, мм."""

    floor_mm: float
    height_mm: float
    slab_thickness_mm: float | None  # None — задана чистая высота по разрезу
    slab_source: str  # operator | assumed | section
    floor_finish_mm: float | None  # None — задана чистая высота по разрезу
    slab_bottom_mm: float
    ceiling_mm: float
    ceiling_source: str  # project | assumed
    tier1_mm: float
    tier2_mm: float
    pipe_half_mm: float
    # низ габарита воздуховода и короба фреона (абсолютные отметки) и запас до потолка
    vent_low_mm: float
    ac_low_mm: float
    ceiling_clear_mm: float

    @property
    def clear_height_mm(self) -> float:
        """Чистый пол — низ плиты."""
        return self.slab_bottom_mm - self.floor_mm

    @property
    def clear_height_source(self) -> str:
        """section — задана по разрезу; derived — выведена из высоты этажа, пола и плиты."""
        return "section" if self.slab_source == "section" else "derived"

    def issues(self) -> list[Issue]:
        """Замечания по толщине плиты и запасу высоты над потолком; расчёт не прерывают."""
        out: list[Issue] = []
        if self.slab_source == "assumed" and self.slab_thickness_mm is not None:
            out.append(
                Issue(
                    "slab_thickness_assumed",
                    f"Толщина плиты не задана, принято {self.slab_thickness_mm:.0f} мм "
                    "по умолчанию — уточните по КР",
                )
            )
        if self.ceiling_source == "assumed":
            out.append(
                Issue(
                    "ceiling_height_assumed",
                    "Высота подвесного потолка коридора не задана по проекту, принято "
                    f"{self.ceiling_mm - self.floor_mm:.0f} мм от чистого пола — "
                    "уточните по ПЗ АР, разрезам или ведомости отделки",
                )
            )
        if (
            self.tier2_mm - self.pipe_half_mm < self.ceiling_mm
            or self.tier1_mm >= self.slab_bottom_mm
        ):
            out.append(
                Issue(
                    "ceiling_space_insufficient",
                    "Над потолком коридора не хватает места для трасс: "
                    f"низ плиты {self.slab_bottom_mm - self.floor_mm:.0f} мм, "
                    f"потолок {self.ceiling_mm - self.floor_mm:.0f} мм, "
                    f"ярус 1 {self.tier1_mm - self.floor_mm:.0f} мм, "
                    f"ярус 2 {self.tier2_mm - self.floor_mm:.0f} мм "
                    f"(отметки от чистого пола, полугабарит трубы {self.pipe_half_mm:.0f} мм)",
                )
            )
        if self.vent_low_mm < self.ceiling_mm + self.ceiling_clear_mm:
            out.append(self._below_ceiling("воздуховода", self.vent_low_mm))
        if self.ac_low_mm < self.ceiling_mm + self.ceiling_clear_mm:
            out.append(self._below_ceiling("короба фреона", self.ac_low_mm))
        return out

    def _below_ceiling(self, what: str, low_mm: float) -> Issue:
        return Issue(
            "duct_below_ceiling",
            f"Низ габарита {what} {low_mm - self.floor_mm:.0f} мм от чистого пола — ниже потолка "
            f"коридора {self.ceiling_mm - self.floor_mm:.0f} мм плюс запас "
            f"{self.ceiling_clear_mm:.0f} мм",
        )


def validate_slab(slab_thickness_mm: int | None) -> None:
    if slab_thickness_mm is not None and not (SLAB_MIN_MM <= slab_thickness_mm <= SLAB_MAX_MM):
        raise MepError(
            "slab_thickness_invalid",
            f"толщина плиты {slab_thickness_mm} мм вне {SLAB_MIN_MM}…{SLAB_MAX_MM}",
        )


def validate_clear(clear_height_mm: int | None, slab_thickness_mm: int | None) -> None:
    if clear_height_mm is None:
        return
    if not (CLEAR_MIN_MM <= clear_height_mm <= CLEAR_MAX_MM):
        raise MepError(
            "clear_height_invalid",
            f"чистая высота {clear_height_mm} мм вне {CLEAR_MIN_MM}…{CLEAR_MAX_MM}",
        )
    if slab_thickness_mm is not None:
        raise MepError(
            "levels_conflict",
            "чистая высота по разрезу (--clear-height-mm) и толщина плиты (--slab-thickness-mm) "
            "задаются взаимоисключающе: разрез не делит пол и плиту",
        )


def validate_ceiling(ceiling_height_mm: int | None) -> None:
    if ceiling_height_mm is not None and not (
        CEILING_MIN_MM <= ceiling_height_mm <= CEILING_MAX_MM
    ):
        raise MepError(
            "ceiling_height_invalid",
            f"высота потолка {ceiling_height_mm} мм вне {CEILING_MIN_MM}…{CEILING_MAX_MM}",
        )


def compute(
    params: Params,
    floor_mm: float,
    height_mm: float,
    slab_thickness_mm: float | None,
    clear_height_mm: float | None = None,
    ceiling_height_mm: float | None = None,
) -> Levels:
    """Единственное место расчёта отметок: Planner, candidate и routes3d берут их отсюда."""
    slab: float | None
    finish: float | None
    if clear_height_mm is not None:
        slab, finish, source = None, None, "section"
        bottom = floor_mm + clear_height_mm
    else:
        slab = params.num("slab_thickness_mm") if slab_thickness_mm is None else slab_thickness_mm
        finish = params.num("floor_finish_mm")
        source = "assumed" if slab_thickness_mm is None else "operator"
        bottom = floor_mm + height_mm - finish - slab
    return Levels(
        floor_mm=floor_mm,
        height_mm=height_mm,
        slab_thickness_mm=slab,
        slab_source=source,
        floor_finish_mm=finish,
        slab_bottom_mm=bottom,
        ceiling_mm=floor_mm
        + (params.num("ceiling_height_mm") if ceiling_height_mm is None else ceiling_height_mm),
        ceiling_source="assumed" if ceiling_height_mm is None else "project",
        tier1_mm=bottom - params.num("tier1_below_slab_mm"),
        tier2_mm=bottom - params.num("tier2_below_slab_mm"),
        pipe_half_mm=params.num("tier_pipe_half_mm"),
        vent_low_mm=bottom
        - params.num("vent_axis_below_slab_mm")
        - params.num("vent_duct_h_mm") / 2,
        ac_low_mm=bottom
        - params.num("ac_axis_below_slab_mm")
        - params.num_map("layer_envelope_mm")["M-KV-FR"] / 2,
        ceiling_clear_mm=params.num("ceiling_clear_above_mm"),
    )
