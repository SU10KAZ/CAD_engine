"""Модель этажа для ЭОМ/СС: модель листа cad_mep, свои веса сетки, отметки, названия помещений."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cad_eom.model import Pt
from cad_eom.params import EomParams
from cad_mep.dxfin import Door
from cad_mep.labels import Labels
from cad_mep.levels import Levels
from cad_mep.params import Params
from cad_mep.rooms import Model
from cad_mep.route import RouteGrid, Tree, spt

INF = math.inf


@dataclass(frozen=True)
class Heights:
    """Отметки от чистого пола этажа, мм."""

    floor_height: float
    slab_bottom: float
    ceiling: float  # подвесной потолок МОП
    slab_thickness: float | None
    z_eo: float  # ЭО в МОП за потолком
    z_tray: float  # центр лотка СС
    z_feed_apt: float  # питающая линия в квартире по плите
    z_cond_apt: float  # гофра П16 в квартире по плите
    z_ss_apt: float  # трубы СС в квартире по плите


@dataclass(frozen=True)
class RoomRef:
    room_id: str
    name: str
    xy: Pt  # центр марки на плане


def heights(p: EomParams, lv: Levels) -> Heights:
    bottom = lv.slab_bottom_mm - lv.floor_mm
    return Heights(
        floor_height=lv.height_mm,
        slab_bottom=bottom,
        ceiling=lv.ceiling_mm - lv.floor_mm,
        slab_thickness=lv.slab_thickness_mm,
        z_eo=bottom - p.num("eo_below_slab_mm"),
        z_tray=bottom - p.num("ss_tray_below_slab_mm"),
        z_feed_apt=bottom - p.num("apt_feeder_below_slab_mm"),
        z_cond_apt=bottom - p.num("apt_conduit_below_slab_mm"),
        z_ss_apt=bottom - p.num("apt_ss_tube_below_slab_mm"),
    )


def _norm(name: str) -> str:
    return name.lower().replace(" ", "").replace(" ", "")


def has_word(name: str, words: tuple[str, ...]) -> bool:
    """Слово в названии; короткие слова (≤ 2 букв, «су») — только целым названием."""
    n = _norm(name)
    return any((w == n) if len(w) <= 2 else (w in n) for w in words)


class Site:
    def __init__(
        self,
        m: Model,
        lab: Labels,
        doors: list[Door],
        rg: RouteGrid,
        p: EomParams,
        mp: Params,
        lv: Levels,
    ) -> None:
        self.m, self.lab, self.doors, self.rg, self.p, self.mp = m, lab, doors, rg, p, mp
        self.levels = lv
        self.z = heights(p, lv)
        ys, xs = np.nonzero(rg.pas)  # порядок совпадает с нумерацией узлов rg.idx
        self.node_comp: NDArray[np.int32] = rg.comp_of[ys, xs]
        self.node_mop: NDArray[np.bool_] = rg.mop[ys, xs]
        node_d = rg.d[ys, xs]
        self.apt_of_comp = {c.id: c.apt for c in m.comps.values() if c.apt is not None}
        self.rg_eo = dataclasses.replace(rg, weight=self._lane(node_d, p.num("eo_lane_mm")))
        self.rg_ss = dataclasses.replace(rg, weight=self._lane(node_d, p.num("ss_lane_mm")))
        self._mop_only: dict[int, float] | None = None
        self._own: dict[int, dict[int, float]] = {}

    def _lane(self, d: NDArray[np.float64], lane: float) -> list[float]:
        """Вес клетки: штраф у самой стены и отклонение от своей полосы вдоль стены."""
        p = self.p
        clear = p.num("lane_wall_clear_mm")
        dev = np.clip(np.abs(d - lane) / lane, 0.0, p.num("lane_dev_cap"))
        k = np.where(self.node_mop, p.num("lane_weight_mop"), p.num("lane_weight_apt"))
        w = 1.0 + p.num("lane_wall_penalty") * np.clip((clear - d) / clear, 0.0, 1.0) + k * dev
        out: list[float] = w.astype(np.float64).tolist()
        return out

    # ---------- закрытые клетки
    def mop_only(self) -> dict[int, float]:
        """Узлы квартир закрыты: трассы МОП не заходят в квартиры."""
        if self._mop_only is None:
            owner = np.array([self.apt_of_comp.get(int(c), -1) for c in self.node_comp])
            bad = (self.node_comp > 0) & ~self.node_mop & (owner >= 0)
            self._mop_only = dict.fromkeys(np.nonzero(bad)[0].tolist(), INF)
        return self._mop_only

    def own_apt(self, apt: int) -> dict[int, float]:
        """Узлы МОП и чужих квартир закрыты: трассы внутри квартиры apt."""
        if apt not in self._own:
            owner = np.array([self.apt_of_comp.get(int(c), -1) for c in self.node_comp])
            bad = self.node_mop | ((self.node_comp > 0) & (owner != apt))
            self._own[apt] = dict.fromkeys(np.nonzero(bad)[0].tolist(), INF)
        return self._own[apt]

    def tree(
        self, rg: RouteGrid, sources: list[int], targets: set[int], extra: dict[int, float]
    ) -> Tree:
        return spt(rg, sources, targets, extra=extra)

    # ---------- помещения
    def rooms_of(self, comp: int) -> list[RoomRef]:
        """Марки помещения растра с названиями экспликации (без экспликации — название пустое)."""
        c = self.m.comps.get(comp)
        if c is None:
            return []
        out: list[RoomRef] = []
        seen: set[str] = set()
        for rl in c.room_labels:
            if rl.room_id in seen:
                continue
            seen.add(rl.room_id)
            e = self.lab.expl.get(rl.room_id)
            out.append(RoomRef(rl.room_id, e.name if e else "", rl.word.c))
        return out

    def comp_name(self, comp: int) -> str:
        return ", ".join(r.name or r.room_id for r in self.rooms_of(comp))

    def mop_classes(self, comp: int) -> set[str]:
        """corridor | stair | airlock по названиям экспликации (у слитого помещения — несколько)."""
        names = [r.name for r in self.rooms_of(comp) if r.name]
        p = self.p
        out: set[str] = set()
        for cls, key in (
            ("stair", "mop_stair_words"),
            ("airlock", "mop_airlock_words"),
            ("corridor", "mop_corridor_words"),
        ):
            if any(has_word(n, p.texts(key)) for n in names):
                out.add(cls)
        return out
