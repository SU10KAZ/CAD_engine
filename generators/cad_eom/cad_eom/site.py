"""Модель этажа для ЭОМ/СС: модель листа cad_mep, свои веса сетки, отметки, названия помещений."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Sequence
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
    z_em: float  # аварийное освещение в МОП за потолком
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
        z_em=bottom - p.num("em_below_slab_mm"),
        z_tray=bottom - p.num("ss_tray_below_slab_mm"),
        z_feed_apt=bottom - p.num("apt_feeder_below_slab_mm"),
        z_cond_apt=bottom - p.num("apt_conduit_below_slab_mm"),
        z_ss_apt=bottom - p.num("apt_ss_tube_below_slab_mm"),
    )


DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2212"


def _norm(name: str) -> str:
    """Без пробелов и тире: «Кухня – ниша» и «кухня-ниша» — одно и то же."""
    return "".join(ch for ch in name.lower() if not ch.isspace() and ch not in DASHES)


def has_word(name: str, words: tuple[str, ...]) -> bool:
    """Слово в названии; короткие слова (≤ 2 букв, «су») — только целым названием."""
    n = _norm(name)
    return any((w == n) if len(w) <= 2 else (w in n) for w in map(_norm, words))


@dataclass(frozen=True)
class RoomWords:
    """Слова названий: жилые, вспомогательные, кухня, ниша (кухня без своего помещения)."""

    living: tuple[str, ...]
    service: tuple[str, ...]
    kitchen: tuple[str, ...]
    niche: tuple[str, ...]


# «Гардеробная при спальне» — вспомогательное помещение, «Холл-гостиная» — не понять
BELONGS = re.compile(r"(?<!\w)(при|в|у|для|к|из)(?!\w)")


def _first(name: str, words: tuple[str, ...]) -> float:
    """Место первого из слов в названии; нет ни одного — бесконечность."""
    n = _norm(name)
    return min((n.find(w) for w in map(_norm, words) if has_word(name, (w,))), default=INF)


def living_rooms(names: Iterable[str], w: RoomWords) -> tuple[int, list[str]]:
    """Комнат в квартире без той, что объединена с кухней, и названия, по которым назначение не
    понять. «Кухня-гостиная» жилой не считается; кухня-ниша занимает одну из жилых: четыре жилые с
    ней — это «4Е», комнат 3; одна — студия, 0."""
    rooms, niche, studio, unknown = 0, False, False, []
    for q in names:
        living, service = _first(q, w.living), _first(q, w.service)
        if has_word(q, w.kitchen):
            studio = studio or living < INF
            niche = niche or (living == INF and has_word(q, w.niche))
        elif living < service:
            rooms += 1
        elif service == INF or (living < INF and not BELONGS.search(q.lower())):
            unknown.append(q or "без названия")
    if not rooms and not studio:
        unknown.append("жилых комнат нет")
    return max(rooms - niche, 0), unknown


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
        em_labels: Sequence[Pt] = (),
    ) -> None:
        self.em_labels = list(em_labels)  # подписи стояков противопожарных линий
        self.m, self.lab, self.doors, self.rg, self.p, self.mp = m, lab, doors, rg, p, mp
        self.levels = lv
        self.z = heights(p, lv)
        ys, xs = np.nonzero(rg.pas)  # порядок совпадает с нумерацией узлов rg.idx
        self.node_comp: NDArray[np.int32] = rg.comp_of[ys, xs]
        self.node_mop: NDArray[np.bool_] = rg.mop[ys, xs]
        node_d = rg.d[ys, xs]
        self.apt_of_comp = {c.id: c.apt for c in m.comps.values() if c.apt is not None}
        # стояки без шахты, у стены помещения МОП (riser_room): id -> (грань напротив подписи,
        # нормаль в помещение, помещение)
        self.riser_rooms: dict[str, tuple[Pt, Pt, int]] = {}
        # помещения МОП с этажными щитами, куда не выходят квартиры: технические при любом названии
        self.panel_rooms: set[int] = set()
        self.rg_eo = dataclasses.replace(rg, weight=self._lane(node_d, p.num("eo_lane_mm")))
        self.rg_em = dataclasses.replace(rg, weight=self._lane(node_d, p.num("em_lane_mm")))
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

    def mop_kind(self, comp: int) -> str | None:
        """Назначение помещения МОП по экспликации: corridor | hall | stair | airlock | tech |
        other, шахта и лифт — unlit; у слитого помещения — первое из них. Без названия — None."""
        names = [r.name for r in self.rooms_of(comp) if r.name]
        if not names:
            return None
        p = self.p
        unlit = re.compile(p.text("mop_unlit_regex"), re.IGNORECASE)
        lit = [n for n in names if not unlit.search(n)]
        for kind in ("corridor", "hall", "stair", "airlock", "tech"):
            words = p.texts(f"mop_{kind}_words")
            if any(self.is_stair(n) if kind == "stair" else has_word(n, words) for n in lit):
                return "tech" if kind == "corridor" and comp in self.panel_rooms else kind
        return "other" if lit else "unlit"

    def find_panel_rooms(self, comps: Iterable[int]) -> list[str]:
        """Из помещений comps, где стоят этажные щиты, запоминает те, куда не выходят квартиры и
        через которые не проходят: дверь в другие помещения МОП там одна или ни одной. Возвращает
        названия тех, что на листе названы коридором."""
        m = self.m
        out: list[str] = []
        for comp in sorted(set(comps)):
            ends = {q for lk in m.door_links if comp in (lk.a, lk.b) for q in (lk.a, lk.b)}
            if any(q in self.apt_of_comp for q in ends if q is not None):
                continue
            around = {q for q in ends if q is not None and q != comp}
            if sum(self.mop_kind(q) not in (None, "unlit") for q in around) > 1:
                continue
            named = self.mop_kind(comp) == "corridor"
            self.panel_rooms.add(comp)
            if named:
                out += [f"{r.name} {r.room_id}" for r in self.rooms_of(comp)]
        return out

    def is_stair(self, name: str) -> bool:
        """Лестничная клетка: шифр «ЛК-4.1» или слово «лестн» раньше прочих — «Лестнично-лифтовой
        холл» её содержит, «Тамбур лестничной клетки» — нет."""
        p = self.p
        if re.match(p.text("mop_stair_regex"), name, re.IGNORECASE):
            return True
        kinds = ("corridor", "hall", "airlock", "tech")
        others = tuple(w for k in kinds for w in p.texts(f"mop_{k}_words"))
        return _first(name, p.texts("mop_stair_words")) < _first(name, others)
