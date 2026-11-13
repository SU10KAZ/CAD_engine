"""СС «без отделки»: шкаф этажный, лоток СБ по коридору, ввод в квартиру (гильза Ø32, три трубы
ПП, оптическая и радиорозетка у ЩМк, вывод домофона, выводы звонка), стояк СС, громкоговоритель."""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import Polygon

from cad_eom import geo
from cad_eom.eo import chains_to_polys, vertical, wall_dev
from cad_eom.model import Carrier, Count, Elem, FloorPanel, Line, Poly, Pt, Pt3, Result
from cad_eom.panels import Entry, ShellPanel, entry_wall_point
from cad_eom.site import Site
from cad_mep.route import node_path

SYS_CAB = "СС: этажный отсек"
SYS_TRAY = "СС: трассы"
SYS_ENTRY = "СС: ввод в квартиру"
SYS_BELL = "СС: звонок"
SYS_RISER = "СС: стояк"
SYS_ALERT = "СС: оповещение ГО и ЧС"
# система -> (ведомость, слой трубы в квартире, прибор, наименование прибора)
SYSTEMS: dict[str, tuple[str, str, str, str]] = {
    "optical": (
        "СС: GPON",
        "E-SS-OPT",
        "ss_optical_socket",
        "Розетка оптическая абонентская (ввод в квартиру)",
    ),
    "intercom": (
        "СС: домофон",
        "E-SS-UTP",
        "ss_intercom_outlet",
        "Вывод кабеля домофона (UTP) у входной двери",
    ),
    "radio": (
        "СС: радиофикация",
        "E-SS-RAD",
        "ss_radio_socket",
        "Радиорозетка накладная у щита механизации",
    ),
}
NAME_CAB = "Шкаф слаботочный этажный"
NAME_SLEEVE = "Гильза из стальной трубы Ø{d} мм (ввод кабелей СС в квартиру)"
NAME_BELL = "Выводы под дверной звонок (кнопка снаружи, звонок внутри)"
NAME_RISER_SLEEVE = "Гильза из стальной трубы Ø{d} мм (межэтажный переход в нише СБ)"
NAME_RISER = "Стояк СС в шахте (трасса на высоту этажа)"
NAME_SPEAKER = "Громкоговоритель оповещения этажный"


@dataclass
class AptSs:
    """Ввод СС квартиры: гильза, узлы сетки по обе её стороны, длины труб до приборов."""

    num: str
    outer: Pt  # торец гильзы со стороны МОП
    inner: Pt  # торец гильзы со стороны квартиры
    length: float
    n_mop: int
    tube: dict[str, tuple[float, float]]  # система -> (по плану, по вертикали) от гильзы, мм


class Ss:
    def __init__(
        self,
        s: Site,
        ents: dict[int, Entry],
        panels: list[FloorPanel],
        shmk: dict[int, ShellPanel],
        res: Result,
    ) -> None:
        self.s, self.ents, self.panels, self.shmk, self.res = s, ents, panels, shmk, res
        p = s.p
        self.tol = p.num("chain_simplify_mm")
        cw, ch, _cd = p.size("ss_cabinet_size_mm")
        self.cab_top = p.num("ss_cabinet_z_mm") + ch / 2
        self.apt: dict[int, AptSs] = {}
        self.cables = p.text_map("ss_cables")
        self.tube_item = p.text("ss_tube")
        self.tube_od = round(p.num("ss_tube_od_mm"))

    def run(self) -> dict[str, str | None]:
        self._cabinets()
        for ai in sorted(self.shmk):
            self._apartment(self.ents[ai], self.shmk[ai])
        self._trays()
        self._speaker()
        return self._risers()

    # ---------- шкаф
    def _cabinets(self) -> None:
        p, res = self.s.p, self.res
        for fp in self.panels:
            if fp.cabinet_face is None or fp.cabinet_normal is None:
                continue
            res.elems.append(
                wall_dev(
                    "ss_floor_cabinet",
                    "E-SS-DEV",
                    fp.cabinet_face,
                    fp.cabinet_normal,
                    p.num("ss_cabinet_z_mm"),
                    p.size("ss_cabinet_size_mm"),
                    f"Шкаф СС ({fp.name})",
                    None,
                )
            )
            res.counts.append(Count(SYS_CAB, NAME_CAB, None))

    # ---------- ввод в квартиру
    def _apartment(self, e: Entry, sp: ShellPanel) -> None:
        s, p, res, rg, m = self.s, self.s.p, self.res, self.s.rg_ss, self.s.m
        z = s.z
        num = e.apt.number
        sgn = 1.0 if geo.dot(geo.sub(sp.face, e.mid), e.u) >= 0 else -1.0
        c = geo.add(e.mid, e.u, sgn * p.num("ss_sleeve_from_door_mid_mm"))
        f_m = geo.face_along(m, e.mop_comp, geo.add(c, e.n_apt, -600.0), e.n_apt, 900.0)
        f_a = geo.face_along(
            m, e.apt_comp, geo.add(c, e.n_apt, 600.0), (-e.n_apt[0], -e.n_apt[1]), 900.0
        )
        length = geo.dot(geo.sub(f_a, f_m), e.n_apt) if f_m is not None and f_a is not None else 0.0
        if f_m is None or f_a is None or not 100.0 <= length <= 600.0:
            length = p.num("ss_sleeve_default_len_mm")
            f_m, f_a = geo.add(c, e.n_apt, -length / 2), geo.add(c, e.n_apt, length / 2)
            res.issue(
                "ss_sleeve_length_assumed",
                f"{num}: толщина стены у входа не измерена — гильза {length:.0f} мм",
                num,
            )
        mid = geo.add(f_m, geo.sub(f_a, f_m), 0.5)
        od = round(p.num("ss_sleeve_od_mm"))
        res.elems.append(
            Elem(
                "sleeve",
                "sleeve_32",
                "E-SS-DEV",
                (mid[0], mid[1], z.z_tray),
                (e.n_apt[0], e.n_apt[1], 0.0),
                od,
                od,
                round(length),
                "Гильза Ø32 ввода СС",
                num,
                od,
                round(length),
            )
        )
        res.counts.append(Count(SYS_ENTRY, NAME_SLEEVE.format(d=od), num))
        n_mop = rg.node(*geo.add(f_m, e.n_apt, -100.0), r_mm=250.0, only_mop=True)
        n_in = rg.node(*geo.add(f_a, e.n_apt, 100.0), r_mm=250.0, comp=e.apt_comp) or rg.node(
            *geo.add(f_a, e.n_apt, 100.0), r_mm=250.0
        )
        if n_mop is None or n_in is None:
            res.issue("ss_entry_outside", f"{num}: у гильзы СС нет проходимых клеток сетки", num)
            return
        devs = self._devices(e, sp)
        hs = p.num_map("ss_heights_mm")
        sizes = p.size_map("ss_device_size_mm")
        targets: dict[str, tuple[int, Pt, Pt]] = {}
        for key, (face, nrm, comp) in devs.items():
            if key == "doorbell":
                res.elems.append(
                    wall_dev(
                        "doorbell_leads",
                        "E-SS-DEV",
                        face,
                        nrm,
                        hs["doorbell"],
                        sizes["doorbell_leads"],
                        "Выводы звонка",
                        num,
                    )
                )
                res.counts.append(Count(SYS_BELL, NAME_BELL, num))
                continue
            system, _layer, sub, name = SYSTEMS[key]
            res.elems.append(
                wall_dev(sub, "E-SS-DEV", face, nrm, hs[key], sizes[sub], name.split(" (")[0], num)
            )
            res.counts.append(Count(system, name, num))
            n = rg.node(*geo.add(face, nrm, 40.0), r_mm=200.0, comp=comp) or rg.node(
                *geo.add(face, nrm, 40.0), r_mm=300.0
            )
            if n is not None:
                targets[key] = (n, face, nrm)
        tree = s.tree(rg, [n_in], {t[0] for t in targets.values()}, s.own_apt(e.apt.idx))
        tube: dict[str, tuple[float, float]] = {}
        for key in ("optical", "intercom", "radio"):
            if key not in targets:
                res.issue("ss_device_not_placed", f"{num}: прибор СС «{key}» не поставлен", num)
                continue
            n, _face, _nrm = targets[key]
            path = node_path(tree, n)
            if not path:
                res.issue("ss_tube_unreached", f"{num}: труба СС «{key}» — нет пути от гильзы", num)
                continue
            pts2 = geo.path_pts(rg, path, self.tol)
            top = hs[key] + sizes[SYSTEMS[key][2]][1] / 2
            pts: list[Pt3] = [(f_a[0], f_a[1], z.z_tray), (pts2[0][0], pts2[0][1], z.z_tray)]
            pts += [(x, y, z.z_ss_apt) for x, y in pts2]
            pts.append((pts2[-1][0], pts2[-1][1], top))
            res.polys.append(
                Poly(SYSTEMS[key][1], pts, "round", self.tube_od, None, None, self.tube_item, num)
            )
            plan = geo.dist(f_a, pts2[0]) + geo.plan_len(pts2)
            vert = abs(z.z_ss_apt - z.z_tray) + (z.z_ss_apt - top)
            tube[key] = (plan, vert)
            res.carriers.append(Carrier(SYSTEMS[key][0], self.tube_item, num, plan + vert))
        self.apt[e.apt.idx] = AptSs(num, f_m, f_a, length, n_mop, tube)

    def _devices(self, e: Entry, sp: ShellPanel) -> dict[str, tuple[Pt, Pt, int]]:
        """Места приборов: оптическая и радиорозетка по сторонам ЩМк, домофон у откоса со стороны
        ручки, выводы звонка над дверью."""
        s, p, m = self.s, self.s.p, self.s.m
        tol = p.num("wall_flat_tol_mm")
        sizes = p.size_map("ss_device_size_mm")
        t = geo.perp(sp.normal)
        back = (-sp.normal[0], -sp.normal[1])
        off = p.num("ss_socket_from_panel_mm")
        spots: list[Pt] = []
        for k in (1.0, -1.0, 2.0, -2.0, 3.0, -3.0):
            q = geo.add(sp.face, t, k * off)
            f = geo.face_along(m, sp.comp, geo.add(q, sp.normal, 300.0), back, 600.0)
            if f is not None and abs(geo.dot(geo.sub(f, sp.face), sp.normal)) <= tol:
                spots.append(f)
            if len(spots) >= 3:
                break
        out: dict[str, tuple[Pt, Pt, int]] = {}
        names = ("optical", "radio")
        for key, f in zip(names, spots, strict=False):
            out[key] = (f, sp.normal, sp.comp)
        if len(spots) == 1:  # место у щита одно: радиорозетка под оптической (другая высота)
            out["radio"] = (spots[0], sp.normal, sp.comp)
        for key in names:
            if key not in out:  # стены рядом нет: на месте щита (замечание)
                out[key] = (sp.face, sp.normal, sp.comp)
                self.res.issue(
                    "ss_socket_on_panel_spot",
                    f"{e.apt.number}: «{key}» — стены у ЩМк нет, на месте щита",
                    e.apt.number,
                )
        w = sizes["ss_intercom_outlet"][0]
        along = e.door.width / 2 + p.num("ss_intercom_from_jamb_mm") + w / 2
        f_i = entry_wall_point(s, e, along, w / 2)
        if f_i is not None:
            out["intercom"] = (f_i, e.n_apt, e.apt_comp)
        else:
            alt = spots[2] if len(spots) > 2 else out["optical"][0]
            out["intercom"] = (alt, sp.normal, sp.comp)
            self.res.issue(
                "ss_intercom_at_panel",
                f"{e.apt.number}: у откоса со стороны ручки стены нет — вывод домофона у ЩМк",
                e.apt.number,
            )
        f_b = entry_wall_point(s, e, 0.0, sizes["doorbell_leads"][0] / 2)
        if f_b is not None:
            out["doorbell"] = (f_b, e.n_apt, e.apt_comp)
        return out

    # ---------- лоток
    def _trays(self) -> None:
        s, p, res, rg = self.s, self.s.p, self.res, self.s.rg_ss
        z = s.z
        tw, th = (round(v) for v in p.size("ss_tray_size_mm"))
        item = f"{p.text('ss_tray')} {tw}×{th}"
        k = 0
        for fp in self.panels:
            apts = [a for a in fp.apts if a in self.apt]
            if fp.cabinet_node is None or not apts:
                continue
            k += 1
            tree_name = f"tray:{fp.name}"
            tree = s.tree(rg, [fp.cabinet_node], {self.apt[a].n_mop for a in apts}, s.mop_only())
            gt = geo.GridTree(fp.cabinet_node)
            root = geo.node_xy(rg, fp.cabinet_node)
            for a in sorted(apts, key=lambda q: (tree[self.apt[q].n_mop], q)):
                ss = self.apt[a]
                path = node_path(tree, ss.n_mop)
                if not path or not gt.add(path):
                    res.issue(
                        "ss_tray_unreached",
                        f"{ss.num}: лоток СС — нет пути от шкафа по МОП",
                        ss.num,
                    )
                    continue
                tray_plan = geo.plan_len(geo.path_pts(rg, gt.path_to(ss.n_mop), self.tol))
                end = geo.node_xy(rg, ss.n_mop)
                link = geo.dist(end, ss.outer)
                res.polys.append(
                    Poly(
                        "E-SS-TRAY",
                        [(end[0], end[1], z.z_tray), (ss.outer[0], ss.outer[1], z.z_tray)],
                        "rect",
                        None,
                        tw,
                        th,
                        item,
                        None,
                        tree_name,
                    )
                )
                res.carriers.append(Carrier(SYS_TRAY, item, None, link))
                for key, (plan, vert) in ss.tube.items():
                    system = SYSTEMS[key][0]
                    line = tray_plan + link + ss.length + plan
                    res.lines.append(
                        Line(system, self.cables[key], ss.num, z.z_tray - self.cab_top, line, vert)
                    )
                info = res.apts.setdefault(a, {"number": ss.num})
                info["ss_tray_path_m"] = round(tray_plan / 1000, 2)
            polys, length = chains_to_polys(
                rg, gt.tails, self.tol, z.z_tray, "E-SS-TRAY", 0, item, None, tree_name
            )
            for q in polys:
                q.shape, q.dn_mm, q.w_mm, q.h_mm = "rect", None, tw, th
            res.polys.append(
                Poly(
                    "E-SS-TRAY",
                    vertical(root, self.cab_top, z.z_tray),
                    "rect",
                    None,
                    tw,
                    th,
                    item,
                    None,
                    tree_name,
                )
            )
            res.polys.extend(polys)
            res.carriers.append(Carrier(SYS_TRAY, item, None, length))
            res.trees[tree_name] = ("E-SS-TRAY", root, [self.apt[a].outer for a in apts])

    # ---------- громкоговоритель ГО и ЧС
    def _speaker(self) -> None:
        s, p, res = self.s, self.s.p, self.res
        cors = [
            c for c in s.m.comps.values() if c.kind == "mop" and "corridor" in s.mop_classes(c.id)
        ]
        if not cors:
            cors = [c for c in s.m.comps.values() if c.kind == "mop"]
        if not cors:
            res.issue("ss_speaker_not_placed", "громкоговоритель ГО и ЧС: МОП не найдено")
            return
        c = max(cors, key=lambda q: (q.area_m2, -q.id))
        n = s.rg.node(*c.centroid, r_mm=3000.0, comp=c.id)
        if n is None:
            return
        hit = geo.wall_near(s.m, c.id, geo.node_xy(s.rg, n), 3000.0)
        if hit is None:
            return
        face, nrm = hit
        size = p.size_map("ss_device_size_mm")["ss_alert_speaker"]
        res.elems.append(
            wall_dev(
                "ss_alert_speaker",
                "E-SS-DEV",
                face,
                nrm,
                p.num("speaker_z_mm"),
                size,
                NAME_SPEAKER,
                None,
            )
        )
        res.counts.append(Count(SYS_ALERT, NAME_SPEAKER, None))

    # ---------- стояк СС
    def _risers(self) -> dict[str, str | None]:
        s, p, res = self.s, self.s.p, self.res
        by_id = {sh.id: sh for sh in s.m.shafts}
        out: dict[str, str | None] = {}
        off = p.num("riser_pair_offset_mm")
        n_sl = p.count("ss_riser_sleeves")
        od = round(p.num("ss_riser_sleeve_od_mm"))
        pitch = p.num("ss_riser_sleeve_pitch_mm")
        slab = (
            s.z.slab_thickness if s.z.slab_thickness is not None else s.mp.num("slab_thickness_mm")
        )
        zc = s.z.slab_bottom + slab / 2
        for fp in self.panels:
            sid = fp.cabinet_shaft or fp.shaft_id
            out[fp.name] = sid
            sh = by_id[sid]
            xy = sh.centroid
            if sid == fp.shaft_id:
                xy = geo.add(xy, geo.perp(fp.normal), off)
            res.polys.append(
                Poly(
                    "E-SS-RISER",
                    vertical(xy, 0.0, s.z.floor_height),
                    "round",
                    None,
                    None,
                    None,
                    NAME_RISER,
                    None,
                )
            )
            res.carriers.append(Carrier(SYS_RISER, NAME_RISER, None, s.z.floor_height))
            d = _long_axis(sh.contour) if sh.contour is not None else (1.0, 0.0)
            for i in range(n_sl):
                q = geo.add(xy, d, (i - (n_sl - 1) / 2) * pitch)
                res.elems.append(
                    Elem(
                        "sleeve",
                        "sleeve_50",
                        "E-SS-RISER",
                        (q[0], q[1], zc),
                        (0.0, 0.0, 1.0),
                        od,
                        od,
                        round(slab),
                        "Гильза Ø50 стояка СС",
                        None,
                        od,
                        round(slab),
                    )
                )
                res.counts.append(Count(SYS_RISER, NAME_RISER_SLEEVE.format(d=od), None))
        return out


def _long_axis(poly: Polygon) -> Pt:
    rect = poly.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return (1.0, 0.0)
    c = list(rect.exterior.coords)
    a = (c[1][0] - c[0][0], c[1][1] - c[0][1])
    b = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    v = a if math.hypot(*a) >= math.hypot(*b) else b
    return geo.unit((float(v[0]), float(v[1])))
