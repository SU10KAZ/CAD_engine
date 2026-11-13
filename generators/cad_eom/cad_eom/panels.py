"""Щиты: вводы квартир, ЩЭ в нишах шахт ЭО (одна ниша — один ЩЭ), квартиры по ближайшему ЩЭ,
ЩМк в прихожей у входной двери, шкаф СС у шахты СС рядом со своим ЩЭ."""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Point

from cad_eom import geo
from cad_eom.model import FloorPanel, Pt, Result
from cad_eom.site import Site
from cad_mep.dxfin import Door
from cad_mep.errors import EXIT_NO_ROUTES, MepError
from cad_mep.rooms import Apartment, Shaft
from cad_mep.route import node_path


@dataclass
class Entry:
    """Вход в квартиру: дверь, направления, узлы сетки по обе стороны проёма."""

    apt: Apartment
    door: Door
    mid: Pt
    u: Pt  # вдоль проёма: от петли к ручке
    n_apt: Pt  # нормаль проёма в квартиру
    mop_comp: int
    apt_comp: int
    n_mop: int  # узел МОП у двери
    n_in: int  # узел квартиры у двери


@dataclass
class ShellPanel:
    """ЩМк: точка на лицевой грани стены, нормаль в помещение, узел сетки рядом, помещение."""

    face: Pt
    normal: Pt
    node: int
    comp: int
    how: str


def entries(s: Site, res: Result) -> dict[int, Entry]:
    m, rg, p = s.m, s.rg, s.p
    out: dict[int, Entry] = {}
    side = p.num("door_side_mm")
    r = p.num("door_side_radius_mm")
    for ap in m.apts.values():
        d = ap.entry_door
        if d is None or ap.entry_apt_comp is None or ap.entry_mop_comp is None:
            res.issue("apt_no_entry", f"{ap.number}: входная дверь из МОП не найдена", ap.number)
            continue
        nrm = d.normal()
        mid = d.mid
        n_apt = nrm
        for k in range(100, 1100, 50):
            a = geo.comp_at(m, geo.add(mid, nrm, k))
            b = geo.comp_at(m, geo.add(mid, nrm, -k))
            if a == ap.entry_apt_comp or b == ap.entry_mop_comp:
                break
            if b == ap.entry_apt_comp or a == ap.entry_mop_comp:
                n_apt = (-nrm[0], -nrm[1])
                break
        u = geo.unit(geo.sub(d.b, d.a))
        p_mop, p_in = geo.add(mid, n_apt, -side), geo.add(mid, n_apt, side)
        n_mop = rg.node(*p_mop, r_mm=r, only_mop=True)
        n_in = rg.node(*p_in, r_mm=r, comp=ap.entry_apt_comp) or rg.node(*p_in, r_mm=r)
        if n_mop is None or n_in is None:
            res.issue(
                "apt_entry_outside",
                f"{ap.number}: у входной двери нет проходимых клеток сетки (МОП или квартира)",
                ap.number,
            )
            continue
        out[ap.idx] = Entry(ap, d, mid, u, n_apt, ap.entry_mop_comp, ap.entry_apt_comp, n_mop, n_in)
    return out


# ---------- ЩЭ
def _clusters(shafts: list[Shaft], gap: float) -> list[list[Shaft]]:
    parent = list(range(len(shafts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(shafts)):
        for j in range(i + 1, len(shafts)):
            if geo.dist(shafts[i].centroid, shafts[j].centroid) <= gap:
                parent[find(j)] = find(i)
    groups: dict[int, list[Shaft]] = {}
    for i, sh in enumerate(shafts):
        groups.setdefault(find(i), []).append(sh)
    out = [sorted(g, key=lambda q: (q.centroid[0], q.centroid[1])) for g in groups.values()]
    return sorted(out, key=lambda g: (round(g[0].centroid[0]), round(g[0].centroid[1])))


def shaft_face(s: Site, sh: Shaft) -> tuple[Pt, Pt, int] | None:
    """Лицевая грань ниши шахты со стороны МОП напротив центра шахты: точка, нормаль в МОП,
    помещение МОП. Нормаль — от ближайшей к выходу в МОП точки контура шахты."""
    if sh.mop_exit is None:
        return None
    ex = sh.mop_exit
    comp = geo.comp_at(s.m, ex)
    q = sh.centroid
    if sh.contour is not None and not sh.contour.is_empty:
        near = sh.contour.exterior.interpolate(sh.contour.exterior.project(Point(ex)))
        q = (float(near.x), float(near.y))
    v = geo.sub(ex, q)
    n = geo.axis_snap(v if math.hypot(*v) > 1.0 else geo.sub(ex, sh.centroid))
    step = s.m.gr.step / 2
    k = 0.0
    while k <= 2500.0:
        if geo.comp_at(s.m, geo.add(sh.centroid, n, k)) == comp:
            return (geo.add(sh.centroid, n, k - step / 2), n, comp)
        k += step
    face = geo.face_along(s.m, comp, geo.add(ex, n, 150.0), (-n[0], -n[1]), 600.0)
    return (face or ex, n, comp)


def floor_panels(s: Site, ents: dict[int, Entry], res: Result) -> list[FloorPanel]:
    p, rg = s.p, s.rg
    eo = [
        sh
        for sh in s.m.shafts
        if "ЭО" in sh.systems and sh.place == "mop" and sh.has_contour and sh.mop_exit
    ]
    if not eo:
        raise MepError(
            "no_eo_shaft",
            "на плане нет шахт ЭО с выходом в МОП: ЩЭ поставить некуда",
            EXIT_NO_ROUTES,
        )
    panels: list[FloorPanel] = []
    name = p.text("panel_floor_name")
    for k, grp in enumerate(_clusters(eo, p.num("panel_shaft_cluster_mm")), start=1):
        sh = max(grp, key=lambda q: (q.area_m2, -q.centroid[0]))
        hit = shaft_face(s, sh)
        if hit is None:
            continue
        face, n, _comp = hit
        node = rg.node(*geo.add(face, n, 100.0), r_mm=600.0, only_mop=True)
        if node is None:
            res.issue("panel_floor_no_corridor", f"{name} у шахты {sh.id}: нет МОП рядом")
            continue
        panels.append(FloorPanel(f"{name}-{k}", sh.id, [q.id for q in grp], face, n, node))
    if not panels:
        raise MepError("no_floor_panel", "ни одной ниши ЭО с выходом в МОП", EXIT_NO_ROUTES)
    # квартиры — по ближайшему по пути ЩЭ (одно лесное дерево по МОП, квартиры закрыты)
    by_node = {fp.node: fp for fp in panels}
    targets = {e.n_mop for e in ents.values()}
    forest = s.tree(s.rg_eo, list(by_node), targets, s.mop_only())
    for ai, e in sorted(ents.items()):
        path = node_path(forest, e.n_mop)
        if not path:
            res.issue(
                "apt_no_panel_path", f"{e.apt.number}: путь от ЩЭ по МОП не найден", e.apt.number
            )
            continue
        by_node[path[0]].apts.append(ai)
    widths = p.num_map("panel_floor_width_by_apts")
    for fp in panels:
        n_apt = len(fp.apts)
        w = widths.get(str(n_apt))
        fp.width_mm = round(w) if w is not None else None
        if w is None:
            res.issue(
                "panel_floor_size_unknown",
                f"{fp.name}: {n_apt} кв. — габарит ЩЭ в таблице ИОС1.1 (4, 5–6 кв.) не задан, "
                "ширина не определена",
            )
    return panels


def place_cabinets(s: Site, panels: list[FloorPanel], res: Result) -> None:
    """Шкаф СС — у шахты СС того же узла ниш, не вплотную к ЩЭ; нет — рядом с ЩЭ на той же стене."""
    p, rg = s.p, s.rg
    cab_w = p.size("ss_cabinet_size_mm")[0]
    gap = p.num("ss_cabinet_gap_mm")
    far = p.num("ss_cabinet_max_from_panel_mm")
    widest = max(p.num_map("panel_floor_width_by_apts").values())
    by_id = {sh.id: sh for sh in s.m.shafts}
    ss = [
        sh
        for sh in s.m.shafts
        if "СС" in sh.systems and sh.place == "mop" and sh.has_contour and sh.mop_exit
    ]
    for fp in panels:
        need = (fp.width_mm or widest) / 2 + gap + cab_w / 2
        best: tuple[float, Pt, Pt, str] | None = None
        for sh in ss:
            hit = shaft_face(s, sh)
            if hit is None:
                continue
            face, n, _c = hit
            dd = geo.dist(face, fp.face)
            if dd < need or dd > far:
                continue
            key = dd if sh.id in fp.shaft_ids else dd + far
            if best is None or key < best[0]:
                best = (key, face, n, sh.id)
        shaft_id: str | None
        if best is not None:
            _k, face, n, shaft_id = best
        else:
            shaft_id = next((q for q in fp.shaft_ids if "СС" in by_id[q].systems), None)
            face, n = _beside(s, fp, need)
            if face == fp.face:
                res.issue(
                    "ss_cabinet_beside_panel",
                    f"шкаф СС {fp.name}: шахты СС рядом нет и стена у ЩЭ занята — "
                    "поставлен на место ЩЭ (проверить)",
                )
        node = rg.node(*geo.add(face, n, 100.0), r_mm=600.0, only_mop=True)
        fp.cabinet_face, fp.cabinet_normal, fp.cabinet_node = face, n, node
        fp.cabinet_shaft = shaft_id
        if node is None:
            res.issue("ss_cabinet_no_corridor", f"шкаф СС {fp.name}: нет МОП рядом")


def _beside(s: Site, fp: FloorPanel, need: float) -> tuple[Pt, Pt]:
    """Ровная стена МОП рядом с нишей ЩЭ (по обе стороны, сдвиг от need до need + 1 м, глубина
    грани в пределах 0,6 м от грани ЩЭ); нет — место ЩЭ."""
    p = s.p
    t = geo.perp(fp.normal)
    back = (-fp.normal[0], -fp.normal[1])
    comp = geo.comp_at(s.m, geo.add(fp.face, fp.normal, 150.0))
    half = p.size("ss_cabinet_size_mm")[0] / 2
    tol = p.num("wall_flat_tol_mm")
    k = 0.0
    while k <= 1000.0:
        for sgn in (1.0, -1.0):
            cand = geo.add(fp.face, t, sgn * (need + k))
            f2 = geo.face_along(s.m, comp, geo.add(cand, fp.normal, 900.0), back, 1600.0)
            if f2 is None or abs(geo.dot(geo.sub(f2, fp.face), fp.normal)) > 600.0:
                continue
            if geo.flat_face(s.m, comp, f2, fp.normal, half, tol):
                return f2, fp.normal
        k += 100.0
    return fp.face, fp.normal


# ---------- ЩМк
def _entry_wall(s: Site, e: Entry, along: float) -> Pt | None:
    """Точка лицевой грани стены входной двери со стороны квартиры в `along` мм от оси проёма."""
    p = s.p
    base = geo.add(e.mid, e.u, along)
    for depth in (700.0, 450.0, 300.0):
        start = geo.add(base, e.n_apt, depth)
        if geo.comp_at(s.m, start) != e.apt_comp:
            continue
        face = geo.face_along(s.m, e.apt_comp, start, (-e.n_apt[0], -e.n_apt[1]), depth + 200)
        if face is None:
            return None
        wall = geo.dot(geo.sub(face, e.mid), e.n_apt)
        if 0 <= wall <= p.num("entry_wall_depth_max_mm"):
            return face
        return None
    return None


def entry_wall_point(s: Site, e: Entry, along: float, half_w: float) -> Pt | None:
    """То же, и стена под прибором ровная (края на той же глубине)."""
    face = _entry_wall(s, e, along)
    if face is None:
        return None
    if not geo.flat_face(s.m, e.apt_comp, face, e.n_apt, half_w, s.p.num("wall_flat_tol_mm")):
        return None
    return face


def shell_panel(s: Site, e: Entry, res: Result) -> ShellPanel | None:
    p, rg, m = s.p, s.rg, s.m
    w = p.size("panel_shell_size_mm")[0]
    half_door = e.door.width / 2
    tries = (
        (
            -(half_door + p.num("panel_shell_hinge_gap_mm") + w / 2),
            "стена входной двери, со стороны петель",
        ),
        (
            half_door + p.num("panel_shell_handle_gap_mm") + w / 2,
            "стена входной двери, со стороны ручки",
        ),
    )
    for along, how in tries:
        face = entry_wall_point(s, e, along, w / 2)
        if face is not None:
            node = rg.node(*geo.add(face, e.n_apt, 40.0), r_mm=150.0, comp=e.apt_comp)
            if node is not None:
                return ShellPanel(face, e.n_apt, node, e.apt_comp, how)
    # ближайшая ровная стена квартиры у двери, не ближе panel_shell_door_clear_mm к проёму
    reach = p.num("panel_shell_max_from_door_mm")
    clear = p.num("panel_shell_door_clear_mm")
    opening = LineString([e.door.a, e.door.b])
    cands: list[tuple[float, Pt, Pt, int]] = []
    for comp in e.apt.comps:
        x0, y0, x1, y1 = m.comps[comp].bbox
        if (
            math.hypot(
                max(x0 - e.mid[0], 0.0, e.mid[0] - x1), max(y0 - e.mid[1], 0.0, e.mid[1] - y1)
            )
            > reach
        ):
            continue
        for ang in range(0, 360, 10):
            for r in range(300, int(reach) + 1, 150):
                q = geo.add(e.mid, (math.cos(math.radians(ang)), math.sin(math.radians(ang))), r)
                if geo.comp_at(m, q) != comp:
                    continue
                hit = geo.wall_near(m, comp, q, 400.0)
                if hit is None:
                    continue
                face, nrm = hit
                dd = geo.dist(face, e.mid)
                if dd > reach or opening.distance(Point(face)) < clear:
                    continue
                if geo.flat_face(m, comp, face, nrm, w / 2, p.num("wall_flat_tol_mm")):
                    cands.append((round(dd, 1), face, nrm, comp))
    for _d, face, nrm, comp in sorted(cands, key=lambda t: (t[0], t[1])):
        node = rg.node(*geo.add(face, nrm, 40.0), r_mm=150.0, comp=comp)
        if node is not None:
            return ShellPanel(face, nrm, node, comp, "ближайшая стена у входной двери")
    res.issue(
        "shell_panel_not_placed",
        f"{e.apt.number}: место ЩМк у входной двери не найдено",
        e.apt.number,
    )
    return None
