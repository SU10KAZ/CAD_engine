"""Стояки в помещении МОП («помещение ревизии инженерных коммуникаций»): своей шахты у них нет,
щиты и шкаф СС стоят у стен этого помещения, вдоль которых проходят стояки."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from shapely.geometry import Point, Polygon

from cad_eom import geo
from cad_eom.model import Pt
from cad_eom.site import Site
from cad_mep.rooms import Shaft

WALL_REACH_MM = 1000.0  # подпись дальше этого от стены помещения — не стояк у стены
GROUP_GAP_MM = 3000.0  # стояки одной стены дальше этого друг от друга — разные ниши
STRIP_DEPTH_MM = 300.0  # полоса стояков вдоль стены — не уже этого
STRIP_MARGIN_MM = 1000.0  # и продолжается за крайние подписи не дальше этого
STRIP_STEP_MM = 50.0


@dataclass(frozen=True)
class RiserWall:
    """Группа стояков у стены помещения МОП: подписи, точка лицевой грани напротив середины группы
    и нормаль в помещение."""

    labels: list[Shaft]
    face: Pt
    normal: Pt
    comp: int


def riser_walls(s: Site, system: str) -> tuple[list[RiserWall], list[Shaft]]:
    """Подписи системы внутри помещений МОП, у которых нет своей шахты с выходом в МОП: рядом
    стоящие — одна группа у общей стены; общей нет — каждая у своей ближайшей. Вторым — подписи,
    у которых стены рядом нет."""
    by_comp: dict[int, list[Shaft]] = {}
    for sh in s.m.shafts:
        comp = s.m.comps.get(geo.comp_at(s.m, sh.label_pt))
        if system not in sh.systems or sh.id in s.riser_rooms or comp is None:
            continue
        if comp.kind == "mop" and not _own_shaft(s, sh):
            by_comp.setdefault(comp.id, []).append(sh)
    out: list[RiserWall] = []
    lost: list[Shaft] = []
    for cid, shafts in sorted(by_comp.items()):
        for grp in near_groups([sh.label_pt for sh in shafts], GROUP_GAP_MM):
            labels = [shafts[i] for i in grp]
            own = [common_wall(s, cid, [sh.label_pt]) for sh in labels]
            wall = common_wall(s, cid, [sh.label_pt for sh in labels])
            if wall is not None and not _opposite(labels, own):
                out.append(RiserWall(labels, *wall, cid))
                continue
            lost += [sh for sh, w in zip(labels, own, strict=True) if w is None]
            out += _split(s, cid, [(sh, w) for sh, w in zip(labels, own, strict=True) if w])
    return out, lost


def _own_shaft(s: Site, sh: Shaft) -> bool:
    """Своя шахта с выходом в МОП. Подпись снаружи контура, а внутри него — только подписи других
    систем: это соседняя шахта, подпись привязана к ней случайно."""
    if sh.contour is None or not sh.has_contour or sh.place != "mop" or sh.mop_exit is None:
        return False
    if sh.contour.covers(Point(sh.label_pt)):
        return True
    inside = [q for q in s.m.shafts if q.id != sh.id and sh.contour.covers(Point(q.label_pt))]
    return not inside or any(set(q.systems) & set(sh.systems) for q in inside)


def _opposite(labels: Sequence[Shaft], own: Sequence[tuple[Pt, Pt] | None]) -> bool:
    """Подписи стоят у противоположных стен помещения — общей стены у них нет. Разброс подписей
    одного ряда в узком помещении стены не разводит."""
    near = [
        (sh.label_pt, w[1])
        for sh, w in zip(labels, own, strict=True)
        if w is not None and geo.dist(sh.label_pt, w[0]) <= WALL_REACH_MM / 2
    ]
    return any(
        geo.dot(n, m) < -0.7 and abs(geo.dot(geo.sub(p, q), n)) > WALL_REACH_MM / 2
        for (p, n), (q, m) in combinations(near, 2)
    )


def _split(s: Site, comp: int, at: Sequence[tuple[Shaft, tuple[Pt, Pt]]]) -> list[RiserWall]:
    """Подписи по своим стенам: у одной грани и не дальше GROUP_GAP_MM — одна группа."""
    tol = s.p.num("wall_flat_tol_mm")
    faces: list[tuple[Pt, Pt, list[Shaft]]] = []
    for sh, (face, n) in at:
        same = (q for q in faces if q[1] == n and abs(geo.dot(geo.sub(face, q[0]), n)) <= tol)
        found = next(same, None)
        if found is None:
            faces.append((face, n, [sh]))
        else:
            found[2].append(sh)
    out: list[RiserWall] = []
    for face, n, labels in faces:
        t = geo.perp(n)
        for grp in near_groups([sh.label_pt for sh in labels], GROUP_GAP_MM):
            part = [labels[i] for i in grp]
            k = sum(geo.dot(geo.sub(sh.label_pt, face), t) for sh in part) / len(part)
            out.append(RiserWall(part, geo.add(face, t, k), n, comp))
    return out


def near_groups(pts: Sequence[Pt], gap: float) -> list[list[int]]:
    """Точки, до которых можно дойти шагами не длиннее gap, — одна группа."""
    left = list(range(len(pts)))
    out: list[list[int]] = []
    while left:
        grp = [left.pop(0)]
        for i in grp:  # группа растёт по ходу обхода
            near = [j for j in left if geo.dist(pts[i], pts[j]) <= gap]
            grp += near
            left = [j for j in left if j not in near]
        out.append(sorted(grp))
    return out


def common_wall(s: Site, comp: int, pts: Sequence[Pt]) -> tuple[Pt, Pt] | None:
    """Стена помещения для всех точек сразу: точка грани напротив их середины, нормаль. Сначала
    стены, вдоль которых точки вытянуты в ряд, из них — ближайшая. Грань под всеми точками — на
    одной глубине; такой стены нет — None."""
    tol = s.p.num("wall_flat_tol_mm")
    best: tuple[tuple[bool, float], Pt, float] | None = None
    for d in geo.AXES:
        hits = [geo.face_along(s.m, comp, q, d, WALL_REACH_MM) for q in pts]
        depth = [geo.dot(h, d) for h in hits if h is not None]
        if len(depth) < len(pts) or max(depth) - min(depth) > tol:
            continue
        along = [geo.dot(q, geo.perp(d)) for q in pts]
        across = [geo.dot(q, d) for q in pts]
        crosswise = max(along) - min(along) < max(across) - min(across)
        far = sum(v - a for v, a in zip(depth, across, strict=True))
        if best is None or (crosswise, far) < (best[0][0], best[0][1] - 1e-6):
            best = ((crosswise, far), d, depth[0])
    if best is None:
        return None
    _key, d, v = best
    mid = (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts))
    return geo.add(mid, d, v - geo.dot(mid, d)), (-d[0], -d[1])


def use_wall(s: Site, w: RiserWall) -> None:
    """Подписи группы становятся в модели шахтами с полосой стояков вместо контура. До этого они
    привязаны к случайным соседним контурам."""
    strip = _strip(s, w)
    t = geo.perp(w.normal)
    ids = {sh.id for sh in w.labels}
    out: list[Shaft] = []
    for sh in s.m.shafts:
        if sh.id not in ids:
            out.append(sh)
            continue
        out.append(
            dataclasses.replace(
                sh,
                comp=w.comp,
                centroid=sh.label_pt,  # отверстие стояка — у подписи
                contour=strip,
                area_m2=strip.area / 1e6,
                contour_status="found",
                place="mop",
                mop_exit=geo.add(sh.label_pt, w.normal, STRIP_DEPTH_MM),
                apt=None,
            )
        )
        k = geo.dot(geo.sub(sh.label_pt, w.face), t)
        s.riser_rooms[sh.id] = (geo.add(w.face, t, k), w.normal, w.comp)
    s.m.shafts = out


def _strip(s: Site, w: RiserWall) -> Polygon:
    """Полоса стояков вдоль ровной части стены: от крайней подписи до крайней и немного дальше;
    подписи внутри неё, посередине глубины."""
    face, n = w.face, w.normal
    tol = s.p.num("wall_flat_tol_mm")
    t, back = geo.perp(n), (-n[0], -n[1])

    def flat(k: float) -> bool:
        f = geo.face_along(s.m, w.comp, geo.add(geo.add(face, t, k), n, 300.0), back, 600.0)
        return f is not None and abs(geo.dot(geo.sub(f, face), n)) <= tol

    rel = [geo.sub(sh.label_pt, face) for sh in w.labels]
    along = [geo.dot(q, t) for q in rel]
    lo, hi = min(along), max(along)
    for _ in range(round(STRIP_MARGIN_MM / STRIP_STEP_MM)):
        hi += STRIP_STEP_MM if flat(hi + STRIP_STEP_MM) else 0.0
        lo -= STRIP_STEP_MM if flat(lo - STRIP_STEP_MM) else 0.0
    depth = max(STRIP_DEPTH_MM, 2 * max(geo.dot(q, n) for q in rel))
    a, b = geo.add(face, t, lo), geo.add(face, t, hi)
    return Polygon([a, b, geo.add(b, n, depth), geo.add(a, n, depth)])


def riser_marks(marks: Sequence[float], offs: Sequence[float]) -> list[int | None]:
    """Чья подпись у какого щита: места подписей и щитов вдоль стены, щиты по порядку слева
    направо. Подписи берутся по порядку с наименьшим суммарным отходом; щиту без подписи — None."""
    order = sorted(range(len(marks)), key=lambda i: (marks[i], i))
    n = min(len(marks), len(offs))
    _cost, own, at = min(
        (sum(abs(marks[i] - offs[j]) for i, j in zip(p, q, strict=True)), p, q)
        for p in combinations(order, n)
        for q in combinations(range(len(offs)), n)
    )
    got = dict(zip(at, own, strict=True))
    return [got.get(j) for j in range(len(offs))]
