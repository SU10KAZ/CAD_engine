"""Конвейер: PDF + DXF вида + калибровка -> eom_routes3d.json, eom_candidate.json, eom_routes.dxf.

Модель листа — как в cad_mep.pipeline.generate (open_plan, elevations.resolve, build_plan_model,
classify_shafts, build_grid, levels.compute): ЭОМ и СС ложатся в ту же геометрию, что ВК и ОВ.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from cad_eom import checks, output, takeoff
from cad_eom.eo import Eo
from cad_eom.given import isolate_terraces, local, read_given, with_given
from cad_eom.lift_shafts import mark_lifts, with_lifts
from cad_eom.model import FloorPanel, Niche, Pt, Result
from cad_eom.mop import Mop
from cad_eom.openings import without_signs
from cad_eom.panels import entries, floor_panels, place_cabinets
from cad_eom.params import EomParams, load_params
from cad_eom.site import Site
from cad_eom.ss import Ss
from cad_eom.version import GENERATOR_VERSION
from cad_mep import elevations, levels, rooms, route
from cad_mep.errors import EXIT_INPUT, EXIT_NO_ROUTES, MepError
from cad_mep.issues import Issue
from cad_mep.labels import to_word
from cad_mep.plan import PlanInput, build_plan_model, open_plan

HEIGHT_MIN_MM = 2000
HEIGHT_MAX_MM = 6000
FLOOR_PANELS_MIN, FLOOR_PANELS_MAX = 1, 12
APTS_PER_PANEL_MIN, APTS_PER_PANEL_MAX = 1, 12
PANEL_WIDTH_MIN_MM, PANEL_WIDTH_MAX_MM = 300, 1500
MEP_ROUTES3D_SCHEMA = "cad_mep_routes3d.v1"

JsonObj = dict[str, object]


@dataclass(frozen=True)
class Args:
    pdf: Path
    page_index: int
    view_dxf: Path
    scale: Path
    preview: Path
    params: Path | None
    out: Path
    view_folder: str
    floor_elevation_mm: int | None = None
    floor_height_mm: int | None = None
    slab_thickness_mm: int | None = None
    clear_height_mm: int | None = None
    approval_id: str | None = None
    # routes3d.json механики (cad_mep) того же вида: проверка пересечений; None — не проверяется
    mep_routes3d: Path | None = None
    # этажные щиты: число — по схеме ВРУ (по одному на квартирный стояк), ширина корпуса; None —
    # минимум по пределу квартир на щит с замечанием и ширина из таблицы параметров
    floor_panels: int | None = None
    floor_panel_width_mm: int | None = None
    # квартир на каждом щите по нагрузке стояков схемы ВРУ; None — поровну
    floor_panel_apts: tuple[int, ...] | None = None
    # готовые данные этажа: реестр стояков, пожарные шкафы, указатели направления (given.py)
    given: Path | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _validate(args: Args) -> None:
    height = args.floor_height_mm
    if height is not None and not (HEIGHT_MIN_MM <= height <= HEIGHT_MAX_MM):
        raise MepError(
            "height_invalid", f"высота этажа {height} мм вне {HEIGHT_MIN_MM}…{HEIGHT_MAX_MM}"
        )
    for value, lo, hi, what in (
        (args.floor_panels, FLOOR_PANELS_MIN, FLOOR_PANELS_MAX, "число щитов на этаже"),
        (args.floor_panel_width_mm, PANEL_WIDTH_MIN_MM, PANEL_WIDTH_MAX_MM, "ширина щита, мм:"),
    ):
        if value is not None and not (lo <= value <= hi):
            raise MepError("floor_panels_invalid", f"{what} {value} вне {lo}…{hi}", EXIT_INPUT)
    split = args.floor_panel_apts
    if split is not None and (
        args.floor_panels is None
        or len(split) != args.floor_panels
        or not all(APTS_PER_PANEL_MIN <= n <= APTS_PER_PANEL_MAX for n in split)
    ):
        raise MepError(
            "floor_panels_invalid",
            f"квартир на щитах {','.join(map(str, split))}: нужно по числу на каждый щит "
            f"(--floor-panels), каждое {APTS_PER_PANEL_MIN}…{APTS_PER_PANEL_MAX}",
            EXIT_INPUT,
        )
    levels.validate_slab(args.slab_thickness_mm)
    levels.validate_clear(args.clear_height_mm, args.slab_thickness_mm)
    elevation = args.floor_elevation_mm
    if elevation is not None and abs(elevation) > elevations.ELEVATION_LIMIT_MM:
        raise MepError("elevation_invalid", f"отметка пола {elevation} мм вне допустимого")
    for p, code in ((args.pdf, "pdf_unreadable"), (args.view_dxf, "dxf_unreadable")):
        if not p.is_file():
            raise MepError(code, f"нет файла {p.name}")
    if args.mep_routes3d is not None and not args.mep_routes3d.is_file():
        raise MepError("mep_routes3d_unreadable", f"нет файла {args.mep_routes3d.name}")
    if (
        not args.view_folder
        or "/" in args.view_folder
        or "\\" in args.view_folder
        or ".." in args.view_folder
    ):
        raise MepError("view_folder_invalid", "view-folder: ожидалось имя вида вида pNNN_vNN")


def _read_mep(path: Path) -> object:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MepError("mep_routes3d_unreadable", f"{path.name}: не читается ({exc})") from exc
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != MEP_ROUTES3D_SCHEMA
        or raw.get("frame") != output.FRAME
    ):
        raise MepError(
            "mep_routes3d_invalid",
            f"{path.name}: ожидалась схема {MEP_ROUTES3D_SCHEMA}, кадр {output.FRAME}",
        )
    return raw


def generate(args: Args) -> JsonObj:
    _validate(args)
    p = load_params(args.params)
    given = read_given(args.given)
    mep_raw = _read_mep(args.mep_routes3d) if args.mep_routes3d is not None else None
    plan = open_plan(args.pdf, args.page_index, args.view_dxf, args.scale, args.preview, None)
    plan = without_signs(plan, args.pdf, args.page_index)
    plan = with_given(plan, given, p.text_map("riser_label_aliases"))
    plan, lifts = with_lifts(
        plan, p.text("lift_label_regex"), p.num("lift_door_max_mm"), local(plan, given.lifts)
    )
    mp = plan.params
    px0, py0, px1, py1 = plan.zone
    resolved = elevations.resolve(
        args.pdf,
        args.page_index,
        ((px0 + px1) / 2, (py0 + py1) / 2),
        mp,
        args.floor_elevation_mm,
        args.floor_height_mm,
    )
    pm = build_plan_model(plan)
    mark_lifts(pm.model, lifts)
    isolated = isolate_terraces(pm, given, plan)
    rooms.classify_shafts(pm.model, mp)
    rg = route.build_grid(pm.model, pm.doors, mp)
    lv = levels.compute(
        mp,
        float(resolved.elevation.value_mm),
        float(resolved.height.value_mm),
        float(args.slab_thickness_mm) if args.slab_thickness_mm is not None else None,
        float(args.clear_height_mm) if args.clear_height_mm is not None else None,
    )
    doors = [*pm.doors, *lifts.fronts]  # после сетки трасс: трассы в шахты лифтов не идут
    s = Site(pm.model, pm.lab, doors, rg, p, mp, lv, _riser_labels(plan, p))
    res = Result()
    if lifts.misses:
        res.issue(
            "lift_shaft_not_separated",
            f"шахта лифта слита с помещением: {'; '.join(lifts.misses)} — свет и трассы рядом "
            "проверить",
        )
    if isolated.lost:
        res.issue(
            "rooms_lost",
            f"марки комнат есть на плане, а в своей квартире комнаты не построены: "
            f"{', '.join(isolated.lost)} — границы и стены рядом проверить",
        )
    shift: Pt = (plan.fx0, plan.fy0)
    ents = entries(s, res)
    niches = floor_panels(
        s, ents, res, args.floor_panels, args.floor_panel_width_mm, args.floor_panel_apts
    )
    if named := s.find_panel_rooms(int(s.node_comp[nc.node]) for nc in niches):
        res.issue(
            "panel_room_named_corridor",
            f"«{', '.join(named)}»: здесь этажные щиты и нет входов в квартиры — освещение как в "
            "помещении ревизии (выключатели, а не датчики); название уточнить у АР",
        )
    place_cabinets(s, niches, res)
    eo = Eo(s, ents, niches, res)
    eo.floor_panel_devices()
    eo.apartments()
    ss_risers = Ss(s, ents, niches, eo.shmk, res).run()
    mop = Mop(s, niches, res, local(plan, given.hydrants), given.direction_signs)
    mop_rooms = mop.run()  # после лотков СС: светильники — в стороне от них
    eo.risers(ss_risers)
    n_feed = sum(1 for q in res.polys if q.layer == "E-EO-FEED")
    if not n_feed:
        reasons = "; ".join(i.message for i in res.issues[:5])
        raise MepError(
            "routes_not_built", f"питающие линии не построены: {reasons}", EXIT_NO_ROUTES
        )
    res.issues[:0] = pm.assigned
    res.issues.extend(Issue(code, message) for code, message in resolved.issues)
    res.issues.extend(i for i in lv.issues() if i.code == "slab_thickness_assumed")
    _ceiling_space(s, res)

    per = takeoff.per_apt(res, p)
    chk: JsonObj = {
        "apartments_served": checks.served(s, res, n_feed),
        "no_wall_crossing": checks.wall_crossings(s, res, shift),
        "feeders_in_own_apartment": checks.feeders_own(s, res, shift),
        "trees": checks.trees(res),
        "mep_clashes": (
            checks.clashes(
                checks.ours_dxf(res, shift),
                checks.mep_polys(mep_raw, mp, p),
                p.count("clash_samples"),
            )
            if mep_raw is not None
            else {"checked": False}
        ),
        "eo_ss_clashes_mop": checks.clashes(
            checks.ours_dxf(res, shift, {"E-EO-FEED", "E-EO-MOP", "E-EO-EM"}),
            checks.ours_dxf(res, shift, {"E-SS-TRAY"}),
            p.count("clash_samples"),
        ),
        "per_apartment_plausibility": checks.plausibility(per, p),
        "mop_lighting": {
            "passed": bool(mop_rooms)
            and all(int(str(r[k])) > 0 for r in mop_rooms for k in ("lights", "emergency")),
            "rooms": mop_rooms,
        },
    }
    _check_issues(chk, res)

    folder = args.out / "views" / args.view_folder
    folder.mkdir(parents=True, exist_ok=True)
    head: JsonObj = {
        "floor_elevation_mm": round(lv.floor_mm),
        "floor_height_mm": round(lv.height_mm),
        "slab_bottom_mm": round(s.z.slab_bottom),
        "ceiling_mm": round(s.z.ceiling),
    }
    output.write_routes3d(folder / "eom_routes3d.json", res, shift, head)
    dxf_path = folder / "eom_routes.dxf"
    dxf_info = output.write_dxf(dxf_path, res, shift, lv.floor_mm)
    chk["dxf"] = dxf_info
    dxf_sha = sha256_file(dxf_path)
    preview_raw = json.loads(args.preview.read_text(encoding="utf-8"))
    preview = output.build_preview(
        res,
        shift,
        preview_raw.get("bbox") if isinstance(preview_raw, dict) else None,
        f"views/{args.view_folder}/eom_routes.dxf",
        dxf_sha,
    )
    output.dump_compact(folder / "eom_preview.json", preview)
    prov: JsonObj = {
        "generator_version": GENERATOR_VERSION,
        "pdf_sha256": sha256_file(args.pdf),
        "page_index": args.page_index,
        "view_dxf_sha256": sha256_file(args.view_dxf),
        "params_sha256": p.sha256,
        "mep_params_sha256": mp.sha256,
        "view_folder": args.view_folder,
        "approval_id": args.approval_id,
        "floor_panels": args.floor_panels,
        "floor_panel_width_mm": args.floor_panel_width_mm,
        "floor_panel_apts": (
            list(args.floor_panel_apts) if args.floor_panel_apts is not None else None
        ),
        "given": given.json() if args.given else None,
        "given_sha256": sha256_file(args.given) if args.given else None,
        "isolated": {"door_links": isolated.links, "outdoor_rooms": isolated.outdoor},
        "mep_routes3d_sha256": sha256_file(args.mep_routes3d) if args.mep_routes3d else None,
        "eom_routes_dxf_sha256": dxf_sha,
        "params": p.dump(),
    }
    cand: JsonObj = {
        "schema": output.CANDIDATE_SCHEMA,
        "status": "candidate_requires_review",
        "provenance": prov,
        "elevation": _elevation(s, resolved, lv, pm.lab.elevation_marks_mm),
        "panels": [_panel_json(nc, fp, s, shift) for nc in niches for fp in nc.panels],
        "apartments": _apartments_json(s, res, per),
        "quantities": takeoff.quantities(res, p),
        "assumptions": [*p.assumed(), *DECISIONS],
        "issues": [{"code": i.code, "message": i.message} for i in res.issues],
        "checks": chk,
    }
    output.dump(folder / "eom_candidate.json", cand)
    return {
        "ok": True,
        "apartments": len(pm.model.apts),
        "polylines": dxf_info["polylines"],
        "elements": len(res.elems),
        "issues": len(res.issues),
    }


def _riser_labels(plan: PlanInput, p: EomParams) -> list[Pt]:
    """Подписи стояков противопожарных линий в рамке плана."""
    x0, y0, x1, y1 = plan.zone
    texts = set(p.texts("em_riser_labels"))
    words = [w for w in plan.page.words if w.text in texts]
    inside = [w for w in words if x0 <= w.x0 <= x1 and y0 <= w.y0 <= y1]
    return [to_word(w, plan.frame).c for w in inside]


def _ceiling_space(s: Site, res: Result) -> None:
    z, p = s.z, s.p
    tray_low = z.z_tray - p.size("ss_tray_size_mm")[1] / 2
    eo_low = z.z_eo - p.num("feeder_pipe_od_mm") / 2
    if min(tray_low, eo_low) < z.ceiling or z.z_eo + p.num("feeder_pipe_od_mm") / 2 > z.slab_bottom:
        res.issue(
            "eom_ceiling_space_insufficient",
            f"трассы ЭО/СС за подвесным потолком МОП не помещаются: потолок {z.ceiling:.0f}, низ плиты "
            f"{z.slab_bottom:.0f}, низ лотка {tray_low:.0f}, низ трубы ЭО {eo_low:.0f} мм от пола",
        )


def _check_issues(chk: JsonObj, res: Result) -> None:
    text = {
        "apartments_served": "не все квартиры обслужены (ЩМк, питающая линия, ввод СС)",
        "no_wall_crossing": "трассы заходят в стены вне проёмов",
        "feeders_in_own_apartment": "питающая линия заходит в чужую квартиру",
        "trees": "дерево трасс с петлёй, разрывом или висячим концом",
        "eo_ss_clashes_mop": "трассы ЭО и лоток СС пересекаются в МОП",
        "mop_lighting": "в помещении МОП нет рабочего или аварийного светильника",
        "per_apartment_plausibility": "удельные количества на квартиру вне диапазона эталона",
    }
    for key, msg in text.items():
        v = chk.get(key)
        if isinstance(v, dict) and v.get("passed") is False:
            res.issue(f"check_{key}", f"проверка: {msg}")
    mc = chk.get("mep_clashes")
    if isinstance(mc, dict) and mc.get("checked") and not mc.get("passed"):
        res.issue(
            "mep_clashes",
            f"пересечения с трассами механики: {mc.get('pairs')} пар в {mc.get('places')} местах "
            f"(перечислены в checks.mep_clashes)",
        )


def _elevation(
    s: Site, resolved: elevations.Resolved, lv: levels.Levels, marks: list[int]
) -> JsonObj:
    z = s.z
    return {
        "floor_elevation_mm": {
            "value": resolved.elevation.value_mm,
            "source": resolved.elevation.source,
        },
        "floor_height_mm": {"value": resolved.height.value_mm, "source": resolved.height.source},
        "slab_thickness_mm": {"value": lv.slab_thickness_mm, "source": lv.slab_source},
        "clear_height_mm": {"value": lv.clear_height_mm, "source": lv.clear_height_source},
        "floor_finish_mm": lv.floor_finish_mm,
        "slab_bottom_mm": lv.slab_bottom_mm,
        "ceiling_mm": lv.ceiling_mm,
        "tier1_mm": lv.tier1_mm,
        "tier2_mm": lv.tier2_mm,
        "sheet_marks_mm": list(marks),
        # отметки ЭОМ/СС от чистого пола
        "eom_levels_mm": {
            "eo_mop": z.z_eo,
            "ss_tray_center": z.z_tray,
            "feeder_apartment": z.z_feed_apt,
            "conduit_apartment": z.z_cond_apt,
            "ss_tube_apartment": z.z_ss_apt,
            "apartment_ceiling": z.slab_bottom,
            "mop_ceiling": z.ceiling,
        },
    }


def _panel_json(nc: Niche, fp: FloorPanel, s: Site, shift: Pt) -> JsonObj:
    p: EomParams = s.p
    number = {a.idx: a.number for a in s.m.apts.values()}

    def dxf(q: Pt | None) -> list[int] | None:
        return [round(q[0] + shift[0]), round(q[1] + shift[1])] if q is not None else None

    return {
        "name": fp.name,
        "shaft": nc.shaft_id,
        "niche_shafts": list(nc.shaft_ids),
        "pos_dxf_mm": dxf(fp.face),
        "normal": [nc.normal[0], nc.normal[1]],
        "apartments": [number[a] for a in fp.apts],
        "apartments_count": len(fp.apts),
        "width_mm": fp.width_mm,
        "width_source": fp.width_source,
        "height_mm": round(p.num("panel_floor_h_mm")),
        "bottom_mm": round(p.num("panel_floor_bottom_mm")),
        "ss_cabinet": {"pos_dxf_mm": dxf(nc.cabinet_face), "shaft": nc.cabinet_shaft},
    }


def _apartments_json(s: Site, res: Result, per: dict[str, dict[str, float]]) -> list[JsonObj]:
    out: list[JsonObj] = []
    for ap in sorted(s.m.apts.values(), key=lambda a: a.idx):
        info = dict(res.apts.get(ap.idx, {"number": ap.number}))
        info["number"] = ap.number
        info["rooms"] = [
            {"room_id": r.room_id, "name": r.name} for c in ap.comps for r in s.rooms_of(c)
        ]
        info["quantities"] = per.get(ap.number, {})
        out.append(info)
    return out


DECISIONS: list[dict[str, object]] = [
    {
        "name": "decision.panel_floor",
        "value": "по одному ЩЭ на квартирный стояк",
        "unit": "",
        "note": "число щитов задаёт человек по схеме ВРУ, не задано — минимум по panel_floor_max_apts с замечанием; шахты ЭО в МОП ближе panel_shaft_cluster_mm — одна ниша; несколько щитов ниши — у меток стояков ЭО с шагом не меньше ширины щита, иначе вплотную посередине ниши; квартиры — по ближайшей по пути через МОП нише и поровну между её щитами (деление может задать человек по нагрузке стояков схемы ВРУ), соседние двери вместе",
    },
    {
        "name": "decision.panel_shell",
        "value": "стена входной двери",
        "unit": "",
        "note": "ЩМк на лицевой грани стены входной двери в квартире со стороны петель (запасные: со стороны ручки, ближайшая ровная стена ≤ 1,5 м)",
    },
    {
        "name": "decision.switch_temp",
        "value": "под ЩМк",
        "unit": "",
        "note": "выключатель временного освещения под ЩМк на высоте switch_z_mm, соединён с ним вертикалью",
    },
    {
        "name": "decision.apartment_ceiling",
        "value": "низ плиты",
        "unit": "",
        "note": "в квартирах «без отделки» потолка нет: временные светильники и коробки на плите, трубы по плите",
    },
    {
        "name": "decision.feeders_bundle",
        "value": "общая трасса",
        "unit": "",
        "note": "питающие линии разных квартир от одного ЩЭ идут по МОП одной трассой (пучок труб Ø40): полилинии совпадают на общих участках, длина каждой — своя",
    },
    {
        "name": "decision.ss_sleeve",
        "value": "над проёмом входной двери",
        "unit": "",
        "note": "гильза Ø32 через стену над проёмом входной двери на уровне лотка, со сдвигом к ЩМк; питающая линия — по оси проёма",
    },
    {
        "name": "decision.doorbell",
        "value": "только выводы",
        "unit": "",
        "note": "выводы звонка над дверью считаются штуками, кабель звонка не трассируется",
    },
    {
        "name": "decision.mop_lighting",
        "value": "две сети: рабочая ППГнг(А)-HF и аварийная ППГнг(А)-FRHF",
        "unit": "",
        "note": "обе — от стояков групповых линий ВРУ, не от этажного щита; группы: коридор, "
        "лифтовой холл, технические помещения, лестница, указатели; число светильников — по "
        "освещённости и площади, светильник условный до дизайн-проекта",
    },
    {
        "name": "decision.mop_lighting_stairs",
        "value": "свои стояки в торце клетки",
        "unit": "",
        "note": "на площадке этажа и на промежуточной — по рабочему и аварийному светильнику; "
        "длина стояка дана трассой без марки кабеля, его сечение — по схеме ВРУ",
    },
    {
        "name": "decision.exit_signs",
        "value": "над дверями на пути к лестнице",
        "unit": "",
        "note": "указатели со встроенным источником питаются группой аварийной сети; указатели "
        "направления и у пожарных кранов, не подписанных на листе, не ставятся",
    },
    {
        "name": "decision.alert_speaker",
        "value": "без кабеля",
        "unit": "",
        "note": "громкоговоритель ГО и ЧС — один на этаж на стене самого крупного коридора, кабель оповещения не трассируется",
    },
    {
        "name": "decision.risers",
        "value": "трасса на высоту этажа",
        "unit": "",
        "note": "стояки ЭО и СС — вертикаль в шахте без марки кабеля; стояк СС — 5 гильз Ø50 через плиту над этажом",
    },
    {
        "name": "decision.not_in_v0_1",
        "value": "Wi-Fi, СУСС, АПС, СОУЭ",
        "unit": "",
        "note": "в v0.1 не проектируются",
    },
]
