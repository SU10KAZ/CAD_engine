"""Командная строка: контракт между исполнителем cad-worker и генератором ЭОМ/СС.

Коды выхода: 0 — готово; 2 — ошибка входа; 3 — не построено. При ошибке в stderr — одна строка
JSON {"code","message"}; при успехе в stdout — одна строка JSON со сводкой.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from cad_eom.pipeline import Args, generate
from cad_mep.errors import EXIT_INPUT, MepError


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        fail("bad_arguments", message)
        raise SystemExit(EXIT_INPUT)


def fail(code: str, message: str) -> None:
    sys.stderr.write(json.dumps({"code": code, "message": message}, ensure_ascii=False) + "\n")


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split(","))


def _parser() -> argparse.ArgumentParser:
    p = JsonArgumentParser(prog="run_eom.py", description="ЭОМ и СС «без отделки» по плану этажа")
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--page-index", type=int, required=True)
    p.add_argument("--view-dxf", type=Path, required=True)
    p.add_argument("--scale", type=Path, required=True)
    p.add_argument("--preview", type=Path, required=True)
    p.add_argument("--params", type=Path, default=None, help="параметры ЭОМ (params/v1.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--view-folder", required=True)
    p.add_argument("--floor-elevation-mm", type=int, default=None)
    p.add_argument("--floor-height-mm", type=int, default=None)
    p.add_argument("--slab-thickness-mm", type=int, default=None)
    p.add_argument("--clear-height-mm", type=int, default=None)
    p.add_argument(
        "--floor-panels",
        type=int,
        default=None,
        help="щитов на этаже: по одному на квартирный стояк, по схеме ВРУ",
    )
    p.add_argument("--floor-panel-width-mm", type=int, default=None, help="ширина корпуса щита")
    p.add_argument(
        "--floor-panel-apts",
        type=_int_list,
        default=None,
        help="квартир на каждом щите через запятую (5,3), по нагрузке стояков схемы ВРУ",
    )
    p.add_argument(
        "--given",
        type=Path,
        default=None,
        help="готовые данные этажа: реестр стояков, пожарные шкафы, указатели (cad_eom/given.py)",
    )
    p.add_argument("--approval-id", default=None)
    p.add_argument(
        "--mep-routes3d",
        type=Path,
        default=None,
        help="routes3d.json механики (cad_mep) того же вида: проверка пересечений (необязательно)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parser().parse_args(argv)
    args = Args(
        pdf=ns.pdf,
        page_index=ns.page_index,
        view_dxf=ns.view_dxf,
        scale=ns.scale,
        preview=ns.preview,
        params=ns.params,
        out=ns.out,
        view_folder=ns.view_folder,
        floor_elevation_mm=ns.floor_elevation_mm,
        floor_height_mm=ns.floor_height_mm,
        slab_thickness_mm=ns.slab_thickness_mm,
        clear_height_mm=ns.clear_height_mm,
        approval_id=ns.approval_id,
        mep_routes3d=ns.mep_routes3d,
        floor_panels=ns.floor_panels,
        floor_panel_width_mm=ns.floor_panel_width_mm,
        floor_panel_apts=ns.floor_panel_apts,
        given=ns.given,
    )
    started = time.monotonic()
    try:
        summary = generate(args)
    except MepError as exc:
        fail(exc.code, exc.message)
        return exc.exit_code
    summary["runtime_s"] = round(time.monotonic() - started, 1)
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0
