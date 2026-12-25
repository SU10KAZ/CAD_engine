"""Командная строка: контракт между исполнителем cad-worker и скриптом конструкций."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from cad_walls.errors import EXIT_INPUT, WallsError
from cad_walls.pipeline import Args, generate


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        _fail("bad_arguments", message)
        raise SystemExit(EXIT_INPUT)


def _fail(code: str, message: str) -> None:
    sys.stderr.write(json.dumps({"code": code, "message": message}, ensure_ascii=False) + "\n")


def parse_view_zone(text: str) -> tuple[float, float, float, float]:
    """`X0,Y0,X1,Y1` -> прямоугольник вида; ошибка разбора — WallsError `bad_arguments`."""
    parts = text.split(",")
    try:
        values = [float(x) for x in parts]
    except ValueError:
        values = []
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise WallsError("bad_arguments", f"--view-zone: нужно четыре числа X0,Y0,X1,Y1: {text!r}")
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise WallsError("bad_arguments", f"--view-zone: ожидается x1 > x0 и y1 > y0: {text!r}")
    return x0, y0, x1, y1


def parse_frame(text: str) -> tuple[float, float, float]:
    """`OX,OY,K` -> кадр вида (начало DXF в пт страницы, мм на пт); ошибка — `bad_arguments`."""
    parts = text.split(",")
    try:
        values = [float(x) for x in parts]
    except ValueError:
        values = []
    if len(values) != 3 or not all(math.isfinite(v) for v in values) or values[2] <= 0:
        raise WallsError("bad_arguments", f"--frame: нужно три числа OX,OY,K и K > 0: {text!r}")
    return values[0], values[1], values[2]


def _parser() -> argparse.ArgumentParser:
    p = _JsonArgumentParser(prog="run_walls.py", description="Конструкции кладки и монолита по DXF")
    p.add_argument("--dxf", type=Path, required=True)
    p.add_argument("--params", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pdf", type=Path, default=None)
    p.add_argument("--page", type=int, default=None, help="индекс страницы PDF, с нуля")
    p.add_argument("--zones", type=Path, default=None, help="зоны помещений листа, мм DXF (JSON)")
    p.add_argument(
        "--control",
        type=Path,
        default=None,
        help=(
            "Контроль_CAD.json движка: сверка площадей классов кладки по толщине "
            "(masonry_by_thickness.classes); без параметра гейт class_area_mismatch молчит"
        ),
    )
    p.add_argument(
        "--view-zone",
        default=None,
        metavar="X0,Y0,X1,Y1",
        help=(
            "прямоугольник вида в пунктах PDF (система страницы pymupdf, начало в левом верхнем "
            "углу отображаемой страницы, как plan.zone у cad_mep): по его центру выбирается "
            "заголовок плана для отметки и высоты; без параметра - по центру листа"
        ),
    )
    p.add_argument(
        "--sole-view",
        action="store_true",
        help=(
            "вид на листе единственный: на листе кровли блок roof читается по всей странице, а не "
            "по --view-zone; блок levels и остальные ключи не меняются"
        ),
    )
    p.add_argument(
        "--frame",
        default=None,
        metavar="OX,OY,K",
        help=(
            "кадр вида: начало координат DXF в пунктах отображаемой страницы и мм DXF на пункт "
            "(x_mm = (x_pt - OX) * K, y_mm = (OY - y_pt) * K); по нему знаки отметок плана "
            "раскладываются по участкам плиты (блок levels); без параметра - уровни по заголовку"
        ),
    )
    p.add_argument(
        "--hints",
        type=Path,
        default=None,
        help=(
            "замечания проверяющего к виду (quantor.cad_walls_hints.v1, JSON): рамки в мм DXF "
            "(X вправо, Y вверх, как полигоны walls.json); false_wall убирает конструкции, "
            "missing_wall и missing_door повторяют поиск с ослабленными порогами только внутри "
            "рамки; без параметра результат прежний"
        ),
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parser().parse_args(argv)
    if (ns.pdf is None) != (ns.page is None):
        _fail("bad_arguments", "--pdf и --page задаются вместе")
        return EXIT_INPUT
    started = time.monotonic()
    try:
        view_zone = parse_view_zone(ns.view_zone) if ns.view_zone is not None else None
        frame = parse_frame(ns.frame) if ns.frame is not None else None
        summary = generate(
            Args(
                dxf=ns.dxf,
                params=ns.params,
                out=ns.out,
                pdf=ns.pdf,
                page=ns.page,
                zones=ns.zones,
                view_zone=view_zone,
                control=ns.control,
                frame=frame,
                hints=ns.hints,
                sole_view=ns.sole_view,
            )
        )
    except WallsError as exc:
        _fail(exc.code, exc.message)
        return exc.exit_code
    except OSError as exc:
        _fail("io_error", str(exc))
        return EXIT_INPUT
    summary["runtime_s"] = round(time.monotonic() - started, 1)
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0
