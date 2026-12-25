"""Командная строка: тот же контракт аргументов и ошибок, что у фасадов (`run_facades.py`).

    <python> -I run_monolith.py --pdf … [--pages N …] [--scale N=Масштаб.json …]
                                [--params …] --out …

Номера страниц (`--pages`, ключи `--scale`) — с единицы (индекс в PyMuPDF — N−1). Масштаб
страницы — только из файла масштаба движка (`Масштаб.json`); без него страница получает статус
`scale_unconfirmed`. Код выхода 2 — ошибка входа, причина одной строкой JSON `{"code", "message"}`
в stderr; при успехе в stdout — сводка JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from cad_monolith.calibrate import probe_volume
from cad_monolith.errors import EXIT_INPUT, MonolithError
from cad_monolith.pipeline import OUT_NAME, extract_pages, extract_plan_windows, write_pages


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")


def _fail(code: str, message: str) -> None:
    _ensure_utf8_stdio()
    sys.stderr.write(json.dumps({"code": code, "message": message}, ensure_ascii=False) + "\n")


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        _fail("bad_arguments", message)
        raise SystemExit(EXIT_INPUT)


def _parser() -> argparse.ArgumentParser:
    p = _JsonArgumentParser(
        prog="run_monolith.py", description="Монолит по схемам КР: полистовой разбор векторов PDF"
    )
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument(
        "--plan-regions", type=Path, metavar="FILE",
        help="искать оси отдельно в заданных видах (JSON; только с --axes-only и --pages)",
    )
    p.add_argument(
        "--axes-only", action="store_true", help="только оси, окно и масштаб, без разбора элементов"
    )
    p.add_argument(
        "--partial-views", action="store_true",
        help="показывать прочитанные планы листа, если соседний не прочитан (с --plan-regions)",
    )
    p.add_argument(
        "--pages",
        type=int,
        nargs="+",
        default=None,
        help="номера страниц (с единицы); без них — все страницы с названием схемы конструкций",
    )
    p.add_argument(
        "--scale",
        action="append",
        default=[],
        metavar="PAGE=ПУТЬ",
        help="файл масштаба движка страницы (Масштаб.json); повторяемый",
    )
    p.add_argument("--params", type=Path, default=None)
    p.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="профиль стиля тома КР (volume_profile.v1 JSON) поверх базовых params",
    )
    p.add_argument(
        "--hints",
        type=Path,
        default=None,
        help="подсказки полистовой ИИ-петли (sheet_hints.v1 JSON)",
    )
    p.add_argument(
        "--render-overlay",
        type=Path,
        default=None,
        help="каталог для сохранения pXXXX_clean.png и pXXXX_overlay.png",
    )
    p.add_argument(
        "--coord-base",
        type=Path,
        default=None,
        help="координатная база проекта (coordinate_base.v1 JSON) для единой СК корпусов",
    )
    p.add_argument(
        "--emit-windows",
        type=Path,
        default=None,
        help="выгрузить окна планов и печатные масштабы в JSON для axis_scale / convert",
    )
    p.add_argument(
        "--calibrate",
        type=Path,
        default=None,
        help="режим зонда тома: сохранить volume_probe.json, черновик профиля и промт в каталог",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="файл monolith_pages.json или каталог (нужен вне --calibrate/--emit-windows)",
    )
    return p


def _scale_files(items: Sequence[str]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for item in items:
        head, sep, tail = item.partition("=")
        if not sep or not head.strip().isdigit() or not tail:
            raise MonolithError("bad_scale_arg", f"--scale {item!r}: нужен вид PAGE=ПУТЬ")
        page = int(head)
        if page in out:
            raise MonolithError("bad_scale_arg", f"--scale: страница {page} указана дважды")
        out[page] = Path(tail)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdio()
    ns = _parser().parse_args(argv)
    started = time.monotonic()

    if ns.plan_regions is not None and (
        not ns.axes_only or not ns.pages or ns.scale or ns.coord_base is not None
    ):
        _fail(
            "bad_arguments", "--plan-regions требует --axes-only --pages без --scale/--coord-base"
        )
        return EXIT_INPUT

    if ns.partial_views and ns.plan_regions is None:
        _fail("bad_arguments", "--partial-views требует --plan-regions")
        return EXIT_INPUT

    if ns.axes_only and any(
        v is not None for v in (ns.calibrate, ns.emit_windows, ns.render_overlay, ns.hints)
    ):
        _fail("bad_arguments", "--axes-only несовместим с калибровкой, окнами, hints и overlay")
        return EXIT_INPUT

    if ns.calibrate is not None:
        try:
            res = probe_volume(ns.pdf, ns.pages, ns.params, out_dir=ns.calibrate)
        except MonolithError as exc:
            _fail(exc.code, exc.message)
            return exc.exit_code
        except OSError as exc:
            _fail("out_unwritable", f"{ns.calibrate}: не записывается ({exc})")
            return EXIT_INPUT
        summary = {
            "ok": True,
            "mode": "calibrate",
            "sample_pages": res["probe"]["sample_pages"],
            "overridden_keys": sorted(res["draft_profile"]["overrides"]),
            "hints": res["draft_profile"]["hints"],
            "previews": res["preview_files"],
            "runtime_s": round(time.monotonic() - started, 1),
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return 0

    if ns.emit_windows is not None and ns.out is None:
        try:
            win_data = extract_plan_windows(
                ns.pdf, ns.pages, ns.params, ns.profile, ns.coord_base
            )
            write_pages(ns.emit_windows, win_data)
        except MonolithError as exc:
            _fail(exc.code, exc.message)
            return exc.exit_code
        except OSError as exc:
            _fail("out_unwritable", f"{ns.emit_windows}: не записывается ({exc})")
            return EXIT_INPUT
        summary = {
            "ok": True,
            "mode": "windows",
            "pages": len(win_data["windows"]),
            "found": sum(1 for v in win_data["windows"].values() if v.get("window_pt")),
            "runtime_s": round(time.monotonic() - started, 1),
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return 0

    if ns.out is None:
        _fail("bad_arguments", "требуется --out (или --calibrate / --emit-windows)")
        return EXIT_INPUT

    out: Path = ns.out / OUT_NAME if ns.out.is_dir() else ns.out
    try:
        data = extract_pages(
            ns.pdf,
            ns.pages,
            _scale_files(ns.scale),
            ns.params,
            ns.profile,
            ns.coord_base,
            hints_path=ns.hints,
            render_overlay_dir=ns.render_overlay,
            axes_only=ns.axes_only,
            plan_regions_path=ns.plan_regions,
            partial_views=ns.partial_views,
        )
        write_pages(out, data)
        if ns.emit_windows is not None:
            win_data = extract_plan_windows(
                ns.pdf, ns.pages, ns.params, ns.profile, ns.coord_base
            )
            write_pages(ns.emit_windows, win_data)
    except MonolithError as exc:
        _fail(exc.code, exc.message)
        return exc.exit_code
    except OSError as exc:
        _fail("out_unwritable", f"{out.name}: не записывается ({exc})")
        return EXIT_INPUT
    pages = data["pages"]
    by_status: dict[str, int] = {}
    for rec in pages:
        by_status[rec["status"]] = by_status.get(rec["status"], 0) + 1
    summary = {
        "ok": True,
        "pages": len(pages),
        "by_status": dict(sorted(by_status.items())),
        "elements": sum(len(rec["elements"]) for rec in pages),
        "runtime_s": round(time.monotonic() - started, 1),
    }
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0
