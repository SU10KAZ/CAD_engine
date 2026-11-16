"""Командная строка: тот же контракт аргументов и ошибок, что у разрезов (`run_sections.py`).

    <python> -I run_facades.py --pdf … [--pages i j …] [--params …] --out facades.json

Код выхода 2 — ошибка входа, причина одной строкой JSON `{"code", "message"}` в stderr; при успехе в
stdout — сводка JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from cad_facades.errors import EXIT_INPUT, FacadesError
from cad_facades.pipeline import OUT_NAME, extract_facades, write_facades


def _fail(code: str, message: str) -> None:
    sys.stderr.write(json.dumps({"code": code, "message": message}, ensure_ascii=False) + "\n")


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        _fail("bad_arguments", message)
        raise SystemExit(EXIT_INPUT)


def _parser() -> argparse.ArgumentParser:
    p = _JsonArgumentParser(
        prog="run_facades.py", description="Фасады АР: оси, отметки, этажи и окна по векторам PDF"
    )
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument(
        "--pages",
        type=int,
        nargs="+",
        default=None,
        help="индексы страниц (с нуля); без них — все страницы с заголовком фасада",
    )
    p.add_argument("--params", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True, help="файл facades.json или каталог для него")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parser().parse_args(argv)
    out: Path = ns.out / OUT_NAME if ns.out.is_dir() else ns.out
    started = time.monotonic()
    try:
        data = extract_facades(ns.pdf, ns.pages, ns.params)
        write_facades(out, data)
    except FacadesError as exc:
        _fail(exc.code, exc.message)
        return exc.exit_code
    except OSError as exc:
        _fail("out_unwritable", f"{out.name}: не записывается ({exc})")
        return EXIT_INPUT
    views = data["views"]
    view_list = views if isinstance(views, list) else []
    summary = {
        "ok": True,
        "views": len(view_list),
        "windows": sum(len(v["windows"]) for v in view_list if isinstance(v, dict)),
        "issues": len(data["issues"]) if isinstance(data["issues"], list) else 0,
        "runtime_s": round(time.monotonic() - started, 1),
    }
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0
