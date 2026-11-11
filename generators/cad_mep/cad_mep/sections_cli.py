"""Командная строка разбора разрезов: тот же контракт аргументов и ошибок, что у cli.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from cad_mep.cli import JsonArgumentParser, fail
from cad_mep.errors import MepError
from cad_mep.sections import extract_sections, write_sections

OUT_NAME = "sections.json"


def _parser() -> argparse.ArgumentParser:
    p = JsonArgumentParser(
        prog="run_sections.py", description="Разрезы АР: чистая высота этажей по тексту PDF"
    )
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument(
        "--pages",
        type=int,
        nargs="+",
        default=None,
        help="индексы страниц (с нуля); без них — все страницы с заголовком разреза",
    )
    p.add_argument("--params", type=Path, default=None)
    p.add_argument(
        "--out", type=Path, required=True, help="файл sections.json или каталог для него"
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parser().parse_args(argv)
    out: Path = ns.out / OUT_NAME if ns.out.is_dir() else ns.out
    started = time.monotonic()
    try:
        data = extract_sections(ns.pdf, ns.pages, ns.params)
        write_sections(out, data)
    except MepError as exc:
        fail(exc.code, exc.message)
        return exc.exit_code
    except OSError as exc:
        fail("out_unwritable", f"{out.name}: не записывается ({exc})")
        return 2
    sections, issues = data["sections"], data["issues"]
    summary = {
        "ok": True,
        "sections": len(sections) if isinstance(sections, list) else 0,
        "levels": sum(len(s["levels"]) for s in sections if isinstance(s, dict) and "levels" in s)
        if isinstance(sections, list)
        else 0,
        "issues": len(issues) if isinstance(issues, list) else 0,
        "runtime_s": round(time.monotonic() - started, 1),
    }
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0
