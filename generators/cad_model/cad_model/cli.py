"""Контракт cad_model (Quantor, задание `model_ifc_import`).

    <python> -I run_model.py --ifc ФАЙЛ [--ifc ФАЙЛ ...] --params params.json --out КАТАЛОГ

Выход - пакет модели QMP v1 (docs/building-model/07-model-package-qmp-v1.md в репозитории Quantor):
`manifest.json`, `storeys.json`, `grids.json`, `elements/`, `geometry/`, `footprints/`.

Коды выхода:
  0 - пакет записан и прошёл самопроверку (раздел 9 спецификации);
  2 - вход не читается: IFC повреждён или без единицы длины, параметры не разобрать;
  3 - модель не построена: нет ни одного элемента с геометрией, самопроверка нашла ошибку;
  1 - непредвиденная ошибка генератора.

При кодах 1-3 последней строкой stderr идёт JSON `{"code": "...", "message": "..."}`: исполнитель
Quantor показывает `message` в отказе задания. Ход работы - обычные строки stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from model_package import qmp_check
from model_package.disciplines import split_ifc_arg
from model_package.ifc_source import QmpError
from model_package.qmp_build import DEFAULT_PART_LIMIT, IfcInput, build_package

from .version import GENERATOR_VERSION

EXIT_OK, EXIT_FAILED, EXIT_INPUT, EXIT_NOT_BUILT = 0, 1, 2, 3
MAX_THREADS = 8
MESSAGE_LIMIT = 400


class RefusalError(Exception):
    """Отказ с кодом выхода и машинным кодом причины."""

    def __init__(self, exit_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.code = code
        self.message = message


def _log(text: str) -> None:
    print(text, flush=True)


def _refuse(exit_code: int, code: str, message: str) -> int:
    line = json.dumps({"code": code, "message": message[:MESSAGE_LIMIT]}, ensure_ascii=False)
    print(line, file=sys.stderr, flush=True)
    return exit_code


def _value(raw: dict[str, Any], name: str, default: float) -> float:
    """Параметр - число или объект {"value": число, ...} (как у остальных генераторов движка)."""
    item = raw.get(name, default)
    if isinstance(item, dict):
        item = item.get("value", default)
    if isinstance(item, bool) or not isinstance(item, int | float):
        raise RefusalError(EXIT_INPUT, "params_invalid", f"параметр {name}: нужно число")
    return float(item)


def load_params(path: Path) -> tuple[int, int]:
    """(предел части GLB в байтах, потоков триангуляции)."""
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise RefusalError(EXIT_INPUT, "params_invalid", f"параметры не читаются: {exc}") from exc
    if not isinstance(raw, dict):
        raise RefusalError(EXIT_INPUT, "params_invalid", "параметры: ожидался объект JSON")
    limit_mb = _value(raw, "part_limit_mb", DEFAULT_PART_LIMIT / 1024 / 1024)
    threads = _value(raw, "threads", 1)
    if not 1 <= limit_mb <= 62:
        raise RefusalError(EXIT_INPUT, "params_invalid", "part_limit_mb: от 1 до 62 МиБ")
    if not 1 <= threads <= MAX_THREADS or threads != int(threads):
        raise RefusalError(EXIT_INPUT, "params_invalid", f"threads: целое от 1 до {MAX_THREADS}")
    return int(limit_mb * 1024 * 1024), int(threads)


def run(ifc: list[str], params: Path, out: Path) -> int:
    part_limit, threads = load_params(params)
    inputs = [IfcInput(Path(p), d) for p, d in map(split_ifc_arg, ifc)]
    for item in inputs:
        if not item.path.is_file():
            raise RefusalError(EXIT_INPUT, "ifc_missing", f"нет файла {item.path.name}")
    _log(
        f"cad_model {GENERATOR_VERSION}: файлов IFC {len(inputs)}, часть до {part_limit >> 20} МиБ"
    )
    try:
        result = build_package(inputs, out, part_limit=part_limit, threads=threads, log=_log)
    except (QmpError, ValueError) as exc:
        raise RefusalError(EXIT_INPUT, "ifc_unreadable", str(exc)) from exc
    for warning in result.warnings:
        _log(f"предупреждение: {warning}")
    counts = result.manifest["counts"]
    if not counts["elements"] or not counts["parts"]:
        raise RefusalError(EXIT_NOT_BUILT, "no_geometry", "в IFC нет элементов с геометрией")
    report = qmp_check.check_package(out)
    _log(qmp_check.format_report(report))
    if not report.ok:
        first = report.errors[0]
        raise RefusalError(
            EXIT_NOT_BUILT, "package_invalid", f"самопроверка пакета: {first.code} @ {first.where}"
        )
    buildings = report.stats.get("buildings")
    _log(
        f"готово: {f'зданий {buildings}, ' if buildings else ''}"
        f"этажей {counts['storeys']}, элементов {counts['elements']}, "
        f"треугольников {counts['triangles']}, частей {counts['parts']}"
    )
    return EXIT_OK


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="run_model.py", description="Модель здания из IFC -> QMP v1")
    p.add_argument("--ifc", action="append", required=True, help="файл IFC (можно несколько)")
    p.add_argument("--params", type=Path, required=True, help="params/v1.json")
    p.add_argument("--out", type=Path, required=True, help="каталог пакета (пустой или новый)")
    return p


def main(argv: list[str] | None = None) -> int:
    try:
        args = parser().parse_args(argv)
    except SystemExit as exc:
        return (
            _refuse(EXIT_INPUT, "usage", "неверные аргументы командной строки") if exc.code else 0
        )
    try:
        return run(args.ifc, args.params, args.out)
    except RefusalError as refusal:
        return _refuse(refusal.exit_code, refusal.code, refusal.message)
    except MemoryError:
        return _refuse(EXIT_FAILED, "out_of_memory", "не хватило памяти при разборе IFC")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return _refuse(EXIT_FAILED, "generator_error", f"{type(exc).__name__}: {exc}")
