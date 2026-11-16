"""Контракт cad_model: коды выхода, строка отказа в stderr, пакет проходит самопроверку."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cad_model.cli import EXIT_INPUT, EXIT_OK, load_params, main
from cad_model.version import GENERATOR_VERSION
from model_package.qmp_check import check_package

GENERATOR_DIR = Path(__file__).resolve().parents[1]
PARAMS = GENERATOR_DIR / "params" / "v1.json"


def _last_json(text: str) -> dict[str, str]:
    for line in reversed(text.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "code" in value:
            return {str(k): str(v) for k, v in value.items()}
    raise AssertionError(f"нет JSON с кодом отказа в {text!r}")


def test_version_is_pinned_shape() -> None:
    assert GENERATOR_VERSION.startswith("cad_model.v")


def test_params_file_is_valid() -> None:
    limit, threads = load_params(PARAMS)
    assert limit == 60 * 1024 * 1024
    assert threads == 1


def test_build_ok_and_package_checks(
    arch_ifc: Path, pl_ifc: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    code = main(
        ["--ifc", str(arch_ifc), "--ifc", str(pl_ifc), "--params", str(PARAMS), "--out", str(out)]
    )
    assert code == EXIT_OK
    assert (out / "manifest.json").is_file()
    assert check_package(out).ok
    stdout = capsys.readouterr().out
    assert "готово:" in stdout


def test_run_as_isolated_script_like_the_worker(arch_ifc: Path, tmp_path: Path) -> None:
    """Так исполнитель запускает генератор: интерпретатор с -I, скрипт run_model.py."""
    out = tmp_path / "out"
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(GENERATOR_DIR / "run_model.py"),
            "--ifc",
            str(arch_ifc),
            "--params",
            str(PARAMS),
            "--out",
            str(out),
        ],
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == EXIT_OK, done.stderr.decode(errors="replace")
    assert (out / "manifest.json").is_file()


def test_missing_ifc_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "--ifc",
            str(tmp_path / "нет.ifc"),
            "--params",
            str(PARAMS),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == EXIT_INPUT
    assert _last_json(capsys.readouterr().err)["code"] == "ifc_missing"


def test_garbage_ifc_is_input_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "00_BAD.ifc"
    bad.write_text("это не IFC", encoding="utf-8")
    code = main(["--ifc", str(bad), "--params", str(PARAMS), "--out", str(tmp_path / "out")])
    assert code == EXIT_INPUT
    assert _last_json(capsys.readouterr().err)["code"] == "ifc_unreadable"


@pytest.mark.parametrize(
    "body",
    ["[]", "not json", '{"part_limit_mb": "много"}', '{"part_limit_mb": 500}', '{"threads": 0}'],
)
def test_bad_params_are_input_error(
    arch_ifc: Path, tmp_path: Path, body: str, capsys: pytest.CaptureFixture[str]
) -> None:
    params = tmp_path / "params.json"
    params.write_text(body, encoding="utf-8")
    code = main(["--ifc", str(arch_ifc), "--params", str(params), "--out", str(tmp_path / "out")])
    assert code == EXIT_INPUT
    assert _last_json(capsys.readouterr().err)["code"] == "params_invalid"


def test_usage_error_has_refusal_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--ifc"]) == EXIT_INPUT
    assert _last_json(capsys.readouterr().err)["code"] == "usage"
