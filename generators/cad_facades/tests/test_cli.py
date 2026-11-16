"""CLI: файл facades.json, сводка в stdout, ошибка входа строкой JSON в stderr и код 2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.synth import make_pdf

RUN = Path(__file__).resolve().parent.parent / "run_facades.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(RUN), *args], capture_output=True, text=True, check=False
    )


def test_cli_writes_facades_json(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "f.pdf", [["vector"]])
    proc = _run("--pdf", str(pdf), "--out", str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True and summary["views"] == 1 and summary["windows"] == 6
    data = json.loads((tmp_path / "facades.json").read_text(encoding="utf-8"))
    assert data["schema"] == "cad_facades.v1" and data["source"]["pages"] == [0]


def test_cli_bad_page_is_input_error(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "f.pdf", [["vector"]])
    proc = _run("--pdf", str(pdf), "--pages", "3", "--out", str(tmp_path / "x.json"))
    assert proc.returncode == 2
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "bad_page"
