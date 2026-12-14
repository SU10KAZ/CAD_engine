"""CLI: файл monolith_pages.json, сводка в stdout, ошибка входа строкой JSON в stderr и код 2."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cad_monolith.version import GENERATOR_VERSION
from tests import synth

RUN = Path(__file__).resolve().parent.parent / "run_monolith.py"
PKG = Path(__file__).resolve().parent.parent / "cad_monolith"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-E", str(RUN), *args], capture_output=True, text=True, check=False
    )


def _error(proc: subprocess.CompletedProcess[str]) -> dict[str, str]:
    err: dict[str, str] = json.loads(proc.stderr.strip().splitlines()[-1])
    return err


def test_cli_writes_pages_json(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    scale = synth.scale_file(tmp_path / "scale.json")
    proc = _run("--pdf", str(pdf), "--pages", "1", "--scale", f"1={scale}", "--out", str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["ok"] is True and summary["pages"] == 1 and summary["by_status"] == {"ok": 1}
    data = json.loads((tmp_path / "monolith_pages.json").read_text(encoding="utf-8"))
    assert data["schema"] == "cad_monolith.pages.v1"
    assert data["generator_version"] == GENERATOR_VERSION
    assert set(data["params"]) == {"version", "sha256"} and len(data["params"]["sha256"]) == 64
    assert len(data["source"]["pdf_sha256"]) == 64 and data["source"]["pages"] == [1]
    assert str(tmp_path) not in json.dumps(data), "абсолютные пути в результате недопустимы"


def test_cli_default_pages_are_structural_sheets_only(tmp_path: Path) -> None:
    pdf = synth.other_sheet_pdf(tmp_path / "o.pdf")
    proc = _run("--pdf", str(pdf), "--out", str(tmp_path / "out.json"))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["pages"] == 0


def test_cli_is_deterministic(tmp_path: Path) -> None:
    pdf = synth.vertical_hatch_pdf(tmp_path / "v.pdf")
    scale = synth.scale_file(tmp_path / "scale.json")
    blobs = []
    for name in ("a.json", "b.json"):
        out = tmp_path / name
        proc = _run("--pdf", str(pdf), "--pages", "1", "--scale", f"1={scale}", "--out", str(out))
        assert proc.returncode == 0, proc.stderr
        blobs.append(out.read_bytes())
    assert blobs[0] == blobs[1]


def test_cli_missing_scale_file_is_unconfirmed_not_failure(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    proc = _run(
        "--pdf",
        str(pdf),
        "--pages",
        "1",
        "--scale",
        f"1={tmp_path / 'нет.json'}",
        "--out",
        str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["by_status"] == {"scale_unconfirmed": 1}


def test_cli_bad_page_is_input_error(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    proc = _run("--pdf", str(pdf), "--pages", "0", "--out", str(tmp_path / "x.json"))
    assert proc.returncode == 2 and _error(proc)["code"] == "bad_page"
    proc = _run("--pdf", str(pdf), "--pages", "2", "--out", str(tmp_path / "x.json"))
    assert proc.returncode == 2 and _error(proc)["code"] == "bad_page"


def test_cli_bad_scale_arguments(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    out = str(tmp_path / "x.json")
    proc = _run("--pdf", str(pdf), "--pages", "1", "--scale", "один", "--out", out)
    assert proc.returncode == 2 and _error(proc)["code"] == "bad_scale_arg"
    proc = _run(
        "--pdf",
        str(pdf),
        "--pages",
        "1",
        "--scale",
        "1=a.json",
        "--scale",
        "1=b.json",
        "--out",
        out,
    )
    assert proc.returncode == 2 and _error(proc)["code"] == "bad_scale_arg"
    proc = _run("--pdf", str(pdf), "--pages", "1", "--scale", "5=a.json", "--out", out)
    assert proc.returncode == 2 and _error(proc)["code"] == "bad_scale_page"


def test_cli_unreadable_pdf_and_missing_arguments(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    proc = _run("--pdf", str(bad), "--pages", "1", "--out", str(tmp_path / "x.json"))
    assert proc.returncode == 2 and _error(proc)["code"] == "pdf_unreadable"
    proc = _run("--pages", "1")
    assert proc.returncode == 2 and _error(proc)["code"] == "bad_arguments"


def test_cli_bad_params_is_input_error(tmp_path: Path) -> None:
    pdf = synth.slab_pdf(tmp_path / "s.pdf")
    params = tmp_path / "p.json"
    params.write_text("{}", encoding="utf-8")
    proc = _run(
        "--pdf",
        str(pdf),
        "--pages",
        "1",
        "--params",
        str(params),
        "--out",
        str(tmp_path / "x.json"),
    )
    assert proc.returncode == 2 and _error(proc)["code"] == "params_invalid"


def test_no_forbidden_dependencies_in_sources() -> None:
    """В коде генератора нет лишних библиотек, старого имени PyMuPDF и знаний о потребителе."""
    banned = ["sci" + "py", "fi" + "tz", "matplot" + "lib", "Quan" + "tor", "341", "KR" + "3"]
    for path in PKG.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for word in banned:
            assert word.lower() not in text.lower(), f"{path.name}: {word}"
