"""Exercise the extracted legacy worker with generated PDFs. Windows QA only."""
from argparse import ArgumentParser
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import json
import os
import subprocess
import sys
import tempfile
import uuid


ROOT = Path(__file__).resolve().parent
AR = ROOT / "АР_Обработка"
ENGINE = AR / "90_Пайплайн"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_bytes())


def make_pdf(path, *, dimensions=True, linework=True, title="План первого этажа"):
    import pymupdf as pdf

    with pdf.open() as doc:
        page = doc.new_page(width=1000, height=800)
        font = pdf.Font("cjk")
        require(all(font.has_glyph(ord(c)) for c in title), "Fixture font lacks Cyrillic glyphs")
        page.insert_font(fontname="fixturetitle", fontbuffer=font.buffer)
        page.insert_text((85, 48), title, fontname="fixturetitle", fontsize=14)
        page.insert_text((90, 68), "1:100", fontsize=9)
        for i in range(8):
            x = 100 + i * 66
            # Piers of a facade: 8 x 17 pt (280 x 600 mm at 1:100), as deep as a wall, so the gaps are window bays.
            page.draw_rect(pdf.Rect(x, 406, x + 8, 423), color=None, fill=(.753,) * 3)
        if linework:
            page.draw_line((100, 445), (568, 445), color=(0, 0, 0), width=.45)
        if dimensions:
            scale = 100 * 25.4 / 72
            for axis in (0, 1):
                for chain in range(4):
                    offset = 100 + chain * 65
                    def xy(x, y):
                        return (x + 100, y + offset) if axis == 0 else (y + 650 + chain * 65, x + 100)

                    values = (4100 + 100 * chain, 6100 + 100 * chain)
                    points = (0, values[0] / scale, sum(values) / scale)
                    page.draw_line(xy(-4.25, 0), xy(points[-1] + 4.25, 0), width=.24)
                    for x in points:
                        page.draw_line(xy(x, 0), xy(x - 2.1, 2.1), width=.51)
                        page.draw_line(xy(x, 0), xy(x + 2.1, -2.1), width=.51)
                        page.draw_line(xy(x, -4.25), xy(x, 4.25), width=.24)
                    for lo, hi, value in zip(points, points[1:], values):
                        text = str(value)
                        half = pdf.get_text_length(text, fontsize=6) / 2
                        center = (lo + hi) / 2
                        start = xy(center - half, -3) if axis == 0 else xy(center + half, -3)
                        page.insert_text(start, text, fontsize=6, rotate=0 if axis == 0 else 90)
        doc.save(path, garbage=4, deflate=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        self.targets.extend(value for key, value in attrs if key in {"href", "src"} and value)


def report_links(job_root, report):
    found = Links()
    found.feed(report.read_text(encoding="utf-8"))
    checked = []
    for value in found.targets:
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (report.parent / unquote(url.path)).resolve()
        require(target.is_relative_to(job_root), f"Report links outside the attempt: {url.path}")
        require(target.is_file(), f"Report link missing: {url.path}")
        checked.append(target.relative_to(job_root).as_posix())
    return sorted(set(checked))


def job(root, name, env, *, dimensions=None, linework=True):
    directory = root / "jobs" / name
    attempt = directory / "attempt-1"
    attempt.mkdir(parents=True)
    source = directory / "input.pdf"
    if dimensions is None:
        source.write_bytes(b"plain text, not a PDF")
    else:
        make_pdf(source, dimensions=dimensions, linework=linework)
    write_json(directory / "job.json", {"id": name, "status": "running", "attempt": 1, "pages": [1]})
    original = digest(source)
    worker = ENGINE / "pdf_job_monitor/worker.py"
    process = subprocess.run(
        [sys.executable, "-B", str(worker), str(source), str(attempt), "1"],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=75,
    )
    if process.returncode not in (0, 1) or not (attempt / "events.json").is_file():
        raise RuntimeError(f"Worker failed to write events ({process.returncode}): {process.stdout} {process.stderr}")
    events = read_json(attempt / "events.json")
    require(digest(source) == original, "Worker modified the input PDF")
    require(not list(attempt.rglob("*.dwg")), "Unexpected DWG export")
    if dimensions is None:
        require(process.returncode == 1 and events["status"] == "error"
                and not events["artifacts"] and not list(attempt.rglob("*.dxf")),
                "Invalid PDF was not rejected cleanly")
        return {"exit": process.returncode, "status": events["status"], "artifact_count": 0}
    require(process.returncode == 0 and events["status"] == "needs_review",
            f"Synthetic input failed: {events}\n{process.stdout}\n{process.stderr}")
    require(events["source_sha256"] == original, "Wrong input SHA256 in worker events")
    inventory = read_json(attempt / "Перечень_листов.json")
    require(inventory["source_kind"] == "native_text" and inventory["page_count"] == 1
            and inventory["pages"][0]["selected"], "Native plan intake failed")
    view = attempt / "PDF_001_Вид_01"
    scale = read_json(view / "Масштаб.json")
    dxfs = list(view.glob("*.dxf"))
    if not linework:
        require(scale["status"] == "dimension_checks_passed" and not dxfs
                and not any(item["path"].endswith(".dxf") for item in events["artifacts"])
                and any(view["status"] == "error" for view in events["views"]),
                "Fill-only processing should retain diagnostics without publishing DXF")
        return {"exit": process.returncode, "status": events["status"],
                "scale_status": scale["status"], "dxf_count": 0,
                "view_error": True}
    if not dimensions:
        require(scale["status"] != "dimension_checks_passed" and not dxfs,
                "Printed scale alone unlocked DXF")
        return {"exit": process.returncode, "status": events["status"],
                "scale_status": scale["status"], "dxf_count": 0,
                "report_links": report_links(attempt, view / "Проверка.html")}
    require(scale["status"] == "dimension_checks_passed" and len(dxfs) == 1,
            f"Independent dimensions did not produce DXF: scale={scale['status']}, "
            f"fit={scale.get('fit_controls')}, holdout={scale.get('heldout_controls')}, "
            f"conflicts={len(scale.get('anchored_conflicts', []))}, rejected={scale.get('unassociated_numeric_labels')}; "
            f"{process.stdout} {process.stderr}")
    import ezdxf

    dxf = dxfs[0]
    doc = ezdxf.readfile(dxf)
    count = len(doc.modelspace())
    require(count > 0 and not doc.audit().errors, "DXF contains no entities or audit errors")
    windows = sum(1 for entity in doc.modelspace() if entity.dxf.layer == "04_ОКНА")
    require(windows > 0, "The facade piers of the fixture gave no window bays (04_ОКНА)")
    checks = read_json(view / "Контроль.json")
    for flag in ("native_cad_read_during_recognition", "pilot_geometry_read_during_recognition",
                 "finish_detector_called", "quantity_release_allowed"):
        require(checks[flag] is False, f"Unexpected active flag: {flag}")
    links = report_links(attempt, view / "Проверка.html")
    return {"exit": process.returncode, "status": events["status"], "scale_status": scale["status"],
            "fit_controls": scale["fit_controls"], "holdout_controls": scale["heldout_controls"],
            "dxf_version": doc.dxfversion, "dxf_entities": count, "dxf_window_bays": windows, "dxf_audit_errors": 0,
            "report_links": links}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, help="Optional existing dependency directory; no installation.")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("CAD_JOB_MONITOR_QUOTA_RECEIPT", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.deps:
        deps = args.deps.resolve(strict=True)
        sys.path.insert(0, str(deps))
        env["PYTHONPATH"] = str(deps)
    sys.path.insert(0, str(ENGINE / "pdf_job_monitor"))
    from intake_profile import IntakeError, inspect_pdf

    # Reports must be under the extracted project root in this legacy route.
    with tempfile.TemporaryDirectory(dir=AR, prefix="_synthetic_quantor_") as tmp:
        root = Path(tmp).resolve()
        env["CAD_JOB_MONITOR_OPERATOR_ROOT"] = str(root)
        fitz = __import__("pymupdf")
        encrypted = root / "encrypted.pdf"
        with fitz.open() as doc:
            doc.new_page()
            doc.save(encrypted, encryption=fitz.PDF_ENCRYPT_AES_256,
                     owner_pw=uuid.uuid4().hex, user_pw=uuid.uuid4().hex)
        try:
            inspect_pdf(encrypted)
        except IntakeError:
            pass
        else:
            raise RuntimeError("Encrypted PDF was accepted")
        result = {
            "calibrated_pdf": job(root, "calibrated", env, dimensions=True),
            "printed_scale_only": job(root, "unverified", env, dimensions=False),
            "fill_only_diagnostics": job(root, "fill-only", env, dimensions=True, linework=False),
            "invalid_pdf": job(root, "invalid", env),
            "encrypted_intake": "rejected",
        }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
