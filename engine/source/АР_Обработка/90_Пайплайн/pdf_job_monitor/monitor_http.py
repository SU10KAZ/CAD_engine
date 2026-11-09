#!/usr/bin/env python3
"""Localhost PDF job monitor (stdlib only, Python 3.12)."""
from __future__ import annotations

import hashlib, hmac, json, os, re, secrets, shutil, subprocess, sys, tempfile
import threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

MAX_UPLOAD = 256 * 1024 * 1024
MAX_PAGE = 100_000
SOCKET_TIMEOUT = 30
STATES = {"queued", "running", "completed", "needs_review", "error",
          "canceled", "interrupted", "paused"}
ACTIVE = {"queued", "running"}
PUBLISHED = {"completed", "needs_review"}
RETRYABLE = STATES - ACTIVE
VIEW_STATUSES = {"queued", "running", "completed", "needs_review", "error", "skipped"}


def atomic_write(path: Path, data: dict, *, allow_nan: bool = True) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=allow_nan)
            f.flush(); os.fsync(f.fileno())
        # The monitor can briefly hold a read handle on the previous snapshot.
        for attempt in range(50):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(.05)
    except BaseException:
        Path(tmp).unlink(missing_ok=True); raise


def parse_pages(text: str) -> list[int] | None:
    if len(text) > 2048 or not re.fullmatch(r"\s*[0-9]{1,6}(\s*,\s*[0-9]{1,6})*\s*", text):
        return None
    pages = sorted({int(p) for p in text.split(",")})
    return pages if pages and all(1 <= p <= MAX_PAGE for p in pages) else None


def _s(v, n=200) -> str:
    return str(v)[:n] if isinstance(v, (str, int)) else ""


def sanitize_events(raw) -> dict | None:
    """Keep only known fields; never invent data."""
    if not isinstance(raw, dict):
        return None
    out = {"stage": _s(raw.get("stage")), "views": [], "artifacts": []}
    for v in raw.get("views") or []:
        if not isinstance(v, dict):
            continue
        stages = [{"title": _s(s.get("title")), "status": _s(s.get("status"), 40),
                   **({"key": _s(s["key"], 40)} if s.get("key") else {}),
                   **({"elapsed_seconds": s["elapsed_seconds"]}
                      if type(s.get("elapsed_seconds")) in (int, float) else {})}
                  for s in (v.get("stages") or []) if isinstance(s, dict)]
        out["views"].append({"page": v.get("page") if isinstance(v.get("page"), int) else None,
                             "view": v.get("view") if isinstance(v.get("view"), int) else None,
                             "status": _s(v.get("status"), 40), "stage": _s(v.get("stage")),
                             "ready": v.get("ready") is True, "stages": stages[:100]})
    for a in raw.get("artifacts") or []:
        if isinstance(a, dict) and isinstance(a.get("path"), str):
            out["artifacts"].append({"path": a["path"][:500], "label": _s(a.get("label")) or a["path"][:100]})
    if raw.get("error"):
        out["error"] = _s(raw.get("error"), 2000)
    if isinstance(raw.get("status"), str):
        out["status"] = _s(raw["status"], 40)
    return out


def safe_artifact(attempt: Path, rel: str) -> Path | None:
    if not rel or rel.startswith(("/", "\\")) or "\\" in rel or ".." in Path(rel).parts:
        return None
    base = attempt.resolve()
    try:
        p = (base / rel).resolve(strict=True)
    except (OSError, ValueError):
        return None
    if not p.is_relative_to(base) or not p.is_file() or p.name in ("events.json", "worker.log"):
        return None
    return p


class RootLock:
    """Exclusive OS-level lock; released automatically if the process dies."""
    def __init__(self, root: Path, name: str = ".monitor.lock"):
        self.f = open(root / name, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0); msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            raise SystemExit("Каталог уже используется другим сервером")

    def close(self):
        self.f.close()


class Store:
    def __init__(self, root: Path, worker: Path, enabled: bool, accepted_sha256: str | None,
                 inspect_document=None, revision=None):
        self.root, self.worker, self.enabled = root, worker, enabled
        self.accepted_sha256 = accepted_sha256
        self.inspect_document = inspect_document
        self.revision = revision
        self.inspection_lock = threading.Lock()
        self.jobs_dir = root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        if self.jobs_dir.resolve().parent != root:
            raise ValueError("Каталог заданий выходит за пределы локального хранилища.")
        self.tmp_dir = Path(tempfile.mkdtemp(dir=root, prefix=".upload-"))
        assert self.tmp_dir.resolve().parent == root
        self.lock = threading.RLock(); self.wake = threading.Condition(self.lock)
        self.stop = False; self.proc: subprocess.Popen | None = None
        self.running_id: str | None = None
        self.jobs: dict[str, dict] = {}
        for d in self.jobs_dir.iterdir():
            try:
                job = json.loads((d / "job.json").read_text("utf-8"))
                if (str(uuid.UUID(job["id"])) != d.name or d.resolve().parent != self.jobs_dir.resolve()
                        or not (d / "input.pdf").is_file() or job["status"] not in STATES
                        or not isinstance(job["pages"], list) or type(job["attempt"]) is not int
                        or not isinstance(job["created"], (int, float)) or not isinstance(job["sha256"], str)):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if "published_attempts" not in job:
                job["published_attempts"] = [job["attempt"]] if job["status"] in PUBLISHED else []
            if job.get("status") in ("queued", "running"):
                job["status"] = "interrupted"; job["error"] = "Сервер был остановлен"
                self.save(job)
            self.jobs[job["id"]] = job

    def dir(self, job): return self.jobs_dir / job["id"]
    def attempt_dir(self, job): return self.dir(job) / f"attempt-{job['attempt']}"
    def save(self, job): job["updated"] = time.time(); atomic_write(self.dir(job) / "job.json", job)

    def view(self, job) -> dict:
        out = {k: job.get(k) for k in ("id", "name", "sha256", "pages", "status", "attempt",
                                       "created", "updated", "error", "source_kind", "page_count")}
        ev = job.get("events")
        if job["status"] == "running":
            ev = self.read_events(job)
        published = self.published_events(job, job["attempt"])
        if published and job["status"] in PUBLISHED:
            ev = published
        elif ev is not None:
            ev = {**ev, "artifacts": []}
        out["events"] = ev
        out["results"] = self.view_results(job, ev)
        return out

    def read_events(self, job, attempt=None):
        folder = self.dir(job) / f"attempt-{job['attempt'] if attempt is None else attempt}"
        try:
            return sanitize_events(json.loads((folder / "events.json").read_text("utf-8")))
        except (OSError, ValueError):
            return None

    def published_events(self, job, attempt):
        if attempt not in job["published_attempts"]:
            return None
        ev = job.get("events") if attempt == job["attempt"] and job["status"] in PUBLISHED else None
        ev = ev or self.read_events(job, attempt)
        if not ev or ev.get("status") not in PUBLISHED:
            return None
        folder = self.dir(job) / f"attempt-{attempt}"
        if folder.resolve() != folder:
            return None
        artifacts = [a for a in ev["artifacts"] if safe_artifact(folder, a["path"])]
        paths = {a["path"] for a in artifacts}
        empty = set()
        for v in ev["views"]:
            page, number = v["page"], v["view"]
            if type(page) is not int or type(number) is not int:
                continue
            scope = f"PDF_{page:03}_Вид_{number:02}"
            dxf = f"{scope}/План_кандидаты.dxf"
            audit = f"{scope}/Контроль_CAD.json"
            if dxf not in paths or audit not in paths:
                continue
            try:
                control = json.loads((folder / audit).read_bytes())
            except (OSError, ValueError):
                continue
            layers = control.get("layers") if isinstance(control, dict) else None
            if isinstance(layers, dict) and layers and all(type(n) is int and n == 0 for n in layers.values()):
                empty.add((page, number, dxf))
        empty_paths = {rel for _, _, rel in empty}
        empty_views = {(page, number) for page, number, _ in empty}
        return {**ev, "artifacts": [a for a in artifacts if a["path"] not in empty_paths],
                "views": [
                    {**v, "status": "error", "ready": False, "stage": "Не найдена геометрия для DXF",
                     "stages": [{**s, "status": "error"} if s.get("key") == "export" else s
                                for s in v.get("stages", [])]}
                    if (v["page"], v["view"]) in empty_views else v for v in ev["views"]]}

    def view_results(self, job, events):
        rows = {(v["page"], v["view"]): dict(v, files=[]) for v in (events or {}).get("views", [])
                if v["page"] in job["pages"] and type(v["view"]) is int}
        for attempt in sorted(job["published_attempts"], reverse=True):
            published = self.published_events(job, attempt)
            if not published:
                continue
            grouped = {}
            for artifact in published["artifacts"]:
                folder = artifact["path"].split("/")[0]
                grouped.setdefault(folder, []).append({**artifact, "attempt": attempt})
            for view in published["views"]:
                page, number = view["page"], view["view"]
                if page not in job["pages"] or type(number) is not int:
                    continue
                files = grouped.get(f"PDF_{page:03}_Вид_{number:02}", [])
                ready = any(item["path"].lower().endswith(".dxf") for item in files)
                current = attempt == job["attempt"] and job["status"] in PUBLISHED
                if not current and not ready:
                    continue
                row = rows.setdefault((page, number), {
                    "page": page, "view": number, "status": job["status"], "stage": "", "files": []})
                if current:
                    row["files"] = files
                if ready and "dxf_attempt" not in row:
                    row["dxf_attempt"] = attempt
                    row["dxf_current"] = current
                    if not current:
                        row["files"].extend(a for a in files if not a["path"].endswith("/Масштаб.json"))
        return [rows[key] for key in sorted(rows)]

    def list(self):
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j["created"])
            return {"processing_enabled": self.enabled, "jobs": [self.view(j) for j in jobs]}

    def create(self, tmp: Path, sha: str, name: str, pages: list[int], inventory=None):
        with self.lock:
            for j in self.jobs.values():
                if j["sha256"] == sha and j["pages"] == pages:
                    tmp.unlink(missing_ok=True)
                    if self.enabled and j["status"] not in ACTIVE:
                        revision = self.revision() if self.revision else None
                        if j["status"] == "paused" or (revision is not None and revision != self.last_revision(j)):
                            self.queue(j, revision)
                            return {**self.view(j), "requeued": True}, True
                    return self.view(j), False
            jid = str(uuid.uuid4())
            d = self.jobs_dir / jid; d.mkdir()
            dst = d / "input.pdf"
            job = {"id": jid, "name": name[:200], "sha256": sha, "pages": pages,
                   "status": "queued" if self.enabled else "paused", "attempt": 0,
                   "created": time.time(), "error": None, "events": None, "published_attempts": []}
            try:
                if self.revision is not None:
                    job["revision"] = self.revision()
                if inventory is not None:
                    atomic_write(d / "inventory.json", inventory)
                    job.update(source_kind=inventory["source_kind"], page_count=inventory["page_count"])
                os.replace(tmp, dst)
                os.chmod(dst, 0o444)
                self.save(job)
            except OSError:
                if dst.is_file():
                    os.chmod(dst, 0o666)
                    dst.unlink()
                (d / "inventory.json").unlink(missing_ok=True)
                (d / "job.json").unlink(missing_ok=True)
                d.rmdir()
                raise
            self.jobs[jid] = job
            self.wake.notify_all()
            return self.view(job), True

    def cancel(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job or job["status"] not in ("queued", "running"):
                return None
            was_running = job["status"] == "running"
            job["status"] = "canceled"; job["error"] = None; self.save(job)
            proc = self.proc if was_running and self.running_id == jid else None
        if proc:
            self.kill(proc)
        return self.view(job)

    def retry(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not self.enabled or not job:
                return None
            if job["status"] in RETRYABLE:
                self.queue(job, self.revision() if self.revision else None)
            return self.view(job)

    def last_revision(self, job):
        if job.get("revision") is not None:
            return job["revision"]
        from engine_version import manifest_revision
        try:
            return manifest_revision(json.loads((self.attempt_dir(job) / "Версия_движка.json").read_bytes()))
        except (OSError, ValueError):
            return None

    def queue(self, job, revision):
        next_job = {**job, "status": "queued", "error": None, "events": None, "revision": revision}
        self.save(next_job)
        job.update(next_job)
        self.wake.notify_all()

    @staticmethod
    def kill(proc):
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(5)
        except OSError:
            if proc.poll() is None:
                raise

    def artifact(self, jid, rel, attempt=None):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                return None
            if attempt is None:
                if job["status"] not in PUBLISHED:
                    return None
                attempt = job["attempt"]
            ev = self.published_events(job, attempt)
            if not ev or rel not in {a["path"] for a in ev["artifacts"]}:
                return None
            return safe_artifact(self.dir(job) / f"attempt-{attempt}", rel)

    def loop(self):
        while True:
            with self.lock:
                while not self.stop and not (self.enabled and any(
                        j["status"] == "queued" for j in self.jobs.values())):
                    self.wake.wait()
                if self.stop:
                    return
                job = min((j for j in self.jobs.values() if j["status"] == "queued"),
                          key=lambda j: j["created"])
                n = job["attempt"] + 1
                while (self.dir(job) / f"attempt-{n}").exists():
                    n += 1
                job["attempt"] = n; job["status"] = "running"; job["events"] = None
                adir = self.attempt_dir(job); adir.mkdir()
                self.save(job)
                log = open(adir / "worker.log", "wb")
                try:
                    self.proc = subprocess.Popen(
                        [sys.executable, "-B", str(self.worker), str(self.dir(job) / "input.pdf"),
                         str(adir), ",".join(map(str, job["pages"]))],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=adir)
                    self.running_id = job["id"]
                except OSError:
                    log.close(); job["status"] = "error"; job["error"] = "Не удалось запустить обработчик"
                    self.save(job); continue
                proc = self.proc
            code = proc.wait(); log.close()
            with self.lock:
                self.proc = None; self.running_id = None
                if job["status"] != "running":  # canceled meanwhile; do not override
                    continue
                ev = self.read_events(job)
                job["events"] = ev
                if code != 0:
                    job["status"] = "error"
                    job["error"] = (ev or {}).get("error") or f"Обработчик завершился с кодом {code}"
                elif not ev or ev.get("status") not in ("completed", "needs_review"):
                    job["status"] = "error"; job["error"] = "Некорректный итоговый events.json"
                elif any(safe_artifact(adir, a["path"]) is None for a in ev["artifacts"]):
                    job["status"] = "error"; job["error"] = "Объявлен недопустимый артефакт"
                else:
                    job["status"] = ev["status"]; job["error"] = ev.get("error")
                    job["published_attempts"].append(job["attempt"])
                self.save(job)

    def shutdown(self):
        with self.lock:
            self.stop = True; proc = self.proc; self.wake.notify_all()
            if proc and self.running_id:
                job = self.jobs[self.running_id]
                job["status"] = "interrupted"; job["error"] = "Сервер был остановлен"; self.save(job)
        if proc:
            self.kill(proc)


def make_handler(store: Store, token: str, allowed_hosts: set[str]):
    template = Path(__file__).with_name("monitor.html").read_text(encoding="utf-8")
    page = template.replace("__TOKEN__", token).encode("utf-8")
    job_re = re.compile(r"^/api/jobs/([0-9a-f-]{36})/(cancel|retry|artifact)$")

    class H(BaseHTTPRequestHandler):
        timeout = SOCKET_TIMEOUT
        server_version = "JobMonitor"; sys_version = ""

        def log_message(self, *a): pass

        def send(self, code, body: bytes, ctype="application/json; charset=utf-8", extra=None):
            self.send_response(code)
            for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)),
                         "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store",
                         "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                         "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; form-action 'none'; frame-ancestors 'none'",
                         **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def js(self, code, obj): self.send(code, json.dumps(obj, ensure_ascii=False).encode())

        def origin_ok(self, post: bool) -> bool:
            if self.headers.get("Host", "") not in allowed_hosts:
                return False
            o = self.headers.get("Origin")
            if o is not None and o not in {f"http://{h}" for h in allowed_hosts}:
                return False
            if post:
                return hmac.compare_digest(self.headers.get("X-Session-Token", ""), token)
            return True

        def do_GET(self):
            if not self.origin_ok(False):
                return self.js(403, {"error": "Запрещено"})
            u = urlsplit(self.path)
            if u.path == "/":
                return self.send(200, page, "text/html; charset=utf-8")
            if u.path == "/api/jobs":
                return self.js(200, store.list())
            m = job_re.match(u.path)
            if m and m.group(2) == "artifact":
                q = parse_qs(u.query, keep_blank_values=True)
                rel = q.get("path", [""])[0]
                attempt = q.get("attempt", [None])[0]
                if attempt is not None and not re.fullmatch(r"[1-9][0-9]{0,9}", attempt):
                    return self.js(404, {"error": "Артефакт не найден"})
                p = store.artifact(m.group(1), rel, int(attempt) if attempt else None)
                if not p:
                    return self.js(404, {"error": "Артефакт не найден"})
                try:
                    stream = p.open("rb")
                except OSError:
                    return self.js(404, {"error": "Артефакт не найден"})
                with stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(p.name, safe=""))
                    self.end_headers()
                    shutil.copyfileobj(stream, self.wfile, 1 << 20)
                    return
            self.js(404, {"error": "Не найдено"})

        def do_POST(self):
            if not self.origin_ok(True):
                return self.js(403, {"error": "Запрещено"})
            u = urlsplit(self.path)
            if u.path == "/api/jobs":
                return self.upload(parse_qs(u.query))
            m = job_re.match(u.path)
            if m and m.group(2) in ("cancel", "retry"):
                r = (store.cancel if m.group(2) == "cancel" else store.retry)(m.group(1))
                return self.js(200, r) if r else self.js(409, {"error": "Недопустимое действие"})
            self.js(404, {"error": "Не найдено"})

        def upload(self, q):
            specified = q.get("pages")
            pages = parse_pages(specified[0]) if specified else None
            name = q.get("name", ["document.pdf"])[0]
            if pages is None and (specified or store.inspect_document is None):
                return self.js(400, {"error": "Некорректный список страниц"})
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/pdf":
                return self.js(415, {"error": "Ожидается application/pdf"})
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self.js(411, {"error": "Требуется Content-Length"})
            if not 5 <= length <= MAX_UPLOAD:
                self.close_connection = True
                return self.js(413, {"error": "Недопустимый размер файла"})
            fd, tmp = tempfile.mkstemp(dir=store.tmp_dir, suffix=".pdf"); tmp = Path(tmp)
            try:
                h = hashlib.sha256(); left = length; head = b""
                with os.fdopen(fd, "wb") as f:
                    while left:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise ConnectionError
                        if len(head) < 5:
                            head += chunk[:5 - len(head)]
                        h.update(chunk); f.write(chunk); left -= len(chunk)
                if head != b"%PDF-":
                    tmp.unlink(missing_ok=True)
                    return self.js(400, {"error": "Файл не является PDF"})
                digest = h.hexdigest()
                inventory = None
                if store.inspect_document is not None:
                    try:
                        with store.inspection_lock:
                            inventory = store.inspect_document(tmp, digest)
                    except ValueError as error:
                        return self.js(422, {"error": str(error)})
                    automatic = [row["pdf_page"] for row in inventory["pages"] if row["selected"]]
                    if not automatic:
                        return self.js(422, {"error": "В PDF не найден плановый лист с текстовым заголовком.",
                                             "pages": inventory["pages"]})
                    if pages is None:
                        pages = automatic
                    elif not set(pages) <= set(automatic):
                        return self.js(422, {"error": "Выбранные страницы не входят в перечень плановых листов этого PDF."})
                elif store.accepted_sha256 and digest != store.accepted_sha256:
                    return self.js(422, {"error": "Редакция PDF не совпадает с зарегистрированным источником по SHA256"})
                view, new = store.create(tmp, digest, name, pages, inventory)
                return self.js(201 if new else 200, {**view, "duplicate": not new})
            except (OSError, ConnectionError, TimeoutError):
                self.close_connection = True
                return self.js(400, {"error": "Ошибка загрузки"})
            finally:
                tmp.unlink(missing_ok=True)

    return H


def project_pipeline_jobs(store, stop):
    """Publish a file: compatible view of the queue for the local pipeline."""
    destination = store.root / "Данные_загрузок.js"
    previous = None
    while not stop.is_set():
        try:
            data = store.list()
            for job in data["jobs"]:
                if job.get("source_kind"):
                    manifest = store.jobs_dir / job["id"] / "inventory.json"
                    try:
                        inventory = json.loads(manifest.read_bytes())
                        job["page_titles"] = {str(row["pdf_page"]): row["title"] for row in inventory["pages"] if row["selected"]}
                    except (OSError, ValueError, KeyError):
                        pass
                for view in job["results"]:
                    if view.get("ready") or job["status"] in PUBLISHED and view["status"] != "error":
                        view["report"] = projected_report(store, job, view, job["attempt"])
                    if view.get("dxf_attempt") and not view["dxf_current"]:
                        view["previous_report"] = projected_report(store, job, view, view["dxf_attempt"])
                reports = {(v["page"], v["view"]): v.get("report") for v in job["results"]}
                if job.get("events"):
                    job["events"] = {**job["events"], "views": [
                        {**v, "report": reports.get((v["page"], v["view"]))} for v in job["events"]["views"]]}
            content = "window.PDF_MONITOR_RUNS = " + json.dumps(data, ensure_ascii=False).replace("<", "\\u003c") + ";\n"
            if content != previous:
                temporary = store.tmp_dir / "projection.js"
                temporary.write_text(content, encoding="utf-8")
                os.replace(temporary, destination)
                previous = content
        except (OSError, ValueError):
            pass
        stop.wait(1)
    (store.tmp_dir / "projection.js").unlink(missing_ok=True)


def projected_report(store, job, view, number):
    attempt = store.jobs_dir / job["id"] / f"attempt-{number}"
    folder = f"PDF_{view['page']:03}_Вид_{view['view']:02}"
    for name in ("Проверка_ошибок.html", "Проверка.html"):
        report = safe_artifact(attempt, f"{folder}/{name}")
        if report:
            return report.relative_to(store.root.parent).as_posix()
    return None


def serve(root: Path, worker: Path, port: int, processing_enabled: bool = False,
          accepted_sha256: str | None = None, inspect_document=None, revision=None) -> None:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    worker = Path(worker).resolve(strict=True)
    lock = RootLock(root)
    try:
        with ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler) as httpd:
            store = Store(root, worker, processing_enabled, accepted_sha256, inspect_document, revision)
            token = secrets.token_urlsafe(32)
            real_port = httpd.server_address[1]
            allowed = {f"127.0.0.1:{real_port}", f"localhost:{real_port}"}
            httpd.RequestHandlerClass = make_handler(store, token, allowed)
            # Wait for active request handlers before releasing storage ownership.
            httpd.daemon_threads = False
            sched = threading.Thread(target=store.loop, name="scheduler")
            sched.start()
            projection_stop = threading.Event()
            projector = threading.Thread(target=project_pipeline_jobs, args=(store, projection_stop), name="pipeline-projection")
            projector.start()
            print(f"http://127.0.0.1:{real_port}/", flush=True)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                projection_stop.set()
                projector.join(5)
                store.shutdown()
                sched.join(15)
        if store.tmp_dir.resolve().parent == root:
            store.tmp_dir.rmdir()
    finally:
        lock.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path); ap.add_argument("worker", type=Path)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--enable-processing", action="store_true")
    a = ap.parse_args()
    serve(a.root, a.worker, a.port, a.enable_processing)
