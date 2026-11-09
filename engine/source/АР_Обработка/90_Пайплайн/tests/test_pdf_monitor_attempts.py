import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MONITOR = Path(__file__).resolve().parents[1] / "pdf_job_monitor"
sys.path.insert(0, str(MONITOR))

from engine_version import manifest_revision
from monitor_http import Store, atomic_write


DXF = "PDF_001_Вид_01/План_кандидаты.dxf"
SCALE = "PDF_002_Вид_01/Масштаб.json"


class AttemptsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.manifest = {"worker.py": "first"}
        self.open_store()

    def open_store(self):
        self.store = Store(self.root, MONITOR / "worker.py", True, None,
                           revision=lambda: manifest_revision(self.manifest))

    def submit(self, name):
        upload = self.store.tmp_dir / name
        upload.write_bytes(b"%PDF-")
        return self.store.create(upload, "same-sha", "plans.pdf", [1, 2])

    def publish(self, job, attempt, events, files):
        folder = self.store.dir(job) / f"attempt-{attempt}"
        for rel in files:
            path = folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"attempt {attempt}".encode())
        atomic_write(folder / "events.json", events)
        job.update(attempt=attempt, status="needs_review", events=events)
        job["published_attempts"].append(attempt)
        self.store.save(job)

    def test_revision_and_explicit_retry_keep_only_one_active_attempt(self):
        first, new = self.submit("first.pdf")
        self.assertTrue(new)
        job = self.store.jobs[first["id"]]
        job.update(status="needs_review", attempt=1)
        self.store.attempt_dir(job).mkdir()
        atomic_write(self.store.attempt_dir(job) / "Версия_движка.json", self.manifest)
        del job["revision"]
        self.assertFalse(self.submit("unchanged.pdf")[1])

        self.manifest = {"worker.py": "next"}
        with ThreadPoolExecutor(max_workers=2) as executor:
            uploads = list(executor.map(self.submit, ["a.pdf", "b.pdf"]))
        self.assertEqual({response["id"] for response, _ in uploads}, {first["id"]})
        self.assertEqual(sum(new for _, new in uploads), 1)
        self.assertEqual(sum(response.get("requeued", False) for response, _ in uploads), 1)
        self.assertEqual(self.store.retry(first["id"])["status"], "queued")
        job.update(status="needs_review", attempt=2)
        self.assertEqual(self.store.retry(first["id"])["status"], "queued")

    def test_failed_view_keeps_previous_dxf_across_retry_and_restart(self):
        first, _ = self.submit("first.pdf")
        job = self.store.jobs[first["id"]]
        original = {"status": "needs_review", "stage": "", "error": "",
                    "views": [{"page": 1, "view": 1, "status": "needs_review", "ready": True}],
                    "artifacts": [{"path": DXF, "label": "DXF"}]}
        self.publish(job, 1, original, [DXF])
        self.assertEqual(self.store.artifact(job["id"], DXF).read_bytes(), b"attempt 1")
        retry = self.store.retry(job["id"])
        self.assertEqual(retry["results"][0]["dxf_attempt"], 1)
        self.assertFalse(retry["results"][0]["dxf_current"])
        self.assertIsNone(self.store.artifact(job["id"], DXF))
        self.assertEqual(self.store.artifact(job["id"], DXF, 1).read_bytes(), b"attempt 1")

        mixed = {"status": "needs_review", "stage": "", "error": "Ошибка вида",
                 "views": [{"page": 1, "view": 1, "status": "error", "stage": "Ошибка вида"},
                           {"page": 2, "view": 1, "status": "needs_review", "stage": "Требуется масштаб"}],
                 "artifacts": [{"path": SCALE, "label": "Масштаб"}]}
        self.publish(job, 2, mixed, [SCALE])
        self.open_store()
        job = self.store.jobs[job["id"]]
        failed, held = self.store.view(job)["results"]
        self.assertEqual((failed["status"], failed["dxf_attempt"], failed["dxf_current"]), ("error", 1, False))
        self.assertEqual(held["files"][0]["attempt"], 2)
        self.assertEqual(self.store.artifact(job["id"], SCALE).read_bytes(), b"attempt 2")
        self.assertIsNone(self.store.artifact(job["id"], DXF, 2))
        self.assertIsNone(self.store.artifact(job["id"], "events.json", 1))
        self.assertEqual(json.loads((self.store.dir(job) / "job.json").read_bytes())["published_attempts"], [1, 2])

    def test_legacy_empty_dxf_is_preserved_on_disk_but_cannot_be_downloaded(self):
        first, _ = self.submit("first.pdf")
        job = self.store.jobs[first["id"]]
        audit = "PDF_001_Вид_01/Контроль_CAD.json"
        events = {"status": "needs_review",
                  "views": [{"page": 1, "view": 1, "status": "needs_review", "ready": True}],
                  "artifacts": [{"path": DXF, "label": "DXF"}, {"path": audit, "label": "Проверка DXF"}]}
        self.publish(job, 1, events, [DXF, audit])
        atomic_write(self.store.attempt_dir(job) / audit, {"layers": {"walls": 0, "doors": 0}})
        row = self.store.view(job)["results"][0]
        self.assertEqual(row["status"], "error")
        self.assertNotIn("dxf_attempt", row)
        self.assertEqual(self.store.artifact(job["id"], DXF, 1), None)
        self.assertTrue((self.store.attempt_dir(job) / DXF).is_file())


if __name__ == "__main__":
    unittest.main()
