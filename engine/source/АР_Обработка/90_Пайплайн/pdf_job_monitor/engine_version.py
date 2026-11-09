"""Engine snapshot shared by the upload queue and the worker."""
import hashlib
import json
from pathlib import Path


def engine_manifest(root):
    manifest = {}
    for path in sorted(root.rglob("*")):
        if path.suffix in (".py", ".json") and "__pycache__" not in path.parts and path.is_file():
            with path.open("rb") as stream:
                manifest[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return manifest


def manifest_revision(manifest):
    data = json.dumps(manifest, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def current_revision():
    return manifest_revision(engine_manifest(Path(__file__).resolve().parents[1]))
