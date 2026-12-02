"""Deterministic build of the engine source archive for the Quantor runner.

    python scripts/build_archive.py [VERSION]        (default VERSION: 2026.11.09)

Packs engine/source into engine/dist/Quantor_CAD_source_<version>_<snapshot12>.zip and writes
a sidecar engine/dist/<name>.json with the values the runner pins (pins.json). Same sources give
the same archive bytes: sorted paths, ZIP_STORED, fixed timestamps and permissions.

Archive MANIFEST.json (schema quantor.cad_engine.source_handoff.v1) is what the runner verifies:
  files[]                  {bytes, file, sha256}, sorted by path, without MANIFEST.json itself
  source_snapshot_sha256   sha256 of the canonical manifest (only schema and files[];
                           sorted keys, compact separators, UTF-8, no version/snapshot fields)
  version                  <VERSION>+<first 12 hex of source_snapshot_sha256>
The file is written with indent=2, sorted keys and a trailing newline.

engine/source/MANIFEST.json (cad-engine-public-source-v1, provenance of the sanitized sources) is
refreshed with the current sha256 values; it is not packed into the archive.
Python standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "engine" / "source"
DIST = REPO / "engine" / "dist"
DEFAULT_VERSION = "2026.11.09"
SCHEMA = "quantor.cad_engine.source_handoff.v1"
PROVENANCE = "MANIFEST.json"
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_NAMES = {".engine.lock", ".gitignore", ".gitattributes"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
ZIP_MODE = 0o100644 << 16


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect() -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for directory, dirs, names in os.walk(SOURCE):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(SOURCE).as_posix()
            if name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES or relative == PROVENANCE:
                continue
            if path.is_symlink() or not path.is_file():
                raise SystemExit(f"Не обычный файл: {relative}")
            files[relative] = path.read_bytes()
    if not files:
        raise SystemExit("engine/source пуст")
    return dict(sorted(files.items()))


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build(version: str) -> dict[str, object]:
    files = collect()
    rows = [{"bytes": len(data), "file": name, "sha256": sha256_bytes(data)} for name, data in files.items()]
    snapshot = sha256_bytes(canonical({"files": rows, "schema": SCHEMA}))
    manifest = {"files": rows, "schema": SCHEMA, "source_snapshot_sha256": snapshot,
                "version": f"{version}+{snapshot[:12]}"}
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    members = dict(sorted({**files, "MANIFEST.json": manifest_bytes}.items()))
    name = f"Quantor_CAD_source_{version}_{snapshot[:12]}.zip"
    DIST.mkdir(parents=True, exist_ok=True)
    target = DIST / name
    temporary = DIST / (name + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as bundle:
        for member, data in members.items():
            info = zipfile.ZipInfo(member, ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = ZIP_MODE
            bundle.writestr(info, data)
    temporary.replace(target)
    info = {"name": name, "version": manifest["version"], "archive_sha256": sha256_bytes(target.read_bytes()),
            "archive_entries": len(members), "unpacked_bytes": sum(len(d) for d in members.values()),
            "manifest_sha256": sha256_bytes(manifest_bytes), "source_snapshot_sha256": snapshot}
    (DIST / (name[: -len(".zip")] + ".json")).write_text(
        json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    refresh_provenance(files)
    return info


def refresh_provenance(files: dict[str, bytes]) -> None:
    """Current sha256 values in engine/source/MANIFEST.json; same format and key order."""
    path = SOURCE / PROVENANCE
    provenance = json.loads(path.read_bytes())
    everything = dict(files)
    for name in SKIP_NAMES:
        if (SOURCE / name).is_file():
            everything[name] = (SOURCE / name).read_bytes()
    provenance["files"] = {name: sha256_bytes(data) for name, data in sorted(everything.items())}
    for name, entry in provenance.get("transformations", {}).items():
        if name not in everything:
            raise SystemExit(f"В transformations указан отсутствующий файл: {name}")
        entry["included_sha256"] = sha256_bytes(everything[name])
    path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", nargs="?", default=DEFAULT_VERSION)
    args = parser.parse_args()
    print(json.dumps(build(args.version), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
