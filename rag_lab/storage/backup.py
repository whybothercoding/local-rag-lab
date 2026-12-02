#!/usr/bin/env python3
"""Consistent, checksummed backups of the documents and the governance data.

Backed up: the documents (everyone/ and admins/), the access policy, the audit log, the audit anchors and the
checkpoint database. The documents and the policy are sealed with the data key; audit payloads and checkpoint
state are sealed already.

Not backed up, on purpose:
- Keys (data.key, access.key). Keep them in a separate custody from the backups. A backup without
  its keys cannot be read, which is what separate custody is for. Losing the data key makes the
  whole backup unreadable, so record where it is kept.
- Vector and keyword indexes. They are rebuilt from the source documents with `make sync`.

Usage:
  python backup.py create            # writes backups/backup-<timestamp>/
  python backup.py verify <dir>      # checks checksums, the audit chain, the anchors and that sealed files open
  python backup.py restore <dir> <empty folder>   # decrypts the documents and the access policy into it
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import io
import json
import os
import shutil
import sqlite3
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

from rag_lab.security.access import FOLDER_CLEARANCE
from rag_lab.security.audit import head_hash, verify_anchors, verify_chain
from rag_lab.security.vault import InvalidTag, open_bytes, seal_bytes
from rag_lab.storage.checkpointer import get_sqlite_path
from rag_lab.config import settings

MANIFEST = "manifest.json"
DOCUMENTS = "documents.tar.sealed"
POLICY = "access_policy.json.sealed"


def _sealed_aad(name: str) -> bytes:
    return f"backup:{name}".encode()


def _documents_archive() -> bytes:
    """The files of everyone/ and admins/, links left out as indexing leaves them out."""
    buffer = io.BytesIO()
    root = Path(settings.knowledge_base_dir)
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for folder in FOLDER_CLEARANCE:
            for path in sorted((root / folder).rglob("*")):
                if (path.is_file() and not path.is_symlink()
                        and not any(part.startswith(".") for part in path.relative_to(root).parts)):
                    archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
    return buffer.getvalue()


def _write_private(path: Path, data: bytes) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(data)


def _open_sealed(directory: Path, name: str) -> bytes:
    return open_bytes((directory / name).read_bytes(), _sealed_aad(name), allow_plaintext=False)


def restore(directory: Path, destination: Path) -> list[str]:
    """Decrypt the documents and the access policy into an empty folder. Returns the files written."""
    problems = verify(directory)
    if problems:
        raise ValueError("not restoring a backup that fails verification: " + "; ".join(problems))
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(destination.iterdir()):
        raise ValueError(f"{destination} is not empty")
    written: list[str] = []
    files = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))["files"]
    if POLICY in files:
        _write_private(destination / "access_policy.json", _open_sealed(directory, POLICY))
        written.append("access_policy.json")
    documents = destination / "knowledge_base"
    with tarfile.open(fileobj=io.BytesIO(_open_sealed(directory, DOCUMENTS))) as archive:
        for member in archive:
            source = archive.extractfile(member) if member.isfile() else None
            target = (documents / member.name).resolve()
            if source is None or not target.is_relative_to(documents.resolve()):
                raise ValueError(f"unexpected entry in the archive: {member.name}")
            _mkdir_private(target.parent)
            _write_private(target, source.read())
            os.utime(target, (member.mtime, member.mtime))  # the file date is shown beside every quote
            written.append(f"knowledge_base/{member.name}")
    return written


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mkdir_private(path: Path) -> None:
    """Create a folder and every missing parent owner-only (mkdir's mode applies to the last one alone)."""
    missing = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for folder in reversed(missing):
        folder.mkdir(mode=0o700)


def _sqlite_copy(source: Path, destination: Path) -> None:
    """Copy a live SQLite database with its backup API, so the copy is consistent even under writes."""
    os.close(os.open(destination, os.O_CREAT | os.O_WRONLY, 0o600))  # owner-only, whatever the umask
    with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(destination)) as dst:
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
    for stray in ("-wal", "-shm"):  # the copy is one file: nothing from the source's WAL mode stays beside it
        destination.with_name(destination.name + stray).unlink(missing_ok=True)


def create(destination: Path | None = None) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if destination:
        target = destination
        target.mkdir(parents=True, exist_ok=False, mode=0o700)
    else:
        base = Path(settings.backup_dir) / f"backup-{stamp}"
        target = base
        for n in range(1, 1000):  # a second backup in the same second gets a numbered name instead of failing
            try:
                target.mkdir(parents=True, exist_ok=False, mode=0o700)
                break
            except FileExistsError:
                target = base.with_name(f"{base.name}-{n}")
        else:
            raise FileExistsError(f"no free backup name after {base}")
    try:
        files: dict[str, str] = {}
        # Ensure audit database and schema exist even on a fresh deployment with 0 events
        verify_chain(str(settings.audit_db_path))
        # Copy anchors before audit.db: an anchor written between copying audit.db and audit_anchors.jsonl
        # would reference a seq ahead of the backed-up database and fail verification.
        anchors = Path(settings.anchor_path)
        if anchors.exists():
            shutil.copy2(anchors, target / "audit_anchors.jsonl")
            files["audit_anchors.jsonl"] = _sha256(target / "audit_anchors.jsonl")

        _sqlite_copy(Path(settings.audit_db_path), target / "audit.db")
        files["audit.db"] = _sha256(target / "audit.db")

        checkpoints = Path(get_sqlite_path(settings.db_uri))
        if checkpoints.exists():
            _sqlite_copy(checkpoints, target / "checkpoints.db")
            files["checkpoints.db"] = _sha256(target / "checkpoints.db")

        sealed = {DOCUMENTS: _documents_archive()}
        policy = Path(settings.access_policy_path)
        if policy.exists():
            sealed[POLICY] = policy.read_bytes()
        for name, content in sealed.items():
            _write_private(target / name, seal_bytes(content, _sealed_aad(name)))
            files[name] = _sha256(target / name)

        chain_ok, _bad, records = verify_chain(str(target / "audit.db"))
        manifest = {
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "files": files,
            "audit_records": records,
            "audit_head": head_hash(str(target / "audit.db")),
            "audit_chain_ok": chain_ok,
            "checkpoints_backend": "sqlite",
            "excluded": ["data.key", "access.key"],
        }
        (target / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return target
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def verify(directory: Path) -> list[str]:
    """Return a list of problems. An empty list means the backup is intact."""
    problems: list[str] = []
    manifest_path = directory / MANIFEST
    if not manifest_path.exists():
        return [f"no {MANIFEST} in {directory}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [f"corrupted {MANIFEST} in {directory}"]
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        return [f"malformed {MANIFEST} in {directory}"]

    for name in ("audit.db", DOCUMENTS):
        if name not in manifest["files"]:
            problems.append(f"{name} is missing from manifest")

    base = directory.resolve()
    for name, expected in manifest["files"].items():
        path = (directory / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(base) or path == base:
            problems.append(f"{name} escapes the backup directory")
            continue
        if not path.exists():
            problems.append(f"{name} is missing")
        elif _sha256(path) != expected:
            problems.append(f"{name} does not match its checksum")
        elif name.endswith(".sealed"):
            try:
                _open_sealed(directory, name)
            except (InvalidTag, ValueError):
                problems.append(f"{name} cannot be opened with the data key")

    audit_copy = directory / "audit.db"
    if audit_copy.exists():
        chain_ok, bad_seq, count = verify_chain(str(audit_copy))
        if not chain_ok:
            problems.append(f"audit chain broken at seq {bad_seq}")
        if "audit_records" in manifest and manifest["audit_records"] != count:
            problems.append("audit record count does not match manifest")
        if "audit_head" in manifest and manifest["audit_head"] != head_hash(str(audit_copy)):
            problems.append("audit head hash does not match manifest")
        anchors_ok, anchor_problems, _anchors = verify_anchors(
            str(audit_copy), str(directory / "audit_anchors.jsonl")
        )
        if not anchors_ok:
            problems.extend(f"anchors: {problem}" for problem in anchor_problems)
    return problems


def list_backups(base_dir: Path | None = None) -> list[dict]:
    """Return metadata for each backup directory under backups/, newest first."""
    root = base_dir or Path(settings.backup_dir)
    if not root.is_dir():
        return []
    entries = []
    for child in sorted(root.iterdir(), reverse=True):
        if not child.is_dir():
            continue
        manifest_path = child / MANIFEST
        info = {"path": str(child), "name": child.name, "created": "-", "audit_records": 0}
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                info["created"] = str(data.get("created", "-"))
                info["audit_records"] = int(data.get("audit_records", 0))
            except Exception:
                pass
        entries.append(info)
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create and verify governance backups.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("create", help="Create a backup in backups/")
    sub.add_parser("list", help="List existing backups in backups/")
    check = sub.add_parser("verify", help="Verify a backup directory")
    check.add_argument("directory", type=Path)
    back = sub.add_parser("restore", help="Decrypt documents and policy into an empty folder")
    back.add_argument("directory", type=Path)
    back.add_argument("destination", type=Path)
    args = parser.parse_args(argv)

    if args.command == "restore":
        try:
            written = restore(args.directory, args.destination)
        except ValueError as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            return 1
        print(f"Restored {len(written)} file(s) into {args.destination}. Copy them into place yourself.")
        return 0

    if args.command == "create":
        target = create()
        print(f"Backup written to {target}. Keys were not included; store them separately.")
        return 0

    if args.command == "list":
        backups = list_backups()
        if not backups:
            print("No backups found.")
            return 0
        for b in backups:
            print(f"{b['path']}  (created={b['created']}, audit_records={b['audit_records']})")
        return 0

    problems = verify(args.directory)
    if problems:
        for problem in problems:
            print(f"FAILED: {problem}", file=sys.stderr)
        return 1
    print(f"Backup verified: {args.directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
