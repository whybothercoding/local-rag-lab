"""What the running app does on its own: index changed documents and apply the retention period once a day."""
from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_lab.config import settings
from rag_lab.storage.workspace_manager import sync_knowledge_base

logger = logging.getLogger("maintenance")

_LOCK = threading.Lock()  # one sync at a time
_REPORT_LOCK = threading.Lock()  # last_sync only: a screen must not wait for a sync to finish
_DAY = 24 * 3600
# The latest sync, for the administrator's screen.
last_sync: dict[str, Any] = {}


def folder_state() -> tuple[tuple[str, int, int], ...]:
    """Names, sizes and change times of everything in the knowledge base. Reading no file contents."""
    root = Path(settings.knowledge_base_dir)
    found = []
    for path in sorted(root.rglob("*")):
        if (not any(part.startswith(".") for part in path.relative_to(root).parts)
                and not path.is_symlink() and path.is_file()):
            info = path.stat()
            found.append((str(path.relative_to(root)), info.st_size, info.st_ctime_ns))
    return tuple(found)


def check_documents(actor: str = "scan") -> dict[str, Any]:
    """Index now and remember what could not be read."""
    with _LOCK:
        try:
            result = sync_knowledge_base(actor=actor)
            report = {"ok": result.ok, "error": result.error, "skipped": result.skipped, "warnings": result.warnings,
                      "files": result.documents, "unchanged": result.unchanged}
        except Exception as exc:
            logger.exception("Indexing failed")
            report = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "skipped": [], "warnings": [],
                      "files": 0, "unchanged": False}
        report["at"] = datetime.now(UTC).isoformat(timespec="seconds")
        with _REPORT_LOCK:
            last_sync.clear()
            last_sync.update(report)
        return report


def last_sync_snapshot() -> dict[str, Any]:
    """Thread-safe copy of `last_sync` for UI readers."""
    with _REPORT_LOCK:
        return dict(last_sync)


class Scanner:
    def __init__(self) -> None:
        self.seen: tuple[tuple[str, int, int], ...] | None = None
        self.retention_at = 0.0

    def tick(self, now: float) -> None:
        state = folder_state()
        if state != self.seen and check_documents()["ok"]:
            self.seen = state  # a failed sync is tried again on the next round
        if now >= self.retention_at:
            from rag_lab.storage.retention import main as apply_retention

            if apply_retention([]) == 0:
                self.retention_at = now + _DAY

    def run(self, stop: threading.Event) -> None:
        while True:
            try:
                self.tick(time.monotonic())
            except Exception:
                logger.exception("Maintenance round failed")
            if stop.wait(settings.scan_interval_sec):
                return


def start() -> threading.Event | None:
    """Start the background loop. Returns the event that stops it, or None when scanning is off."""
    if settings.scan_interval_sec <= 0:
        return None
    stop = threading.Event()
    threading.Thread(target=Scanner().run, args=(stop,), daemon=True, name="maintenance").start()
    return stop
