#!/usr/bin/env python3
"""Run the app as a macOS service: the UI starts when you log in and restarts if it stops, and a nightly job backs up,
verifies the new backup, anchors the audit log and drops old backups.

LaunchAgents, not daemons: they run as the logged-in user, who owns the files and the keychain. So they start at
login, not at power-on.
"""
from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_lab.config import ROOT, settings
from rag_lab.security.audit import AnchorCopyError, anchor
from rag_lab.storage import backup

LABEL = "local.rag-lab"
JOBS = ("ui", "backup")
BACKUP_HOUR = 2
KEEP_BACKUPS = 14
# Written after a backup has verified; `make status` reads its date.
VERIFIED = "last-verified.json"
# Put inside a backup once it has verified. Only marked backups are counted, and only they are ever dropped.
GOOD = ".verified"
STALE_AFTER_HOURS = 48
_BACKUP_NAME = re.compile(r"backup-\d{8}T\d{6}Z")


def agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


def plist_for(job: str, label: str = LABEL, env: dict[str, str] | None = None) -> dict[str, Any]:
    """The launchd definition of one job. Absolute paths throughout: launchd has no shell and no useful PATH."""
    logs = ROOT / "data" / "logs"
    # Not resolve(): the venv's python is a link, and following it would lose the venv.
    python = os.path.abspath(sys.executable)
    definition: dict[str, Any] = {
        "Label": f"{label}.{job}",
        "WorkingDirectory": str(ROOT),
        "StandardOutPath": str(logs / f"{job}.log"),
        "StandardErrorPath": str(logs / f"{job}.log"),
        "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin", **(env or {})},
        "Umask": 0o077,
    }
    if job == "ui":
        definition.update(ProgramArguments=[python, "-m", "streamlit", "run", str(ROOT / "ui.py")],
                          RunAtLoad=True, KeepAlive=True)
        definition["EnvironmentVariables"]["STREAMLIT_SERVER_HEADLESS"] = "true"
        # As in .streamlit/config.toml, and again here: nothing leaves the machine.
        definition["EnvironmentVariables"]["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    elif job == "backup":
        # A Mac asleep at that hour runs the job when it wakes.
        definition.update(ProgramArguments=[python, "-m", "rag_lab.ops.service", "nightly"],
                          StartCalendarInterval={"Hour": BACKUP_HOUR, "Minute": 0})
    else:
        raise ValueError(f"unknown job {job!r}")
    return definition


def prune_backups(root: Path, keep: int = KEEP_BACKUPS) -> list[str]:
    """Delete all but the newest `keep` verified backups. Anything else, a part-written or failed backup included, is
    left alone and takes no place among them."""
    ours = sorted((p for p in root.iterdir() if _BACKUP_NAME.fullmatch(p.name) and (p / GOOD).is_file()), reverse=True)
    for old in ours[max(keep, 1):]:
        shutil.rmtree(old)
    return [p.name for p in ours[max(keep, 1):]]


def nightly() -> int:
    """Back up, verify what was just written, anchor the audit log. Old backups go only after a good new one."""
    target = backup.create()
    problems = backup.verify(target)
    if problems:
        for problem in problems:
            print(f"Backup FAILED verification: {problem}", file=sys.stderr)
        return 1
    (target / GOOD).touch()
    root = Path(settings.backup_dir)
    (root / VERIFIED).write_text(json.dumps({"backup": target.name, "at": datetime.now(UTC).isoformat()}), encoding="utf-8")
    dropped = prune_backups(root) if target.parent == root else []
    print(f"Backup verified: {target}" + (f"; removed {len(dropped)} old one(s)" if dropped else ""))
    try:
        anchor()
    except AnchorCopyError as exc:
        print(f"Anchored, but the second copy is NOT up to date: {exc}", file=sys.stderr)
        return 1
    return 0


def backup_status(now: datetime | None = None) -> tuple[str, str]:
    """(marker, line) for `make status`: how old the newest verified scheduled backup is."""
    scheduled = (agents_dir() / f"{LABEL}.backup.plist").exists()
    try:
        last = json.loads((Path(settings.backup_dir) / VERIFIED).read_text(encoding="utf-8"))
        hours = ((now or datetime.now(UTC)) - datetime.fromisoformat(last["at"])).total_seconds() / 3600
    except (OSError, ValueError, KeyError, TypeError):
        if scheduled:
            return "!!", "scheduled, but no backup has verified yet (see data/logs/backup.log)"
        return "--", "none scheduled ('make service-install')"
    line = f"{last['backup']}, verified {hours:.0f} h ago"
    if hours > STALE_AFTER_HOURS:
        return ("!!" if scheduled else "--"), f"{line}: older than {STALE_AFTER_HOURS} h (see data/logs/backup.log)"
    return "OK", line


def _launchctl(*arguments: str, check: bool = True) -> None:
    subprocess.run(["launchctl", *arguments], check=check, capture_output=not check)


def install(label: str = LABEL, env: dict[str, str] | None = None) -> list[Path]:
    (ROOT / "data" / "logs").mkdir(parents=True, exist_ok=True)
    agents_dir().mkdir(parents=True, exist_ok=True)
    domain = f"gui/{os.getuid()}"
    written = []
    for job in JOBS:
        path = agents_dir() / f"{label}.{job}.plist"
        _launchctl("bootout", f"{domain}/{label}.{job}", check=False)  # replacing an earlier install
        path.write_bytes(plistlib.dumps(plist_for(job, label, env)))
        _launchctl("bootstrap", domain, str(path))
        written.append(path)
    return written


def uninstall(label: str = LABEL) -> list[Path]:
    """Stop and remove this project's two jobs, nothing else."""
    removed = []
    for job in JOBS:
        _launchctl("bootout", f"gui/{os.getuid()}/{label}.{job}", check=False)
        path = agents_dir() / f"{label}.{job}.plist"
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the app as a macOS service")
    parser.add_argument("action", choices=["install", "uninstall", "nightly"])
    args = parser.parse_args(argv)
    if args.action == "nightly":
        return nightly()
    if sys.platform != "darwin":
        print("The service targets are for macOS. Elsewhere, run 'make ui' and 'make backup' from your own scheduler.")
        return 1
    if args.action == "install":
        for path in install():
            print(f"Installed {path}")
        print(f"The UI is starting on http://127.0.0.1:8501 and runs at each login; a backup runs daily at {BACKUP_HOUR:02d}:00 "
              f"into {settings.backup_dir}. Logs: data/logs/. 'make status' shows the newest verified backup.")
    else:
        removed = uninstall()
        print(f"Removed {len(removed)} job(s)." if removed else "No jobs were installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
