"""The macOS service: what launchd is asked to run, the nightly backup, and what `make status` says about it."""
import json
import plistlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from rag_lab.config import ROOT, settings
from rag_lab.ops import service


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Its own backup folder, knowledge base and LaunchAgents folder; launchctl is recorded, never run."""
    monkeypatch.setattr(settings, "backup_dir", str(tmp_path / "backups"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(tmp_path / "kb"))
    (tmp_path / "kb" / "everyone").mkdir(parents=True)
    (tmp_path / "kb" / "everyone" / "a.md").write_text("We open at nine.", encoding="utf-8")
    monkeypatch.setattr(service, "agents_dir", lambda: tmp_path / "LaunchAgents")
    calls: list[tuple] = []
    monkeypatch.setattr(service, "_launchctl", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(service, "ROOT", tmp_path / "project")
    return tmp_path, calls


def test_the_jobs_use_absolute_paths_and_the_project_folder():
    for job in service.JOBS:
        found = service.plist_for(job)
        plistlib.dumps(found)
        assert Path(found["ProgramArguments"][0]).is_absolute() and found["WorkingDirectory"] == str(ROOT)
        assert found["Label"] == f"local.rag-lab.{job}" and found["Umask"] == 0o077
    ui, nightly = service.plist_for("ui"), service.plist_for("backup")
    assert ui["EnvironmentVariables"]["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert ui["KeepAlive"] and ui["RunAtLoad"] and str(ROOT / "ui.py") in ui["ProgramArguments"]
    assert nightly["StartCalendarInterval"]["Hour"] == service.BACKUP_HOUR and nightly["ProgramArguments"][-1] == "nightly"


def test_install_and_uninstall_touch_only_this_projects_jobs(machine):
    tmp_path, calls = machine
    other = tmp_path / "LaunchAgents" / "com.example.other.plist"
    other.parent.mkdir(parents=True)
    other.write_text("theirs")
    assert [p.name for p in service.install()] == ["local.rag-lab.ui.plist", "local.rag-lab.backup.plist"]
    assert sum(call[0] == "bootstrap" for call in calls) == 2
    assert len(service.uninstall()) == 2
    assert [p.name for p in other.parent.iterdir()] == ["com.example.other.plist"]
    assert service.uninstall() == []


def test_the_nightly_job_verifies_its_backup_and_status_reports_its_age(machine):
    assert service.backup_status()[0] == "--"
    assert service.nightly() == 0
    marker, line = service.backup_status()
    assert marker == "OK" and "verified 0 h ago" in line
    late = datetime.now(UTC) + timedelta(hours=service.STALE_AFTER_HOURS + 1)
    assert "older than" in service.backup_status(now=late)[1]


def test_a_scheduled_backup_that_has_never_verified_is_a_fault(machine):
    service.install()
    assert service.backup_status()[0] == "!!"


def test_a_backup_that_does_not_verify_removes_nothing(machine, monkeypatch):
    removed: list = []
    monkeypatch.setattr(service.backup, "verify", lambda target: ["audit.db does not match its checksum"])
    monkeypatch.setattr(service, "prune_backups", lambda *a, **k: removed.append(a))
    assert service.nightly() == 1
    assert removed == [] and not (Path(settings.backup_dir) / service.VERIFIED).exists()


def test_only_old_backups_of_ours_are_dropped_and_never_the_newest(tmp_path):
    names = [f"backup-202611{day:02d}T020000Z" for day in range(1, 8)]
    for name in [*names, "backup-by-hand", "photos"]:
        (tmp_path / name).mkdir()
    for name in names:
        (tmp_path / name / service.GOOD).touch()
    assert service.prune_backups(tmp_path, keep=3) == sorted(names[:4], reverse=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*names[4:], "backup-by-hand", "photos"])
    assert service.prune_backups(tmp_path, keep=0) == sorted(names[4:6], reverse=True)
    assert (tmp_path / names[6]).exists()
    assert json.dumps(names)


def test_backups_that_never_verified_take_no_place_among_the_good_ones(machine, monkeypatch):
    """Nights that fail part way, or do not verify, must not push good backups out."""
    root = Path(settings.backup_dir)
    good = [f"backup-202611{day:02d}T020000Z" for day in range(1, 4)]
    broken = [f"backup-202611{day:02d}T020000Z" for day in range(4, 17)]
    for name in [*good, *broken]:
        (root / name).mkdir(parents=True)
    for name in good:
        (root / name / service.GOOD).touch()
    assert service.nightly() == 0
    assert [name for name in [*good, *broken] if not (root / name).is_dir()] == []


def test_a_nightly_backup_is_marked_good_only_once_it_verifies(machine, monkeypatch):
    assert service.nightly() == 0
    assert len(list(Path(settings.backup_dir).glob(f"*/{service.GOOD}"))) == 1
    monkeypatch.setattr(service.backup, "create", lambda: _empty(Path(settings.backup_dir) / "backup-20991231T020000Z"))
    assert service.nightly() == 1
    assert not (Path(settings.backup_dir) / "backup-20991231T020000Z" / service.GOOD).exists()


def _empty(directory: Path) -> Path:
    directory.mkdir()
    return directory
