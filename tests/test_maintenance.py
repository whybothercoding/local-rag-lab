"""The running app's own housekeeping, the "this is wrong" report and the administrator's summary."""
import threading
from pathlib import Path

import pytest

from rag_lab.config import settings
from rag_lab.ingestion import ingest
from rag_lab.ops import insights, maintenance
from rag_lab.security.audit import export_events, harvest_feedback
from rag_lab.storage import retention
from conftest import indexed_chunks

UI = str(Path(__file__).resolve().parents[1] / "ui.py")


@pytest.fixture
def knowledge(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(tmp_path / "kb"))
    (tmp_path / "kb" / "everyone").mkdir(parents=True)
    (tmp_path / "kb" / "everyone" / "a.md").write_text("The shop opens at nine.")
    runs: list[int] = []
    monkeypatch.setattr(retention, "main", lambda argv: runs.append(1) or 0)
    maintenance.last_sync.clear()
    return tmp_path / "kb", runs


def test_a_round_indexes_only_after_a_change_and_applies_retention_daily(knowledge, monkeypatch):
    kb, retention_runs = knowledge
    syncs: list[str] = []
    real = maintenance.sync_knowledge_base
    monkeypatch.setattr(maintenance, "sync_knowledge_base", lambda **k: syncs.append(k["actor"]) or real(**k))
    scanner = maintenance.Scanner()
    scanner.tick(0)
    scanner.tick(60)
    assert len(syncs) == 1 and len(retention_runs) == 1
    (kb / "everyone" / "b.md").write_text("Deposits are 20 euros.")
    (kb / "loose.md").write_text("Filed nowhere.")
    scanner.tick(90_000)
    assert len(syncs) == 2 and len(retention_runs) == 2
    assert {m["source"] for _, _, m in indexed_chunks("company").values()} == {"everyone/a.md", "everyone/b.md"}
    assert any("loose.md" in line for line in maintenance.last_sync["skipped"])


def test_only_changed_files_are_parsed_again(knowledge, monkeypatch):
    kb, _ = knowledge
    parsed: list[str] = []
    real = ingest.extract_text_from_file
    monkeypatch.setattr(ingest, "extract_text_from_file", lambda path: parsed.append(path.name) or real(path))
    (kb / "everyone" / "b.md").write_text("Deposits are 20 euros.")
    maintenance.check_documents()
    (kb / "everyone" / "b.md").write_text("Deposits are 30 euros now.")
    maintenance.check_documents()
    assert sorted(parsed) == ["a.md", "b.md", "b.md"]


def test_reports_and_misses_reach_the_admin_summary_and_the_harvest(knowledge):
    before = len(insights.summary()["flagged"])
    insights.flag_answer("dave", "s", "company", "When do we open? Mail me at a@b.example", ["everyone/a.md"])
    flagged = insights.summary()["flagged"]
    assert len(flagged) == before + 1 and "When do we open?" in flagged[0] and "a@b.example" not in flagged[0]
    assert any(c["question"] == flagged[0] and c["expected_sources"] == ["everyone/a.md"] for c in harvest_feedback())


def test_a_reader_reports_an_answer_and_the_admin_sees_the_panels(rollback_index):
    from test_ui import _signed_in

    app = _signed_in("alice")
    app.chat_input[0].set_value("What is the rollback SLA?").run()
    assert not app.exception, app.exception
    next(b for b in app.button if b.label == "This is wrong").click().run()
    assert not app.exception, app.exception
    assert any(e["event_type"] == "answer_flagged" for e in export_events())
    app.toggle(key="quality_toggle").set_value(True).run()
    assert not app.exception, app.exception
    assert any("reported wrong" in c.value for c in app.sidebar.caption)
    decision = next(e for e in reversed(export_events()) if e["event_type"] == "hitl_decision")
    assert "retrieval_latency_ms" in decision["data"]["trace"]


def test_scanner_tick_retries_retention_when_apply_retention_fails(monkeypatch):
    from rag_lab.ops.maintenance import Scanner
    import rag_lab.storage.retention as retention

    scanner = Scanner()
    scanner.seen = ()
    monkeypatch.setattr("rag_lab.ops.maintenance.folder_state", lambda: ())
    monkeypatch.setattr(retention, "main", lambda _argv: 1)
    scanner.tick(100.0)
    assert scanner.retention_at == 0.0

    monkeypatch.setattr(retention, "main", lambda _argv: 0)
    scanner.tick(100.0)
    assert scanner.retention_at > 100.0


def test_the_last_report_is_readable_while_a_sync_runs(monkeypatch):
    from rag_lab.ops import maintenance

    started, release, read = threading.Event(), threading.Event(), threading.Event()

    def slow(actor):
        started.set()
        release.wait(10)
        raise RuntimeError("stopped")

    monkeypatch.setattr(maintenance, "sync_knowledge_base", slow)
    monkeypatch.setattr(maintenance, "last_sync", {})
    sync = threading.Thread(target=maintenance.check_documents)
    sync.start()
    assert started.wait(5)
    reader = threading.Thread(target=lambda: (maintenance.last_sync_snapshot(), read.set()))
    reader.start()
    try:
        assert read.wait(2)
    finally:
        release.set()
        sync.join()
        reader.join()
