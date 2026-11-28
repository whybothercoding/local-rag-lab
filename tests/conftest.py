"""Shared test setup.

Set RAG_OFFLINE=1 (`make test-offline`) to block every outbound TCP connection made through Python
sockets, including localhost. Unix domain sockets stay available for local IPC.
"""
import atexit
import os
import shutil
import socket
import tempfile

import pytest

# Audit log, access policy, and signing key for tests live in throwaway files, never in data/.
_scratch_dir = tempfile.mkdtemp(prefix="rag-test-")
atexit.register(shutil.rmtree, _scratch_dir, ignore_errors=True)
os.environ["AUDIT_DB_PATH"] = os.path.join(_scratch_dir, "audit.db")
os.environ["ACCESS_POLICY_PATH"] = os.path.join(_scratch_dir, "access_policy.json")
os.environ["ACCESS_KEY_PATH"] = os.path.join(_scratch_dir, "access.key")
os.environ["DATA_KEY_PATH"] = os.path.join(_scratch_dir, "data.key")
os.environ["ANCHOR_PATH"] = os.path.join(_scratch_dir, "audit_anchors.jsonl")
# Keys stay in files under the scratch directory: no test may write to the real OS keychain. The keyring
# library itself is also pointed at its inert backend, so a stray call raises instead of reaching the
# keychain. Tests that exercise the keychain path install an in-memory backend (see tests/test_keystore.py).
os.environ["KEY_STORE"] = "file"
os.environ["KEY_ENVELOPE"] = ""
os.environ["KEY_SERVICE"] = "local-rag-lab-pytest"
os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
# A .env file may set these for real use; tests get no second anchor location unless they ask for one.
os.environ["AUDIT_ANCHOR_COPY_DIR"] = ""
# Seeded admins have no second factor; tests of the requirement turn it on.
os.environ["ADMIN_TOTP_REQUIRED"] = "off"
# No background indexing of the real knowledge_base/ while the UI is under test.
os.environ["SCAN_INTERVAL_SEC"] = "0"
os.environ["BACKUP_DIR"] = os.path.join(_scratch_dir, "backups")
os.environ["DB_URI"] = f"sqlite:///{os.path.join(_scratch_dir, 'checkpoints.db')}"
# The index too: no test may write to the repository's data/. knowledge_base/ stays real and is only read; a test
# that creates a workspace redirects knowledge_base_dir.
os.environ["INDEX_PATH"] = os.path.join(_scratch_dir, "index.db")

# Only now may project modules load: settings is built from the environment on first import.
from rag_lab.config import settings  # noqa: E402

# Fail fast if anything imported settings before the redirect above: tests would write real keys and data.
for _field in ("audit_db_path", "access_policy_path", "access_key_path", "data_key_path",
               "anchor_path", "backup_dir", "index_path"):
    if not str(getattr(settings, _field)).startswith(_scratch_dir):
        raise RuntimeError(f"settings.{_field} was built before the test redirect: {getattr(settings, _field)}")
if settings.key_store != "file" or settings.key_envelope or settings.audit_anchor_copy_dir:
    raise RuntimeError("key storage or the anchor copy directory was built before the test redirect")
if not settings.db_uri.startswith(f"sqlite:///{_scratch_dir}"):
    raise RuntimeError(f"settings.db_uri was built before the test redirect: {settings.db_uri}")

TEST_PASSWORD = "correct-horse-battery"


# Accounts whose answers always wait for review in tests. Both roles release clean answers, so this stands in for a
# failed check: tests of the review flow need a paused thread without staging a grader failure.
HELD_ACCOUNTS = {"alice", "bob", "carol"}


@pytest.fixture(autouse=True)
def _hold_for_review(monkeypatch):
    from rag_lab.pipeline import review

    real = review.authorize

    def authorize(username, workspace_id, permission, path=None):
        if permission == "auto_approve" and username in HELD_ACCOUNTS:
            return False
        return real(username, workspace_id, permission, path)

    monkeypatch.setattr(review, "authorize", authorize)


# Tests never depend on a model server. Answers are picked by a stand-in that matches words, and anything else that
# would call the model (follow-up rewriting) finds it unavailable and takes its fallback. A test that needs a
# particular reply replaces these again.
@pytest.fixture(autouse=True)
def _no_model_server(monkeypatch):
    from rag_lab.ops.eval import stand_in_selector
    from rag_lab.pipeline import ollama, quotes

    def unavailable(*args, **kwargs):
        raise ollama.ModelUnavailableError("tests run without a model server")

    monkeypatch.setattr(quotes, "_chat", stand_in_selector)
    monkeypatch.setattr(ollama, "chat", unavailable)
    monkeypatch.setattr(ollama, "verify_chat_model", lambda client: None)
    monkeypatch.setattr(ollama, "ollama_version", lambda *a, **k: "0.40.16")
    from rag_lab.config import settings

    monkeypatch.setattr(ollama, "ollama_models", lambda *a, **k: {settings.chat_model})


@pytest.fixture
def rollback_index(tmp_path, monkeypatch):
    """A real, indexed workspace named 'default'. The pipeline retrieves from it; nothing is injected."""
    from rag_lab.ingestion.ingest import ingest_workspace

    root = tmp_path / "kb" / "default"
    source = root / "everyone"
    source.mkdir(parents=True)
    (source / "company_policy.md").write_text("Rollback SLA is strictly under 5 minutes.", encoding="utf-8")

    store = tmp_path / "store"
    monkeypatch.setattr(settings, "index_path", str(store / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(store / "knowledge_base"))

    assert ingest_workspace("default", str(root)).ok
    return source


def token_for(name: str) -> str:
    """A session token for a test account, as the UI or CLI would issue after a successful sign-in."""
    from rag_lab.security.access import issue_token

    return issue_token(name)


def _seed_access_policy() -> None:
    from rag_lab.security.access import add_user

    add_user("alice", TEST_PASSWORD, admin=True)
    add_user("bob", TEST_PASSWORD, admin=True)
    add_user("carol", TEST_PASSWORD)
    add_user("dave", TEST_PASSWORD)


_seed_access_policy()

_original_connect = socket.socket.connect


def offline_connect_guard(self, address):
    """socket.connect replacement for the offline run: Unix domain sockets only."""
    if self.family == socket.AF_UNIX:
        return _original_connect(self, address)
    raise ConnectionError(f"Network access is disabled for offline tests (attempted {address}).")


if os.getenv("RAG_OFFLINE") == "1":
    socket.socket.connect = offline_connect_guard


def publish_chunks(workspace: str, ids: list[str], sources: list[str], texts: list[str],
                   clearances: list[str] | None = None) -> None:
    """Write chunks straight into the index, for keyword and clearance tests that need no real embedding."""
    from rag_lab.storage.vector_store import get_vector_store

    clearances = clearances or ["public"] * len(ids)
    metas = [{"source": s, "workspace": workspace, "clearance": c, "id": i} for i, s, c in zip(ids, sources, clearances)]
    get_vector_store().publish(workspace, ids, texts, metas, [[1.0, 0.0]] * len(ids), "test:model")


def indexed_chunks(workspace: str) -> dict:
    """{chunk id: (text, vector, metadata)} as the live index holds them."""
    import json

    import numpy as np

    from rag_lab.storage.vector_store import connect

    conn = connect()
    try:
        rows = conn.execute("SELECT id, text, vector, meta FROM chunks WHERE workspace = ?", (workspace,)).fetchall()
    finally:
        conn.close()
    return {i: (text, np.frombuffer(blob, dtype=np.float32).astype(np.float64), json.loads(meta))
            for i, text, blob, meta in rows}
