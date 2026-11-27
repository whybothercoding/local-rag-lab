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

# Chroma's anonymous telemetry must never run in tests.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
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
os.environ["BACKUP_DIR"] = os.path.join(_scratch_dir, "backups")
os.environ["DB_URI"] = f"sqlite:///{os.path.join(_scratch_dir, 'checkpoints.db')}"
# Indexes and uploads too: no test may write to the repository's chroma_data/, bm25_indices/, or uploads/.
# knowledge_base/ stays real; tests only read it.
os.environ["CHROMA_PATH"] = os.path.join(_scratch_dir, "chroma")
os.environ["BM25_DIR"] = os.path.join(_scratch_dir, "bm25")
os.environ["UPLOADS_DIR"] = os.path.join(_scratch_dir, "uploads")
# Tests never depend on a running model server; the deterministic synthesizer keeps answers reproducible.
os.environ["LLM_PROVIDER"] = "deterministic"

# Only now may project modules load: settings is built from the environment on first import.
from rag_lab.config import settings  # noqa: E402

# Fail fast if anything imported settings before the redirect above: tests would write real keys and data.
for _field in ("audit_db_path", "access_policy_path", "access_key_path", "data_key_path",
               "anchor_path", "backup_dir", "chroma_path", "bm25_dir", "uploads_dir"):
    if not str(getattr(settings, _field)).startswith(_scratch_dir):
        raise RuntimeError(f"settings.{_field} was built before the test redirect: {getattr(settings, _field)}")
if settings.key_store != "file" or settings.key_envelope or settings.audit_anchor_copy_dir:
    raise RuntimeError("key storage or the anchor copy directory was built before the test redirect")
if not settings.db_uri.startswith(f"sqlite:///{_scratch_dir}"):
    raise RuntimeError(f"settings.db_uri was built before the test redirect: {settings.db_uri}")

TEST_PASSWORD = "correct-horse-battery"


@pytest.fixture(autouse=True)
def _fresh_accelerator_state():
    """A test that makes the native scanner fail must not leave the process looking degraded for the next one."""
    from rag_lab import accel

    accel._state.update(calls=0, noted=False)
    yield
    accel._state.update(calls=0, noted=False)


@pytest.fixture
def rollback_index(tmp_path, monkeypatch):
    """A real, indexed workspace named 'default'. The pipeline retrieves from it; nothing is injected."""
    from rag_lab.ingestion.ingest import ingest_workspace

    source = tmp_path / "kb" / "default"
    source.mkdir(parents=True)
    (source / "company_policy.md").write_text("Rollback SLA is strictly under 5 minutes.", encoding="utf-8")

    store = tmp_path / "store"
    monkeypatch.setattr(settings, "chroma_path", str(store / "chroma"))
    monkeypatch.setattr(settings, "bm25_dir", str(store / "bm25"))
    monkeypatch.setattr(settings, "uploads_dir", str(store / "uploads"))

    assert ingest_workspace("default", str(source)).ok
    return source


def token_for(name: str) -> str:
    """A session token for a test account, as the UI or CLI would issue after a successful sign-in."""
    from rag_lab.security.access import issue_token

    return issue_token(name)


def _seed_access_policy() -> None:
    from rag_lab.security.access import add_user, set_grant, set_user_permissions_everywhere

    add_user("alice", TEST_PASSWORD, admin=True)
    set_user_permissions_everywhere("alice", [])
    set_grant("alice", "default", ["query", "review"])
    set_grant("alice", "ops", ["query", "review"])
    set_grant("alice", "local_rag_lab", ["query", "review"])

    add_user("bob", TEST_PASSWORD)
    set_user_permissions_everywhere("bob", [])
    set_grant("bob", "default", ["query", "review"])
    set_grant("bob", "ops", ["query", "review"])

    add_user("carol", TEST_PASSWORD)
    set_user_permissions_everywhere("carol", [])
    set_grant("carol", "default", ["query"])

    add_user("dave", TEST_PASSWORD)
    set_user_permissions_everywhere("dave", [])


_seed_access_policy()

_original_connect = socket.socket.connect


def offline_connect_guard(self, address):
    """socket.connect replacement for the offline run: Unix domain sockets only."""
    if self.family == socket.AF_UNIX:
        return _original_connect(self, address)
    raise ConnectionError(f"Network access is disabled for offline tests (attempted {address}).")


if os.getenv("RAG_OFFLINE") == "1":
    socket.socket.connect = offline_connect_guard
