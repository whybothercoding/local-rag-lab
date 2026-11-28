"""`make status` asks the vector store."""
from rag_lab.storage import vector_store as vs
from rag_lab.storage.vector_store import VectorStore, vector_store_status


def test_the_vector_store_line_names_the_store_and_the_count_without_a_credential():
    healthy, line = vector_store_status()
    assert healthy and line.startswith("SQLite index at ") and "workspace(s)" in line


def test_a_dead_vector_store_is_reported_unhealthy(monkeypatch):
    def down(self):
        raise ConnectionError("down")

    monkeypatch.setattr(VectorStore, "workspaces", down)
    healthy, line = vector_store_status()
    assert not healthy and "is unreadable (ConnectionError)" in line


def test_status_exits_1_when_the_vector_store_is_down(rollback_index, capsys, monkeypatch):
    from rag_lab.storage.workspace_manager import print_status

    monkeypatch.setattr(vs, "vector_store_status", lambda: (False, "SQLite index at x is unreadable (OSError): search is unavailable"))
    monkeypatch.setattr("rag_lab.storage.workspace_manager.vector_store_status", vs.vector_store_status)
    code = print_status()
    out = capsys.readouterr().out
    assert code == 1 and "[!!] Vector store        : SQLite index at x is unreadable" in out


def test_status_is_healthy_by_default(rollback_index, capsys, monkeypatch):
    from rag_lab.storage.workspace_manager import print_status

    code = print_status()
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[OK] Vector store        : SQLite index at" in out
    assert isinstance(vs.get_vector_store(), VectorStore)
