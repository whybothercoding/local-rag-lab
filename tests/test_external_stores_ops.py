"""`make status` asks the vector store."""
from rag_lab.storage import vector_store as vs
from rag_lab.storage.vector_store import ChromaStore, vector_store_status


def test_the_vector_store_line_names_the_store_and_the_count_without_a_credential():
    healthy, line = vector_store_status()
    assert healthy and line.startswith("embedded Chroma at ") and "workspace(s)" in line


def test_a_dead_vector_store_is_reported_unhealthy(monkeypatch):
    def down(self):
        raise ConnectionError("down")

    monkeypatch.setattr(ChromaStore, "workspaces", down)
    healthy, line = vector_store_status()
    assert not healthy and "is unreachable (ConnectionError)" in line


def test_status_exits_1_when_the_vector_store_is_down(rollback_index, capsys, monkeypatch):
    from rag_lab import accel
    from rag_lab.storage.workspace_manager import print_status

    monkeypatch.setattr(accel, "status", lambda: accel.AccelStatus("preferred", True, version="test"))
    monkeypatch.setattr(vs, "vector_store_status", lambda: (False, "embedded Chroma at x is unreachable (OSError): dense retrieval is unavailable"))
    monkeypatch.setattr("rag_lab.storage.workspace_manager.vector_store_status", vs.vector_store_status)
    code = print_status()
    out = capsys.readouterr().out
    assert code == 1 and "[!!] Vector store        : embedded Chroma at x is unreachable" in out


def test_status_is_healthy_by_default(rollback_index, capsys, monkeypatch):
    from rag_lab import accel
    from rag_lab.storage.workspace_manager import print_status

    monkeypatch.setattr(accel, "status", lambda: accel.AccelStatus("preferred", True, version="test"))
    code = print_status()
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[OK] Vector store        : embedded Chroma at" in out
    assert isinstance(vs.get_vector_store(), ChromaStore)
