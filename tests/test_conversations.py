"""Who sees what in saved conversations: a held answer stays with the reviewers."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import token_for
from rag_lab.config import settings
from rag_lab.ingestion.ingest import ingest_workspace
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.graph import workflow
from rag_lab.storage.checkpointer import get_checkpointer

UI = str(Path(__file__).resolve().parent.parent / "ui.py")
ANSWER = "Rollback SLA is strictly under 5 minutes."
THREAD = "ui-company-conversations"


@pytest.fixture
def company(tmp_path, monkeypatch):
    """The knowledge base the UI reads, with its own index and checkpoint database."""
    root = tmp_path / "kb"
    (root / "admins").mkdir(parents=True)
    (root / "admins" / "policy.md").write_text(ANSWER, encoding="utf-8")
    (root / "everyone").mkdir()
    (root / "everyone" / "policy.md").write_text(ANSWER, encoding="utf-8")
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(root))
    monkeypatch.setattr(settings, "db_uri", f"sqlite:///{tmp_path / 'checkpoints.db'}")
    assert ingest_workspace("company", str(root)).ok


def _ask(name: str) -> None:
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question="What is the rollback SLA?", principal_token=token_for(name),
                                        workspace_id="company", session_id=THREAD)
        list(workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": THREAD}}))


def _page(name: str) -> AppTest:
    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = token_for(name)
    app.run()
    assert not app.exception, app.exception
    return app


def _shown(app: AppTest) -> str:
    elements = [*app.text, *app.text_area, *app.markdown, *app.caption]
    return "\n".join(str(e.value) for e in elements)


def test_a_held_answer_is_shown_to_the_reviewer_and_not_to_the_person_who_asked(company):
    _ask("carol")  # held by the test setup
    requester = _page("carol")
    assert any("Awaiting" in i.value for i in requester.info)
    assert ANSWER not in _shown(requester)
    assert [t.value for t in _page("alice").text_area] == [ANSWER]
