"""Questions and file names are shown as written: nothing typed by one account can put a link or a remote image on
another's screen."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import token_for
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.graph import workflow
from rag_lab.security.access import account_id, refresh_token
from rag_lab.storage.checkpointer import get_checkpointer

UI = str(Path(__file__).resolve().parent.parent / "ui.py")
HOSTILE = "rollback SLA ![x](http://attacker.example/p.png) **b** $x$ :red[r] `"


def _rendered_as_markdown(app: AppTest) -> str:
    return "\n".join(str(e.value) for e in [*app.markdown, *app.caption, *app.warning, *app.info, *app.error])


def test_a_hostile_question_reaches_the_reviewer_as_plain_text(rollback_index, tmp_path, monkeypatch):
    from rag_lab.config import settings

    monkeypatch.setattr(settings, "db_uri", f"sqlite:///{tmp_path / 'checkpoints.db'}")
    thread = f"ui-company-{account_id('carol')}-hostile"
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question=HOSTILE, principal_token=token_for("carol"),
                                        workspace_id="company", session_id=thread)
        list(workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": thread}}))
    for name in ("alice", "carol"):  # the reviewer, then the person who asked
        app = AppTest.from_file(UI, default_timeout=120)
        app.query_params["session"] = refresh_token(token_for(name))
        app.run()
        assert not app.exception, app.exception
        assert any(HOSTILE in t.value for t in app.text), name
        assert "attacker.example" not in _rendered_as_markdown(app), name


def test_notes_naming_a_file_are_escaped():
    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = refresh_token(token_for("alice"))
    app.run()
    app.session_state["messages"] = [{"role": "assistant", "content": "Answer.", "citations": ["[a] ![i](http://x.example/a)"],
                                      "degraded": ["conflicting_versions: ![i](http://x.example/b).md differs"]}]
    app.run()
    assert not app.exception, app.exception
    assert "![i](" not in _rendered_as_markdown(app)
    assert any("x.example/a" in t.value for t in app.text)
    assert any(r"\!\[i\]\(" in w.value for w in app.warning)


def test_a_typed_account_name_in_the_lockout_message_stays_text():
    from rag_lab.security.access import LOCKOUT_MAX_FAILURES

    name = "![x](http://evil.example/p.png)"
    app = AppTest.from_file(UI, default_timeout=120)
    app.run()
    for _ in range(LOCKOUT_MAX_FAILURES + 1):
        app.text_input[0].input(name)
        app.text_input[1].input("not-the-password-1234")
        app.button[0].click()
        app.run()
    assert not app.exception, app.exception
    assert any("Too many failed sign-ins" in e.value.replace("\\", "") for e in app.error)
    assert "![x](" not in _rendered_as_markdown(app)
