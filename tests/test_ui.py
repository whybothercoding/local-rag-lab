"""Streamlit UI smoke tests: every page an account can reach renders without errors, and admin panels work."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rag_lab.security.access import (
    add_user,
    delete_user,
    load_policy,
)
from conftest import TEST_PASSWORD

UI = str(Path(__file__).resolve().parent.parent / "ui.py")
ADMIN_PANELS = {
    "Audit log (administrators)",
    "Accounts (Admin)",
    "Add User Account (Admin)",
    "Two-factor sign-in (Admin)",
}


def _signed_in(name: str) -> AppTest:
    app = AppTest.from_file(UI, default_timeout=120).run()
    app.text_input[0].input(name)
    app.text_input[1].input(TEST_PASSWORD)
    [b for b in app.button if b.label == "Sign in"][0].click().run()
    assert not app.exception, app.exception
    return app


@pytest.fixture
def employee():
    """A throwaway account for the accounts panel; removed afterwards so the shared policy stays as seeded."""
    add_user("uiperson", TEST_PASSWORD)
    yield "uiperson"
    delete_user("uiperson")


def test_admin_page_renders_every_panel_without_errors():
    app = _signed_in("alice")
    labels = {e.label for e in app.sidebar.expander}
    assert ADMIN_PANELS <= labels, labels


def test_non_admin_page_has_no_admin_panels():
    app = _signed_in("carol")
    labels = {e.label for e in app.sidebar.expander}
    assert not (ADMIN_PANELS & labels), labels


def test_role_select_changes_an_accounts_role(employee):
    app = _signed_in("alice")
    app.selectbox(key="role_user_select").set_value(employee).run()
    app.selectbox(key=f"role_select_{employee}").set_value("admin").run()
    app.button(key=f"save_role_{employee}").click().run()
    assert not app.exception, app.exception
    assert load_policy()["users"][employee]["role"] == "admin"


def test_add_user_panel_creates_an_employee():
    app = _signed_in("alice")
    try:
        app.text_input(key="new_user_name").input("uinewbie").run()
        app.text_input(key="new_user_pass").input(TEST_PASSWORD).run()
        app.button(key="create_user_btn").click().run()
        assert not app.exception, app.exception
        assert load_policy()["users"]["uinewbie"]["role"] == "employee"
        assert any("Created employee 'uinewbie'" in s.value.replace("\\", "") for s in app.sidebar.success)
    finally:
        delete_user("uinewbie")


def test_sign_out_clears_second_factor_material_and_typed_secrets():
    """TOTP secrets, recovery codes and typed passwords must not outlive the session: the next admin
    on the same browser would otherwise see the previous admin's second-factor material."""
    app = _signed_in("alice")
    for key in ("totp_enrolment", "recovery_codes", "new_user_pass", "login_code", "totp_current_code", "totp_confirm_code"):
        app.session_state[key] = "sensitive-value"
    sign_out_btn = [b for b in app.sidebar.button if b.label == "Sign out"][0]
    sign_out_btn.click().run()
    assert not app.exception, app.exception
    for key in ("totp_enrolment", "recovery_codes", "new_user_pass", "login_code", "totp_current_code", "totp_confirm_code"):
        assert not app.session_state.get(key), f"sign-out leaked {key}"


def test_session_restores_on_reload_via_query_params():
    """When a signed session token is present in query params, reload bypasses login and restores user state."""
    app = _signed_in("alice")
    token = app.query_params.get("session")
    assert token, "login must record session token in query params"

    # Simulate browser reload with clean session state but preserved URL query params
    reloaded = AppTest.from_file(UI, default_timeout=120)
    reloaded.query_params["session"] = token
    reloaded.run()
    assert not reloaded.exception, reloaded.exception
    assert reloaded.session_state.get("user") == "alice"
    assert reloaded.title[0].value == "Company knowledge"


def test_sign_out_clears_session_and_query_params():
    """Sign out revokes session and clears query params so reload stays on login."""
    app = _signed_in("alice")
    assert app.query_params.get("session")
    sign_out_btn = [b for b in app.sidebar.button if b.label == "Sign out"][0]
    sign_out_btn.click().run()
    assert not app.exception, app.exception
    assert not app.session_state.get("user")
    assert not app.query_params.get("session")


def test_every_screen_shows_the_one_rejection_notice():
    """The reviewer's session, a reloaded thread and the requester's screen must read the same rejection text."""
    source = (Path(UI).parent / "rag_lab" / "ui" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "gen_text == REJECTION_NOTICE" in source
    assert "rejected by" not in source.lower(), "a rejection text is written inline instead of the shared notice"


def test_an_unverified_answer_keeps_its_warning_when_the_chat_is_reloaded():
    source = (Path(UI).parent / "rag_lab" / "ui" / "streamlit_app.py").read_text(encoding="utf-8")
    assert 'if turn.get("unverified") else []' in source


def test_a_quote_answer_renders_each_line_with_its_source_as_plain_text():
    app = _signed_in("alice")
    quote = {"text": "![x](http://attacker.example/p.png) Set the alarm.", "source": "closing.md", "section": "Checklist",
             "modified": "2026-11-27"}
    app.session_state["messages"] = [{"role": "assistant", "content": quote["text"], "quotes": [quote]}]
    app.run()
    assert not app.exception, app.exception
    shown = [t.value for t in app.text]
    assert quote["text"] in shown, "as written, not interpreted as markdown"
    assert "from closing.md | Checklist | file dated 2026-11-27" in shown


def test_thread_messages_keeps_unfinished_repeat_question():
    import ast
    from rag_lab.pipeline.state import REJECTION_NOTICE, UNVERIFIED_PREFIX

    path = Path(__file__).resolve().parent.parent / "rag_lab" / "ui" / "streamlit_app.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "thread_messages")
    ns = {"REJECTION_NOTICE": REJECTION_NOTICE, "UNVERIFIED_PREFIX": UNVERIFIED_PREFIX}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    thread_messages = ns["thread_messages"]

    msgs = thread_messages({
        "history": [{"asked": "Same?", "answer": "Yes.", "quotes": ["Yes."], "released": True}],
        "paused": False,
        "finished": False,
        "question": "Same?",
        "turn_id": "t2",
        "generation": "",
        "citations": [],
        "degraded": ["stale"],
    })
    assert msgs[-1] == {"role": "user", "content": "Same?", "turn_id": "t2"}
    assert msgs[1]["degraded"] == []
