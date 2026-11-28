"""The session token stays in the URL, so it carries its own idle limit: a link left alone stops working."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from rag_lab.security import access
from rag_lab.security.access import issue_token, refresh_token, revoke_sessions, verify_token

UI = str(Path(__file__).resolve().parent.parent / "ui.py")
IDLE, LIMIT = access.IDLE_TIMEOUT_SECONDS, access.TOKEN_TTL_SECONDS
START = 1_000_000


def test_a_token_left_idle_stops_working():
    token = issue_token("dave", now=START)
    assert verify_token(token, now=START + IDLE - 1) == "dave"
    assert verify_token(token, now=START + IDLE + 1) == ""


def test_use_keeps_a_session_alive_until_the_sign_in_is_too_old():
    token, now = issue_token("dave", now=START), START
    while now + IDLE - 60 < START + LIMIT:
        now += IDLE - 60
        token = refresh_token(token, now=now)
        assert verify_token(token, now=now) == "dave"
    assert verify_token(token, now=START + LIMIT - 1) == "dave"
    assert verify_token(token, now=START + LIMIT + 1) == ""
    assert refresh_token(token, now=START + LIMIT + 1) == ""


def test_an_expired_or_revoked_token_cannot_be_refreshed():
    token = issue_token("dave", now=START)
    assert refresh_token(token, now=START + IDLE + 1) == ""
    current = issue_token("dave")
    revoke_sessions("dave")
    assert refresh_token(current) == ""
    assert refresh_token("not-a-token") == ""


def test_an_old_link_opens_the_sign_in_form_not_the_account():
    import time

    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = issue_token("dave", now=time.time() - 2 * 3600)
    app.run()
    assert not app.exception, app.exception
    assert "user" not in app.session_state
    assert [t.label for t in app.text_input][:2] == ["Username", "Password"]
    assert not app.query_params.get("session")


def test_each_screen_update_renews_the_token_in_the_address():
    import time

    old = issue_token("dave", now=time.time() - IDLE + 60)
    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = old
    app.run()
    assert not app.exception, app.exception
    renewed = app.query_params["session"]
    assert renewed != old and verify_token(renewed, now=time.time() + IDLE - 60) == "dave"
