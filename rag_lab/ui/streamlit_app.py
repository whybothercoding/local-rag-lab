import atexit
import streamlit as st
import json
import logging
import re
import uuid
from collections import Counter
from collections.abc import Callable
from typing import Any
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from rag_lab.security.access import (
    PolicyIntegrityError,
    add_user,
    begin_totp_enrollment,
    authorize,
    clearance_covers,
    confirm_totp_enrollment,
    disable_totp,
    get_user_clearance,
    is_admin,
    issue_token,
    needs_totp_enrolment,
    refresh_token,
    signed_in_at,
    load_policy,
    owns_conversation,
    recovery_codes_left,
    regenerate_recovery_codes,
    revoke_sessions,
    role_of,
    set_role,
    sign_in,
    totp_enabled,
    verify_token,
    ROLES,
    account_id,
)
from rag_lab.pipeline.graph import workflow
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.state import REJECTION_NOTICE, UNVERIFIED_PREFIX
from rag_lab.security.audit import export_events, list_events, record, verify_anchors, verify_chain
from rag_lab.ops.approve import is_awaiting_approval, list_pending_threads
from rag_lab.storage.checkpointer import close_checkpointer, fetch_checkpoint_threads, open_checkpointer
from rag_lab.config import settings
from rag_lab.storage.workspace_manager import KNOWLEDGE_BASE, get_stats
from rag_lab.ops.insights import flag_answer, summary
from rag_lab.ui import turns
from rag_lab.ops.maintenance import check_documents, last_sync_snapshot
from rag_lab.ops.maintenance import start as start_maintenance

st.set_page_config(page_title="Local Knowledge Hub", layout="wide")


def escaped(text: str) -> str:
    """For a box that renders markdown: every punctuation mark is escaped, so file names and typed text stay text."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)


def render_citations(citations):
    """Renders visual expandable cards showing retrieved document sources."""
    if not citations:
        return
    with st.expander("Retrieved Source Citations", expanded=False):
        for idx, citation in enumerate(citations, 1):
            st.text(f"[{idx}] {citation}")


def render_answer(content: str, quotes=None) -> None:
    """A quote answer is shown line by line with where each came from; as plain text, never as markdown, so a
    document cannot put a link or a remote image on the reader's screen."""
    if not quotes:
        st.text(content)
        return
    for quote in quotes:
        where = [quote.get("source", ""), quote.get("section", "")]
        if quote.get("modified"):
            where.append(f"file dated {quote['modified']}")
        st.text(quote.get("text", ""))
        st.text("from " + " | ".join(part for part in where if part))


def render_degraded(notes) -> None:
    """Shows what went wrong when an answer was produced in a reduced mode, so no one reads it as a full answer."""
    for note in notes or []:
        st.warning(escaped(note if note.startswith(UNVERIFIED_PREFIX) else f"Degraded answer: {note}"))


def report_button(index: int, user: str, workspace: str) -> None:
    """"This is wrong" under an answer. Records the question and the files quoted, never their text."""
    messages = st.session_state.messages
    message = messages[index]
    asked = next((m["content"] for m in reversed(messages[:index]) if m["role"] == "user"), "")
    if not asked:
        return
    if message.get("reported"):
        st.caption("Reported to the administrator.")
        return
    if st.button("This is wrong", key=f"report-{st.session_state.thread_id}-{index}"):
        sources = [q["source"] for q in message.get("quotes") or []]
        flag_answer(user, st.session_state.thread_id, workspace, asked, sources)
        message["reported"] = True
        st.rerun()


def documents_panel(user: str) -> None:
    if st.button("Check documents now", key="check_documents_btn"):
        check_documents(actor=user)
        st.rerun()
    sync = last_sync_snapshot()
    if not sync:
        st.caption("Not checked since the app started.")
        return
    st.caption(f"Last checked {sync['at']} UTC: {sync['files']} files indexed.")
    if sync["error"]:
        st.error(escaped(sync["error"]))
    for line in [*sync["skipped"], *sync["warnings"]]:
        st.text(line)


def quality_panel() -> None:
    if not st.toggle("Show", key="quality_toggle"):
        return
    found = summary()
    st.caption(f"{found['questions']} questions · {len(found['not_found'])} not found · {found['held']} held · "
               f"{len(found['flagged'])} reported wrong · median {found['median_seconds'] or '-'} s")
    for title, questions in (("Reported wrong", found["flagged"]), ("Not found", found["not_found"])):
        if questions:
            st.caption(title)
            st.text("\n".join(questions[:20]))
    for item in found["recent"]:
        st.caption(f"{item['at']} · {item['decision']}")
        st.text(item["question"])
        st.json({"citations": item["citations"], **item["trace"]}, expanded=False)


@st.cache_resource(show_spinner=False)
def background_maintenance():
    return start_maintenance()


def _sign_out(notice: str = "", revoke: bool = False) -> None:
    current_user = st.session_state.get("user")
    if revoke and current_user:
        try:
            revoke_sessions(current_user, actor=current_user)
        except Exception:
            pass
    # Second-factor material and typed secrets must not outlive the session: the next admin to sign
    # in on this browser would otherwise see the previous admin's TOTP secret, recovery codes and
    # pre-filled password.
    for key in (
        "user", "token", "messages", "thread_id", "current_ws", "queue_pick",
        "totp_enrolment", "recovery_codes", "new_user_pass",
        "login_code", "totp_current_code", "totp_confirm_code",
    ):
        st.session_state.pop(key, None)
    st.query_params.clear()
    if notice:
        st.session_state.notice = notice


def login_gate() -> None:
    """Stops the script until a user holds a valid, unexpired session.

    The token is in the address, so a reload keeps the session. It is renewed on every screen update, so a link
    left unused for 30 minutes stops working."""
    held = st.session_state.get("token") or st.query_params.get("session", "")
    if held:
        token = refresh_token(held)
        if token:
            st.session_state.user = verify_token(token)
            st.session_state.token = token
            st.query_params["session"] = token
            return
        _sign_out("Your session has ended: 30 minutes without activity, 8 hours since sign-in, or it was signed out.")

    st.title("Local Knowledge Hub")
    if notice := st.session_state.pop("notice", ""):
        st.info(notice)
    try:
        has_accounts = bool(load_policy()["users"])
    except PolicyIntegrityError as exc:
        st.error(escaped(str(exc)))
        st.stop()
    if not has_accounts:
        st.error("No accounts exist yet. Create one with: make add-user ACCOUNT=<name> ADMIN=1")
        st.stop()

    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        code = st.text_input("Authentication code (only if two-factor sign-in is on)", key="login_code")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        result = sign_in(username, password, code=code)
        if result.ok:
            st.session_state.user = result.username
            st.session_state.token = result.token
            st.query_params["session"] = result.token
            st.rerun()
        message = result.describe()
        if result.reason == "invalid":
            message += " Forgot the password? Ask an administrator to reset it (make set-password ACCOUNT=<name>)."
        st.error(escaped(message))
    st.stop()


def pending_review_panel(engine, thread_id: str, ws_id: str, user: str) -> bool:
    """Show the compliance gate for one paused thread. Returns True while that thread awaits a decision."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    state = engine.get_state(config)
    if not is_awaiting_approval(state):
        return False

    requester = state.values.get("principal", "")
    req_clearance = state.values.get("principal_clearance") or get_user_clearance(requester)
    user_clearance = get_user_clearance(user)
    if user != requester and not clearance_covers(user_clearance, req_clearance):
        st.error(
            f"Clearance restriction: this thread requires '{req_clearance}' clearance "
            f"(your account holds '{user_clearance}')."
        )
        return True

    interrupt_payload: dict[str, Any] = {}
    for task in state.tasks or []:
        if getattr(task, "interrupts", None):
            interrupt_payload = task.interrupts[0].value or {}
            break
    review_reasons = interrupt_payload.get("review_reasons") or []

    st.warning("Candidate answer paused at the compliance approval gate.")
    if notice := st.session_state.pop("review_notice", ""):
        st.error(notice)
    if review_reasons:
        st.caption("Gate triggered by:")
        st.text("\n".join(review_reasons))
    display_q = state.values.get("original_question") or state.values.get("sanitized_question", "")
    asked_q = state.values.get("asked_question") or display_q
    st.caption(f"Question ({req_clearance}):")
    st.text(asked_q)
    if asked_q != display_q:
        st.caption("Read in the conversation as:")
        st.text(display_q)
    if not authorize(user, ws_id, "review") or user == requester:
        # (Clearance was already checked when this panel was opened: the third condition would be unreachable.)
        if user == requester:
            st.info("Awaiting approval from another reviewer (Separation of Duties). An authorized reviewer can approve here or via CLI: `make review`.")
        else:
            st.info("Awaiting a decision from an administrator.")
        return True

    # Below this line only a reviewer: a held answer is not released to anyone else, the person who asked included.
    # Each line with the file and date it comes from: a reviewer choosing between two versions needs both.
    st.caption("Candidate answer:")
    with st.container(border=True):
        render_answer(state.values.get("generation", ""), state.values.get("quotes"))
    render_citations(state.values.get("citations", []))
    render_degraded([note for note in state.values.get("degraded", []) if note not in review_reasons])

    reason = st.text_input("Reason (optional, recorded in the audit log)", key=f"reason-{thread_id}").strip()
    st.caption(f"Your decision will be recorded under **{user}**.")
    col1, col2 = st.columns(2)
    approve_clicked = col1.button("Approve Output", key=f"approve-{thread_id}")
    reject_clicked = col2.button("Reject Output", key=f"reject-{thread_id}")

    if approve_clicked or reject_clicked:
        decision = "approved" if approve_clicked else "rejected"
        resume = {"decision": decision, "approver_token": st.session_state.token, "reason": reason}
        turns.decide(engine, Command(resume=resume), config)
        if turns.still_held(engine, config):
            # The approval was not accepted (a lapsed session, no two-factor, the requester): nothing is released.
            st.session_state["review_notice"] = "That approval was not accepted. The answer is still waiting for a valid reviewer."
        elif thread_id == st.session_state.thread_id:
            final_state = engine.get_state(config)
            if decision == "approved":
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_state.values.get("generation", ""),
                    "quotes": final_state.values.get("quotes", []),
                    "citations": final_state.values.get("citations", []),
                    "degraded": final_state.values.get("degraded", []),
                })
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": REJECTION_NOTICE,
                    "citations": [],
                })
        st.rerun()
    return True


def queue_title(engine, thread_id: str) -> str:
    """Who asked what. It ends in the id's last letters: the browser names a pick by its title, so none may repeat."""
    values = engine.get_state({"configurable": {"thread_id": thread_id}}).values
    question = values.get("asked_question") or values.get("sanitized_question", "")
    short = f"{question[:35]}..." if len(question) > 35 else question
    return f"{values.get('principal', '?')}: {short} · {thread_id[-4:]}"


def review_queue(engine, ws_id: str, user: str, own_thread: str) -> None:
    """Reviewers see other users' paused queries for the active workspace within their clearance."""
    if not authorize(user, ws_id, "review"):
        return
    viewer_clr = get_user_clearance(user)
    pending = [
        tid for tid in list_pending_threads(engine, viewer_clearance=viewer_clr, prefix=f"ui-{ws_id}-", not_asked_by=user)
        if tid.startswith(f"ui-{ws_id}-") and tid != own_thread
    ]
    if not pending:
        return
    with st.expander(f"Review queue: {len(pending)} awaiting decision", expanded=True):
        titles = {tid: queue_title(engine, tid) for tid in pending}
        choice = st.selectbox("Select a query to review", pending, format_func=titles.__getitem__, key="queue_pick")
        pending_review_panel(engine, choice, ws_id, user)


def thread_messages(thread: dict) -> list[dict]:
    """Chat messages for a conversation: every finished turn from its history, then the current one."""
    msgs: list[dict] = []
    turns = [h for h in thread.get("history", []) if isinstance(h, dict)]
    for turn in turns:
        msgs.append({"role": "user", "content": turn.get("asked") or turn.get("question", "")})
        # The warnings and sources stay with their answer after a reload. A turn saved without them keeps the one below.
        flags = [f"{UNVERIFIED_PREFIX} no second person checked this answer"] if turn.get("unverified") else []
        msgs.append({"role": "assistant", "content": turn.get("answer") or REJECTION_NOTICE, "quotes": turn.get("quotes"),
                     "degraded": turn.get("degraded", flags), "citations": turn.get("citations", [])})
    last_asked = turns[-1].get("asked") if turns else None
    if thread["paused"] or not thread["finished"] or thread["question"] != last_asked:
        msgs.append({"role": "user", "content": thread["question"], "turn_id": thread["turn_id"]})
        # Only a finished run has released its answer: one that stopped part way may hold a candidate nobody passed.
        if thread["finished"] and thread["generation"] and not turns:
            msgs.append({"role": "assistant", "content": thread["generation"],
                         "citations": thread["citations"], "degraded": thread["degraded"]})
    if msgs and msgs[-1]["role"] == "assistant" and not thread["paused"] and thread["finished"]:
        msgs[-1].update({"citations": thread["citations"], "degraded": thread["degraded"]})
    return msgs


def thread_prefix(username: str, ws_id: str) -> str:
    """Thread ids carry the account's id, so one account's list is never crowded out by newer threads of others."""
    return f"ui-{ws_id}-{account_id(username)}-"


def run_or_report(run: Callable[[], None]) -> None:
    """Run the pipeline. A stage that raises is reported in the chat, once: a redraw must not run it again."""
    try:
        run()
    except Exception:
        logging.getLogger(__name__).exception("A pipeline stage failed")
        st.session_state.messages.append({"role": "assistant", "content": turns.FAILED_NOTICE})
        st.rerun()


def new_thread_id(username: str, ws_id: str) -> str:
    return thread_prefix(username, ws_id) + uuid.uuid4().hex


def load_user_threads(engine, username: str, ws_id: str) -> list[dict]:
    """Retrieve existing conversation threads for this user in this workspace."""
    prefix = thread_prefix(username, ws_id)
    threads = []
    for tid in fetch_checkpoint_threads(prefix=prefix, limit=50):
        if not tid.startswith(prefix):
            continue
        try:
            state = engine.get_state({"configurable": {"thread_id": tid}})
            if state.values and owns_conversation(username, state.values):
                q = (
                    state.values.get("asked_question")
                    or state.values.get("original_question")
                    or state.values.get("sanitized_question")
                    or state.values.get("question")
                    or ""
                ).strip()
                if not q:
                    continue
                is_paused = state.next == ("human_approval",) and not turns.unfinished(state)
                status_label = ("⏳ Awaiting Review" if is_paused else "⚠️ Not answered" if state.next
                                else "⛔ Rejected" if state.values.get("generation") == REJECTION_NOTICE else "✅ Answered")
                short_q = (q[:32] + "...") if len(q) > 32 else q
                threads.append({
                    "thread_id": tid,
                    "label": f"{short_q} ({status_label})",
                    "question": q,
                    "generation": state.values.get("generation", ""),
                    "citations": state.values.get("citations", []),
                    "degraded": state.values.get("degraded", []),
                    "history": list(state.values.get("history", [])),
                    "turn_id": state.values.get("turn_id", ""),
                    "paused": is_paused,
                    "finished": not state.next,
                })
        except Exception:
            continue
    return threads


def _release_engine(engine) -> None:
    close_checkpointer(engine.checkpointer)


@st.cache_resource(show_spinner=False, on_release=_release_engine)
def compiled_engine(db_uri: str):
    """One checkpointer and compiled graph per server process and database, shared by every session.

    Reruns (every click) reuse them instead of reconnecting and recompiling. The connection is closed when
    the cache entry is released, or at process exit.
    """
    saver = open_checkpointer(db_uri)
    atexit.register(close_checkpointer, saver)
    return workflow.compile(checkpointer=saver)


def totp_panel(user: str) -> None:
    """Enrol, replace recovery codes, turn off, and reset other accounts' two-factor sign-in."""
    if totp_enabled(user):
        st.caption(f"On for **{user}**. Recovery codes left: {recovery_codes_left(user)}.")
        # Not drawn while new codes are on screen: the code just used must not stay readable in its box.
        if "recovery_codes" not in st.session_state:
            current = st.text_input("Authentication or recovery code", key="totp_current_code")
            off_col, new_col = st.columns(2)
            # Both are drawn before either acts: a refused code must not take the other button off the screen.
            off = off_col.button("Turn off", key="totp_off_btn")
            new = new_col.button("New recovery codes", key="totp_recovery_btn")
            try:
                if off:
                    disable_totp(user, current, actor=user)
                    st.session_state.pop("totp_current_code", None)
                    st.rerun()
                if new:
                    st.session_state.recovery_codes = regenerate_recovery_codes(user, current, actor=user)
                    del st.session_state["totp_current_code"]
                    st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(escaped(str(exc)))
    elif "totp_enrolment" in st.session_state:
        enrolment = st.session_state.totp_enrolment
        st.caption("Add this secret to your authenticator app (or open the link on the device), then enter a code.")
        st.code(enrolment.secret)
        st.code(enrolment.uri)
        confirm_code = st.text_input("Code from the app", key="totp_confirm_code")
        if st.button("Confirm", key="totp_confirm_btn"):
            try:
                signed_in = signed_in_at(st.session_state.token)
                st.session_state.recovery_codes = confirm_totp_enrollment(user, confirm_code, actor=user)
                token = issue_token(user, signed_in=signed_in)
                st.session_state.token = token
                st.query_params["session"] = token
                del st.session_state["totp_enrolment"]
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(escaped(str(exc)))
    elif st.button("Set up two-factor sign-in", key="totp_setup_btn"):
        try:
            st.session_state.totp_enrolment = begin_totp_enrollment(user, actor=user)
            st.rerun()
        except (ValueError, PermissionError) as exc:
            st.error(escaped(str(exc)))
    if "recovery_codes" in st.session_state:
        st.warning("Recovery codes: each works once and they are not shown again. Store them somewhere safe.")
        st.code("\n".join(st.session_state.recovery_codes))
        if st.button("I saved them", key="totp_codes_saved_btn"):
            del st.session_state["recovery_codes"]
            st.rerun()
    if not needs_totp_enrolment(user):
        enrolled = sorted(
            name for name, info in load_policy()["users"].items() if info.get("totp") and name != user
        )
        if enrolled:
            st.divider()
            reset_target = st.selectbox("Reset another account's two-factor sign-in", enrolled, key="totp_reset_select")
            if st.button("Reset (signs them out)", key="totp_reset_btn"):
                try:
                    disable_totp(reset_target, actor=user)
                    st.rerun()
                except (ValueError, PermissionError) as exc:
                    st.error(escaped(str(exc)))


background_maintenance()
login_gate()
user = st.session_state.user
admin = is_admin(user)

# An administrator without two-factor sign-in sees only the enrolment: no documents, no queue, no admin panels.
# It stays up while the new recovery codes are on screen, so they are not lost in a collapsed sidebar panel.
if needs_totp_enrolment(user) or (settings.admin_totp_required and "recovery_codes" in st.session_state):
    if needs_totp_enrolment(user):
        st.title("Set up two-factor sign-in")
        st.info("Administrator accounts need two-factor sign-in before they can be used.")
    else:  # on already: this screen only holds the new codes until they are saved
        st.title("Save your recovery codes")
    totp_panel(user)
    if st.button("Sign out", key="totp_gate_sign_out"):
        _sign_out(revoke=True)
        st.rerun()
    st.stop()

# --- SIDEBAR: ACCOUNT CONTROLS ---
st.sidebar.title("Local RAG Lab")
st.sidebar.caption(f"Signed in as **{user}**{' (admin)' if admin else ''}")
if st.sidebar.button("Sign out"):
    _sign_out(revoke=True)
    st.rerun()

if admin:
    with st.sidebar.expander("Audit log (administrators)"):
        if st.button("Verify chain and anchors"):
            chain_ok, bad_seq, count = verify_chain()
            if chain_ok:
                st.success(f"Chain intact: {count} records.")
            else:
                st.error(f"Chain broken at seq {bad_seq}.")
            anchors_ok, problems, anchor_count = verify_anchors()
            if anchor_count == 0:
                st.info("No anchors yet. Run make audit-anchor (set AUDIT_ANCHOR_COPY_DIR to keep a second copy elsewhere).")
            elif anchors_ok:
                st.success(f"{anchor_count} anchors match the log.")
            for problem in problems:
                st.error(escaped(problem))
        st.caption("Most recent events (payloads decrypted for administrators):")
        for event in list_events(limit=10):
            st.caption(f"{event['ts'][:19]} · {event['event_type']} · {event['workspace_id'] or '-'}")
        if st.button("Prepare export"):
            export = export_events()
            # Exporting decrypted records is itself recorded in the chain.
            record("audit_export", workspace_id="", session_id="", data={"actor": user, "records": len(export)})
            payload = "\n".join(json.dumps(event, sort_keys=True) for event in export)
            st.download_button("Download audit export (JSON lines)", payload, file_name="audit-export.jsonl")

if admin:
    with st.sidebar.expander("Documents (Admin)"):
        documents_panel(user)
    with st.sidebar.expander("Questions and quality (Admin)"):
        quality_panel()

active_ws = KNOWLEDGE_BASE
stats = get_stats()
st.sidebar.caption(f"Knowledge base: **{stats['files']}** files, **{stats['chunks']}** passages")

engine = compiled_engine(settings.db_uri)

user_threads = load_user_threads(engine, user, active_ws)

# Auto-restore thread: first check query param/state, then newest thread
target_tid = st.session_state.get("thread_id") or st.query_params.get("thread")
target_thread = next((t for t in user_threads if t["thread_id"] == target_tid), None) if target_tid else None

if not st.session_state.get("thread_id") or "messages" not in st.session_state:
    if target_thread:
        st.session_state.thread_id = target_thread["thread_id"]
        st.session_state.messages = thread_messages(target_thread)
    elif user_threads:
        latest = user_threads[0]
        st.session_state.thread_id = latest["thread_id"]
        st.session_state.messages = thread_messages(latest)
    else:
        st.session_state.thread_id = new_thread_id(user, active_ws)
        st.session_state.messages = []

if st.session_state.get("thread_id"):
    st.query_params["thread"] = st.session_state.thread_id

# Sidebar: Conversation History
with st.sidebar.expander(f"Conversations ({len(user_threads)})", expanded=True):
    if st.button("➕ New Chat", use_container_width=True, key="new_chat_btn"):
        st.session_state.thread_id = new_thread_id(user, active_ws)
        st.session_state.messages = []
        st.query_params["thread"] = st.session_state.thread_id
        st.rerun()

    if user_threads:
        # Titles must differ: the browser names a pick by its title, so with two alike it can open the other one and
        # drop the question just typed.
        titles = Counter(t["label"] for t in user_threads)
        opts = {t["thread_id"]: t["label"] if titles[t["label"]] == 1 else f"{t['label']} · {t['thread_id'][-4:]}"
                for t in user_threads}
        curr_tid = st.session_state.get("thread_id", "")
        if curr_tid and curr_tid not in opts:
            opts[curr_tid] = "➕ New Chat (in progress)"

        opt_keys = list(opts.keys())
        curr_idx = opt_keys.index(curr_tid) if curr_tid in opt_keys else 0
        selected_tid = st.selectbox(
            "Select conversation",
            options=opt_keys,
            format_func=lambda tid: opts[tid],
            index=curr_idx,
            # A new widget whenever the current chat or the list changes. The browser remembers a widget's last pick
            # and would send it back: after New Chat that switched to the old conversation and dropped the question.
            key=f"thread_selector-{hash((curr_tid, *opts.items()))}",
        )
        if selected_tid != curr_tid:
            st.session_state.thread_id = selected_tid
            st.query_params["thread"] = selected_tid
            target = next((t for t in user_threads if t["thread_id"] == selected_tid), None)
            if target:
                st.session_state.messages = thread_messages(target)
            else:
                st.session_state.messages = []
            st.rerun()

if admin:
    # 1. Accounts: one role each. Employees ask; administrators also review and manage.
    with st.sidebar.expander("Accounts (Admin)"):
        accounts = load_policy()["users"]
        st.caption("  \n".join(f"**{name}**: {role_of(info)}" for name, info in sorted(accounts.items())))
        selected_user = st.selectbox("Account", sorted(accounts), key="role_user_select")
        curr_role = role_of(accounts[selected_user]) or "employee"
        new_role = st.selectbox("Role", list(ROLES), index=list(ROLES).index(curr_role), key=f"role_select_{selected_user}")
        if new_role != curr_role and st.button("Change role (signs them out)", use_container_width=True,
                                               key=f"save_role_{selected_user}"):
            try:
                set_role(selected_user, new_role, actor=user)
                st.success(escaped(f"'{selected_user}' is now an {new_role}."))
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(escaped(str(exc)))

    # 1b. Add New User Account
    with st.sidebar.expander("Add User Account (Admin)"):
        # Emptied once the account exists, before the fields are drawn: an initial password must not stay readable.
        if st.session_state.pop("clear_new_user", False):
            st.session_state.new_user_name = ""
            st.session_state.new_user_pass = ""
        new_u_name = st.text_input("New Username", key="new_user_name").strip()
        new_u_pass = st.text_input("Initial Password (min 12 chars)", type="password", key="new_user_pass")
        new_u_role = st.selectbox("Role", ["employee", "admin"], key="new_user_role")
        if st.button("Create User", use_container_width=True, key="create_user_btn"):
            try:
                add_user(new_u_name, new_u_pass, admin=new_u_role == "admin", actor=user)
                st.session_state.account_notice = f"Created {new_u_role} '{new_u_name.lower()}'."
                st.session_state.clear_new_user = True
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(escaped(str(exc)))
        if notice := st.session_state.pop("account_notice", None):
            st.success(escaped(notice))

    # 1c. Two-factor sign-in for the signed-in administrator
    with st.sidebar.expander("Two-factor sign-in (Admin)"):
        totp_panel(user)


# --- MAIN CHAT AREA ---
st.title("Company knowledge")

# Display conversation history
for index, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_answer(msg["content"], msg.get("quotes"))
        else:
            st.text(msg["content"])
        render_degraded(msg.get("degraded"))
        if msg.get("citations"):
            render_citations(msg["citations"])
        if msg["role"] == "assistant" and msg["content"] not in (REJECTION_NOTICE, turns.FAILED_NOTICE):
            report_button(index, user, KNOWLEDGE_BASE)

config: RunnableConfig = {"configurable": {"thread_id": st.session_state.thread_id}}

# A button pressed while a question is being answered stops the pipeline between two stages. Finish it now: nothing
# else would, and a run stopped just before the review stage would look like an answer waiting for a reviewer.
# The saved state is read only under the conversation's lock: while a run is going it can lag behind what is executing.
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    with st.spinner("Searching the documents..."):
        run_or_report(lambda: turns.finish(engine, config, st.session_state.messages[-1].get("turn_id", "")))

review_queue(engine, active_ws, user, own_thread=st.session_state.thread_id)
# A failed run waits for nobody, even when it stopped in the review stage.
failed = bool(st.session_state.messages) and st.session_state.messages[-1]["content"] == turns.FAILED_NOTICE
paused = not failed and pending_review_panel(engine, st.session_state.thread_id, active_ws, user)

# Sync completed answer back into chat if approved/rejected externally (e.g. via CLI or another reviewer tab)
if not paused and st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    completed_state = engine.get_state(config)
    # Only this question's own answer: the thread may still hold the previous one, when a run was interrupted.
    asked = st.session_state.messages[-1].get("turn_id", "")
    if (completed_state.values and not completed_state.next and completed_state.values.get("generation")
            and completed_state.values.get("turn_id", "") == asked):
        gen_text = completed_state.values.get("generation", "")
        # review.py stores the rejection notice.
        rejected = gen_text == REJECTION_NOTICE
        cites = [] if rejected else completed_state.values.get("citations", [])
        deg = [] if rejected else completed_state.values.get("degraded", [])
        st.session_state.messages.append({
            "role": "assistant",
            "content": gen_text,
            "quotes": [] if rejected else completed_state.values.get("quotes", []),
            "citations": cites,
            "degraded": deg,
        })
        st.rerun()

can_query = authorize(user, active_ws, "query")
user_query = st.chat_input(
    "Ask about the company documents..." if can_query else "Your account may not ask questions.",
    disabled=paused or not can_query,
    # Closed while a question is being answered: a second one would interrupt the first.
    submit_mode="disable",
)

if user_query:
    # A conversation keeps its thread, so follow-up questions are read with the earlier turns ("New Chat"
    # starts a fresh one). The input box is disabled while the thread waits for a review decision.

    turn_id = uuid.uuid4().hex
    st.session_state.messages.append({"role": "user", "content": user_query, "turn_id": turn_id})
    with st.chat_message("user"):
        st.text(user_query)

    inputs = prepare_pipeline_input(
        workspace_id=active_ws,
        session_id=st.session_state.thread_id,
        principal_token=st.session_state.token,
        question=user_query,
        turn_id=turn_id,
    )

    with st.spinner("Searching the documents..."):
        run_or_report(lambda: turns.ask(engine, inputs, config))

    state = engine.get_state(config)

    if state.next == ("human_approval",):
        # The review panel renders on the next run.
        st.rerun()

    ans = state.values.get("generation", "No answer generated.")
    citations = state.values.get("citations", [])
    degraded = state.values.get("degraded", [])
    st.session_state.messages.append({
        "role": "assistant",
        "content": ans,
        "quotes": state.values.get("quotes", []),
        "citations": citations,
        "degraded": degraded,
    })
    with st.chat_message("assistant"):
        render_answer(ans, state.values.get("quotes", []))
        render_degraded(degraded)
        if citations:
            render_citations(citations)
    st.rerun()
