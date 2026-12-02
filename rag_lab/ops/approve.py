#!/usr/bin/env python3
import sys
import argparse
import getpass
import logging
from langgraph.types import Command

# Import workflow and checkpointer factory
from rag_lab.security.access import (
    authorize,
    clearance_covers,
    get_user_clearance,
    needs_totp_enrolment,
    issue_token,
    prompt_second_factor,
    sign_in,
    verify_token,
)
from rag_lab.pipeline.graph import workflow
from rag_lab.storage.checkpointer import get_checkpointer, fetch_checkpoint_threads, review_lock
from rag_lab.storage.workspace_manager import KNOWLEDGE_BASE

logger = logging.getLogger("HITL-Operator-CLI")

MAX_SIGN_IN_ATTEMPTS = 3


def is_awaiting_approval(state) -> bool:
    """True only when the graph is halted at human_approval with an active interrupt."""
    return bool(
        state is not None
        and state.next == ("human_approval",)
        and state.tasks
        and any(t.interrupts for t in state.tasks)
    )


def list_pending_threads(
    app,
    viewer_clearance: str | None = None,
    prefix: str | None = None,
    not_asked_by: str | None = None,
) -> list[str]:
    """Inspects checkpoints to find threads paused at an interrupt.

    When `viewer_clearance` is given, threads whose requester holds a higher clearance
    than the viewer are excluded so lower-clearance reviewers cannot browse them. `not_asked_by` leaves out that
    account's own questions, which it may not decide.
    """
    thread_ids = fetch_checkpoint_threads(prefix=prefix) if prefix is not None else fetch_checkpoint_threads()
    pending = []

    for thread_id in thread_ids:
        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = app.get_state(config)
            # Check if the thread is halted at the human_approval node with an active interrupt
            if is_awaiting_approval(state):
                if not_asked_by is not None and state.values.get("principal") == not_asked_by:
                    continue
                if viewer_clearance is not None:
                    requester = state.values.get("principal", "")
                    req_clr = state.values.get("principal_clearance") or get_user_clearance(requester)
                    if not clearance_covers(viewer_clearance, req_clr):
                        continue
                pending.append(thread_id)
        except Exception as exc:
            logger.debug("Failed inspecting thread %s: %s", thread_id, exc)

    return pending


def inspect_thread(app, thread_id: str, viewer_clearance: str | None = None, state=None):
    """Prints the candidate payload held in the checkpointer. `state`, when the caller already read it."""
    config = {"configurable": {"thread_id": thread_id}}
    state = app.get_state(config) if state is None else state

    if not is_awaiting_approval(state):
        print(f"\n[!] Thread '{thread_id}' is not awaiting approval. Current next node: {state.next}")
        return None

    requester = state.values.get("principal", "")
    req_clearance = state.values.get("principal_clearance") or get_user_clearance(requester)
    if viewer_clearance is not None and not clearance_covers(viewer_clearance, req_clearance):
        print(
            f"\n[!] Clearance violation: viewer clearance '{viewer_clearance}' cannot inspect "
            f"thread '{thread_id}' (requires '{req_clearance}')."
        )
        return None

    # Extract pending interrupt payload
    interrupt_payload = {}
    for task in state.tasks:
        if task.interrupts:
            interrupt_payload = task.interrupts[0].value
            break

    citations_list = interrupt_payload.get("citations") or state.values.get("citations") or []
    degraded_list = state.values.get("degraded") or []
    reasons_list = interrupt_payload.get("review_reasons") or []

    print("\n" + "=" * 65)
    print(f" PENDING AUDIT FOR THREAD: {thread_id}")
    print("=" * 65)
    print(f"Action Type       : {interrupt_payload.get('action', 'N/A')}")
    print(f"Workspace         : {state.values.get('workspace_id', 'N/A')}")
    print(f"Requested By      : {requester or 'N/A'} (clearance: {req_clearance})")
    print(f"Original Question : {interrupt_payload.get('question', state.values.get('original_question'))}")
    print(f"Citations         : {', '.join(citations_list) if citations_list else 'none'}")
    if reasons_list:
        print(f"Gate Reasons      : {', '.join(reasons_list)}")
    if degraded_list:
        print(f"Degraded Warnings : {'; '.join(degraded_list)}")
    print("-" * 65)
    print("Candidate Generation to Review:\n")
    print(interrupt_payload.get('candidate_answer', state.values.get('generation')))
    print("=" * 65 + "\n")

    return state


def process_decision(app, thread_id: str, decision: str, approver_token: str, reason: str = ""):
    """Resumes the graph with the operator's decision. The reviewer is identified by a signed session token."""
    config = {"configurable": {"thread_id": thread_id}}
    with review_lock():
        state = app.get_state(config)
        if not is_awaiting_approval(state):
            print(f"\n[!] Thread '{thread_id}' is no longer awaiting approval (current next node: {state.next}).")
            return
        payload = {
            "decision": decision.strip().lower(),
            "approver_token": approver_token,
            "reason": reason.strip(),
        }
        resume_cmd: Command = Command(resume=payload)

        reviewer = verify_token(approver_token) or "unknown"
        logger.info(f"Submitting '{payload['decision']}' by {reviewer} to thread: {thread_id}...")
        for event in app.stream(resume_cmd, config=config):
            for node_name, state_update in event.items():
                logger.info(f"Post-approval Node Completed: [{node_name}]")

    final_state = app.get_state(config)
    if is_awaiting_approval(final_state):
        print("\n[!] That approval was not accepted. The answer is still waiting for a valid reviewer.")
        return
    print("\n" + "=" * 65)
    print(" EXECUTION RESUMED & COMPLETED")
    print("=" * 65)
    print(f"Final Emitted Output:\n{final_state.values.get('generation')}\n")


def sign_in_reviewer(preset: str | None) -> str:
    """Sign a reviewer in and return the account name. Nothing about any held answer is shown before this."""
    print("\nSign in with the reviewer account.")
    print("Enter the account name and the password set for that account.")
    print("Forgot the password? An administrator can reset it with: make set-password ACCOUNT=<name>")
    print("Unsure of the account name? List accounts with: make users")
    print("Press Ctrl-C at any time to cancel. Nothing is recorded and the query stays in the queue.\n")

    try:
        name = (preset or input("Account name: ")).strip().lower()
        if not name:
            sys.exit("Account name is required. No decision recorded.")
        for attempt in range(1, MAX_SIGN_IN_ATTEMPTS + 1):
            password = getpass.getpass(f"Password for '{name}': ")
            result = sign_in(name, password, code_prompt=prompt_second_factor)
            if result.ok:
                break
            if result.reason == "locked":
                sys.exit(f"{result.describe()} No decision recorded.")
            remaining = MAX_SIGN_IN_ATTEMPTS - attempt
            if remaining == 0:
                sys.exit("Sign-in failed too many times. No decision recorded.")
            print(f"{result.describe()} Attempts left: {remaining}.")
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled. No decision recorded; the query is still waiting for review.")

    if needs_totp_enrolment(result.username):
        sys.exit(f"'{result.username}' must set up two-factor sign-in before reviewing: make totp-enroll "
                 f"ADMIN={result.username}. No decision recorded.")
    return result.username


def check_may_review(state, name: str) -> None:
    """Exit unless this account may see and decide this held answer."""
    workspace = state.values.get("workspace_id", "")
    if not authorize(name, workspace, "review"):
        sys.exit(
            f"'{name}' signed in but has no review permission on workspace '{workspace}'. "
            "No decision recorded."
        )
    requester = state.values.get("principal", "")
    if requester and name == requester:
        sys.exit(
            f"Separation of Duties: '{name}' submitted this query and cannot review their own request. "
            "No decision recorded; the query remains in the queue for another reviewer."
        )
    req_clearance = state.values.get("principal_clearance") or get_user_clearance(requester)
    reviewer_clearance = get_user_clearance(name)
    if not clearance_covers(reviewer_clearance, req_clearance):
        sys.exit(
            f"Clearance Violation: '{name}' [{reviewer_clearance}] cannot review a "
            f"'{req_clearance}' query. No decision recorded."
        )


def main():
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    parser = argparse.ArgumentParser(description="Human-in-the-Loop CLI Operator for Checkpoints")
    parser.add_argument("--list", action="store_true", help="List all threads awaiting human review")
    parser.add_argument("--thread", type=str, help="Thread ID to inspect or approve/reject")
    parser.add_argument("--action", type=str, choices=["approved", "rejected"], help="Decision action to apply")
    parser.add_argument("--approver", type=str, help="Reviewer account; you will be asked for its password")
    parser.add_argument("--reason", type=str, default="", help="Optional reason recorded in the audit log")
    args = parser.parse_args()

    with get_checkpointer() as checkpointer:
        app = workflow.compile(checkpointer=checkpointer)
        reviewer = sign_in_reviewer(args.approver)
        if not authorize(reviewer, KNOWLEDGE_BASE, "review"):
            sys.exit(f"'{reviewer}' signed in but has no review permission. No decision recorded.")

        def waiting() -> list[str]:
            return list_pending_threads(app, viewer_clearance=get_user_clearance(reviewer), not_asked_by=reviewer)

        # Mode 1: List what this account may decide
        if args.list:
            pending = waiting()
            print("\n--- THREADS AWAITING HUMAN APPROVAL ---")
            if not pending:
                print("No threads currently paused at [human_approval].")
            else:
                for idx, tid in enumerate(pending, 1):
                    print(f"{idx}. {tid}")
            print()
            return

        target_thread = args.thread
        if not target_thread:
            pending = waiting()
            if not pending:
                print("\nNo pending threads found in checkpoint database.")
                sys.exit(0)
            target_thread = pending[0]
            print(f"Auto-selected pending thread: {target_thread}")

        state = app.get_state({"configurable": {"thread_id": target_thread}})
        if is_awaiting_approval(state):
            check_may_review(state, reviewer)  # before anything of the answer is printed
        if not inspect_thread(app, target_thread, state=state):
            sys.exit(1)

        decision = args.action
        if not decision:
            try:
                choice = input("Enter decision ('a' for approve / 'r' for reject / 'q' to abort): ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print("\nAborted without changes.")
                return
            decision = {"a": "approved", "approve": "approved", "approved": "approved",
                        "r": "rejected", "reject": "rejected", "rejected": "rejected"}.get(choice)
        if not decision:
            print("Aborted without changes.")
            return
        # Issued only now: a reviewer may read for longer than a token lasts, and a dead one would reject the answer.
        process_decision(app, target_thread, decision, issue_token(reviewer), args.reason)


if __name__ == "__main__":
    main()
