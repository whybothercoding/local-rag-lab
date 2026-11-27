# Human review and separation of duties

An answer is released automatically only if the user holds the `auto_approve` permission and the answer is grounded, relevant and free of blocking degradation.
An abstention follows the same rule: a clean one releases, and one that follows a broken search waits for review.
An admin's own held answer is released at once, marked unverified, and audited.
Otherwise the pipeline pauses with `interrupt()` and waits for a reviewer.

## Who can review

A reviewer must be an administrator, must not be the requester, and must hold a clearance that covers the thread's clearance.
This separation of duties is enforced inside the pipeline node, not only in the UI.
The UI disables input for a conversation while its review is pending.

## Commands

`make reviews` lists threads awaiting approval.
`make review` walks through a paused thread interactively.
`make approve THREAD=<id> ACCOUNT=<reviewer> REASON="..."` approves, and `make reject` rejects.
`make audit-feedback` shows answers rejected by reviewers with their reasons.
`make audit-harvest` exports rejected answers as candidate cases for `eval/golden.json`, which closes a feedback loop between review and evaluation.

## Managing accounts

There are two roles. Employees ask questions and read public documents. Administrators also review held answers, read every document and manage accounts.
`make add-user ACCOUNT=<name> ADMIN=1` creates the first account, an administrator. Later ones use `ADMIN=<admin>` and are employees unless `MAKE_ADMIN=1`.
`make set-role ACCOUNT=<name> ROLE=<admin|employee> ADMIN=<admin>` changes a role and signs the account out.
The last administrator cannot be removed or demoted.
Once the first administrator exists, user and workspace commands need `ADMIN=<admin>`.
