# Security model

The system fails closed. A request without a valid identity, permission or clearance is refused, not downgraded.

## Access control

There are two roles: employee and admin.
Employees ask questions, and answers that pass every check are released to them.
Admins can also review other people's held answers and manage accounts, workspaces and indexing.
Document access follows the role. Admins read every level (public, internal, confidential and secret) and employees read public documents only.
Only an authenticated admin changes accounts. The last admin cannot be removed or demoted.
A policy file written by an earlier version is refused, never converted.

## Clearance enforcement

Documents with an unrecognized clearance tag are rejected at ingestion.
Dense and sparse retrieval filter by the allowed clearances, and the base `VectorStore.query()` then runs `guard_hits()`, which drops any hit without a valid clearance. A new storage adapter cannot skip this guard.

## Sessions, keys and second factor

Sessions use signed, revocable tokens.
Keys live in the OS keychain, or in owner-only files when no keychain exists (`KEY_STORE=auto|file|keyring`).
Two-factor sign-in (TOTP) is required for admins (`make totp-enroll`): until it is on, they can neither manage nor review. A code can be spent only once, for a newer time step.
Admins reset other accounts. A sole admin who is locked out recovers with `make recover`, a break-glass command run at this machine's terminal and audited. `LOCAL_RECOVERY=off` disables it.
State and checkpoints are sealed with AES-256-GCM.

## Audit log

Every query, guardrail check, retrieval and human decision is written to an append-only SQLite audit log.
Records are chained with HMAC-SHA256, and database triggers block updates and deletes.
`make audit-verify` checks the chain. `make audit-anchor` records the head hash, and `AUDIT_ANCHOR_COPY_DIR` writes a second copy on another disk so truncation is detected.

## Prompt injection and PII

Questions are normalized (Unicode NFKC, zero-width characters stripped) and matched against the patterns in `rag_lab/security/injection_patterns.tsv`. A match ends the run before retrieval.
Retrieved chunks are screened again before generation. Poisoned chunks are dropped and replaced by the next clean candidate.
PII such as card numbers, IBANs and phone numbers is masked before it reaches logs, prompts or checkpoints.

## Known limits

Chunk text in Chroma and FTS5 is stored unencrypted. Access control is enforced by the application, so use disk encryption such as FileVault or LUKS on shared hosts.
The threat model is in `README.md`.
