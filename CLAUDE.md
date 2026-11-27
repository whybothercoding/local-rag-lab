# Agent Guidelines & Architecture Reference

Standards for AI assistants working on **Local RAG Lab**. Commands: `make help`. Measurements: `eval/README.md`. Operations, scaling, LAN TLS, threat model and decisions: `README.md`.

---

## 1. Invariants

* **No external network at runtime** (`HF_HUB_OFFLINE=1`); the network is used only by `make models`.
* **Stack**: Python 3.11–3.14, LangGraph, Ollama (`qwen3:8b`, thinking off), in-process ONNX embeddings + reranker + NLI chosen by `MODEL_PROFILE` (default `multilingual`; also `multilingual-large`, `en`), English only (`rag_lab/lang/`), one SQLite index (vectors + FTS5), SQLite, Streamlit.
* **Fail closed**: two-role access control, hierarchical document clearance, signed revocable session tokens, HMAC hash-chained audit log, optional TOTP for admins, keys in the OS keychain (else owner-only files), AES-256-GCM sealing of state.

---

## 2. Commands

Use `make` targets (`WS=`, never `WORKSPACE`). Once the first administrator exists, mutating user/workspace commands need `ADMIN=<admin>`.

```bash
make setup | models [PROFILE=...] | verify-models | status   # install, pinned models (network once), health
make lint                    # ruff
make typecheck               # mypy
make test                    # full suite; services optional, CI requires them
make test-offline            # same with sockets blocked
make eval                    # offline benchmark gates (eval/golden.json)
make graph                   # regenerate docs/architecture.mmd after editing graph edges
make add-user ACCOUNT=<u> ADMIN=1            # first admin; later: ADMIN=<admin> [MAKE_ADMIN=1]
make set-role | set-password | delete-user | users | totp-enroll | recover   # see `make help`
make sync ADMIN=<admin> [WS=<ws>] [FORCE=1]   # index knowledge_base/
make ui [ADMIN=<admin>] [LAN=1]
make clean | factory-reset [CONFIRM=yes]   # factory-reset also purges the source documents (`knowledge_base/`)
```

---

## 3. Architecture

Code is the `rag_lab/` package (`security/ retrieval/ ingestion/ storage/ pipeline/ ops/ ui/`); runtime data stays at the repo root (`rag_lab.ROOT`, override `RAG_LAB_HOME`). Configuration is one mutable `settings` object ([`config.py`](rag_lab/config.py)) read at call time: override fields, never copy them into module globals or default arguments. Run modules with `python -m rag_lab.<pkg>.<module>`.

```text
[START] ──> [guardrail] ──(fail)──> [END]
                 │ (pass)
          [contextualize]   (follow-up -> standalone question)
                 │
             [router] ──(chitchat)──> [chitchat] ──> [END]
                 │ (rag)
             [retrieve] <──────── [rewrite] <──────────────────┐
                 │                    ▲                        │
          [sanitize_context]          │                        │
                 │                    │                        │
            [grade_docs] ──(rewrite)──┘                        │
                 │ (approved | circuit_break)                  │
             [generate] <────────────────────┐                 │
                 │                           │ (retry)         │
        [grade_hallucination] ───────────────┘                 │
                 │ (grounded)                                  │
          [grade_relevance] ──(irrelevant)─────────────────────┘
                 │ (relevant | circuit_break)
          [human_approval] ──> [END]
```

`grade_hallucination` also exits to `human_approval` on `circuit_break`. Rewrites spend `MAX_RETRIEVAL_RETRIES`, regenerations `MAX_GENERATION_RETRIES` (with `grader_feedback` in the prompt). [`docs/architecture.mmd`](docs/architecture.mmd) is generated and authoritative; a test fails when it is stale.

* **State**: `asked_question` is the user's redacted literal question (reviewer, audit, UI); `original_question` the standalone form ([`context.py`](rag_lab/pipeline/context.py) rewrites follow-ups from *released* turns only, then re-scans and re-masks); retrieval, generation and relevance grading use it; `sanitized_question` is the expandable search query. One UI thread per conversation; input is disabled while a review is pending.
* **Access** ([`access.py`](rag_lab/security/access.py)): two roles. `employee` = `query` + `auto_approve`; `admin` adds `review` and administration. Clearance follows the role (admin: every level; employee: `public`). An admin does nothing administrative and reviews nothing until TOTP is on (`ADMIN_TOTP_REQUIRED`). Only an authenticated admin changes accounts; the last admin stays; role, password and session changes revoke tokens. Policy version 4: older files are refused, never converted.
* **Keys and second factor** ([`keystore.py`](rag_lab/security/keystore.py)): a key file holds the key, an OS-keychain pointer, or an envelope-wrapped key (stub). `KEY_STORE=auto|file|keyring`; files move only via `make migrate-keys`; a pointer whose entry is gone is an error, never a new key. Tests pin `KEY_STORE=file` and an inert keyring: nothing may touch the real keychain. TOTP: sealed secret (AAD `uid:name`), code spent under the policy lock for a newer time step only (`_match_totp_step` is ours; pyotp has no `verify_and_get_timecode`). Lockouts: admins reset others; a sole admin is recovered only by `recover_account` (CLI, tty, audited, `LOCAL_RECOVERY=off` disables).
* **Document clearance & retrieval**: unrecognized `clearance` tags are rejected at ingestion; dense and sparse retrieval filter by `allowed_clearances` and again with a fail-closed guard that drops hits without a valid clearance.
* **Index** ([`vector_store.py`](rag_lab/storage/vector_store.py)): one SQLite file (`INDEX_PATH`) holds text, vectors, FTS5 keywords, clearance and manifest. `publish()` replaces a workspace in one transaction; clearance is stored once and both searches filter on it; `query()` also runs `guard_hits()`. Search is exact cosine. Text is stored in the clear.
* **Chunking**: one chunk per section where it fits (`CHUNK_CHARS`), else split between list items, table rows or paragraphs, never inside one, no overlap; every chunk starts with `# File: <name>` and its headings. **Parsing**: table rows are written with their column names; DOCX keeps document order and headings; PDFs chunk per page and cite `file (p. N)` (`source_label`/`source_file` in `retrieval/citation.py`: strip the page wherever a citation is compared with a file). No OCR by design. Changing parser or chunker output means bumping `CHUNKER_VERSION`.
* **Ingest reuse**: a re-sync embeds only chunks whose exact text is new and reuses stored vectors of the same workspace, model fingerprint and `passage_prefix`; `FORCE=1` embeds everything. Plain-text files decode in-process; other formats stay in the sandboxed parser child.
* **Workspaces**: the repo ships one, `knowledge_base/local_rag_lab/` (this project's own documentation; `tests/test_shipped_knowledge_base.py` keeps it the only one and its `make` targets real); slugs `ws_<id>` index `knowledge_base/<ws>`; there are no uploads; every sync replaces the workspace in one transaction; deleting needs an admin.
* **Quote answers** (`ANSWER_MODE=quotes`, [`quotes.py`](rag_lab/pipeline/quotes.py); `prose` is still the default): the model returns only line numbers (JSON schema), the app copies the lines; no graders, no PII masking of answers; an unreachable model yields no answer; a possibly cut or incomplete context, or a quoted sentence another version states with different figures ([`conflicts.py`](rag_lab/ingestion/conflicts.py), same clearance only), waits for review. Quotes are shown with `st.text`, never as markdown.
* **Refusals**: a model-written answer that only says the documents lack something (`is_refusal`) becomes the standard abstention without citations; extractive quotes are never converted.
* **Human review**: an answer releases automatically only if it is grounded, relevant and free of blocking degradation (an abstention follows the same rule: a clean one releases, one after a broken search waits); an admin's own held answer is released at once, marked unverified and audited (token-verified only); otherwise `interrupt()` waits for a reviewer with `review`, not the requester, whose clearance covers the thread's.
* **Graders** ([`grading.py`](rag_lab/pipeline/grading.py)): stated figures absent from the sources are rejected first, then every answer sentence must be entailed (`groundedness_min_entailment`; premises are single source sentences, near pairs and heading-titled sentences, a verbatim quote passes) by the pinned NLI model in **full precision** — int8 weights scored one sentence 0.93 on arm64 and 0.12 on x86, so never pin quantized NLI weights. Without the model it falls back, labelled, to word overlap + cross-encoder.
* **Models**: every model is pinned by SHA-256 in [`model_integrity.py`](rag_lab/security/model_integrity.py). Thresholds are per profile and calibrated with `make calibrate-models`: changing a model means recalibrating, never reusing another model's numbers. Indexes record their `embedding_fingerprint`; a mismatch skips dense retrieval until `make sync FORCE=1`. Before pinning a quantized model, compare its scores across CPU architectures.
* **Degradation**: if dense search, reranking or the LLM is unavailable, fall back deterministically with labelled warnings; never fail silently. Injection patterns live in `rag_lab/security/injection_patterns.tsv`.

---

## 4. Rules

* **Documentation sync**: `AGENTS.md` is a byte-identical copy of this file (`cp CLAUDE.md AGENTS.md`); a test fails otherwise. Keep both lean: rules and pointers here, measurements in `eval/README.md`, operations in `README.md`.
* **Packaging**: metadata, dependencies, scripts and tool config live in [`pyproject.toml`](pyproject.toml); `requirements.txt` and `requirements.lock` (CI) must stay in step with it.
* **Access control**: every entry point validates identity through `principal_token` and workspace permissions via [`access.py`](rag_lab/security/access.py).
* **Sanitization and redaction**: scan queries and chunks for prompt injection ([`context_sanitizer.py`](rag_lab/security/context_sanitizer.py)), sanitize paths, enforce parser resource limits ([`parser_worker.py`](rag_lab/ingestion/parser_worker.py)), mask PII ([`redaction.py`](rag_lab/security/redaction.py)) before logs or prompts.
* **Testing**: every fix or feature needs tests in [`tests/`](tests/) and a green `make test`, `make test-offline`, `make lint`, `make typecheck`. The UI is tested with Streamlit `AppTest`; assert `not app.exception`.
* **CI** (`.github/workflows`): `ci.yml` runs lint, mypy and the suite twice (online, offline); `eval-llm.yml` scores the real model weekly and on demand (never gates; read its run summary); `security.yml` runs gitleaks, bandit and pip-audit on pushes, pull requests and weekly. `ci.yml` runs on pushes and pull requests to `main`.
