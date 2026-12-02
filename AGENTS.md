# Agent Guidelines & Architecture Reference

Standards for AI assistants working on **Local RAG Lab**: a local, zero-trust RAG system for a small business, also a public portfolio project. Commands: `make help`. Measurements: `eval/README.md`. Operations and threat model: `README.md`.

## 1. Invariants

* **No external network at runtime** (`HF_HUB_OFFLINE=1`); the network is used only by `make setup`, `make models` and `make ollama-pull`. The model server must be a loopback address, reached only through `ollama.local_client` (ignores proxies). Streamlit's browser usage statistics stay off (`.streamlit/config.toml`, `make ui`, the service).
* **Stack**: Python 3.11–3.14, LangGraph, Ollama (`qwen3:8b`) over HTTP, in-process ONNX embeddings (`bge-small-en-v1.5`) + reranker (`bge-reranker-v2-m3` int8), one SQLite index (vectors + FTS5), SQLite checkpoints, Streamlit. English only. Aim: simple and measured; no second backend or fallback path.
* **Fail closed**: two roles, document clearance, signed revocable session tokens, mandatory admin TOTP, HMAC hash-chained audit log, keys in the OS keychain, AES-256-GCM sealing of state.

## 2. Commands

```bash
make setup | models | verify-models | ollama-setup | status
make lint | typecheck | test | test-offline
make eval                    # retrieval, abstention and access gates; no model server needed
make eval-business           # small-business set with the real model; fails on a wrong or leaked answer
make graph                   # regenerate docs/architecture.mmd after editing graph edges
make add-user ACCOUNT=<u> ADMIN=1        # first admin; later ADMIN=<admin> [MAKE_ADMIN=1]
make set-role | set-password | delete-user | users | totp-enroll | recover ...
make sync ADMIN=<admin> [FORCE=1]
make demo | demo-remove ADMIN=<admin>   # the invented shop in */demo/
make service-install | service-uninstall   # macOS: UI at login, nightly verified backup
make backup | backup-verify DIR=<d> | backup-restore DIR=<d> OUT=<empty folder>
make ui [ADMIN=<admin>]   # 127.0.0.1 only; colleagues through make lan-tls
make clean | factory-reset [CONFIRM=yes]   # factory-reset also deletes `knowledge_base/`
```

Use `make` targets.

## 3. Architecture

```text
[START] ──> [guardrail] ──(denied)──> [END]
                 │
          [contextualize]   (follow-up -> standalone question)
                 │
             [router] ──(chitchat)──> [chitchat] ──> [END]
                 │
             [retrieve]     (both searches, permitted files only; rerank; relevance gate)
                 │
             [generate]     (the model picks source lines; they are copied word for word)
                 │
          [human_approval] ──> [END]   (waits for an admin only on incomplete or conflicting evidence)
```

[`docs/architecture.mmd`](docs/architecture.mmd) is generated and authoritative; a test fails when it is stale. Code is `rag_lab/` (`security/ retrieval/ ingestion/ storage/ pipeline/ ops/ ui/`). Configuration is one mutable `settings` object ([`config.py`](rag_lab/config.py)) read at call time: never copy a field into a global or default argument.

* **Answers are quotes** ([`quotes.py`](rag_lab/pipeline/quotes.py)): the model returns line numbers constrained by a JSON schema; the app copies those lines (numbered items keep their number, bullets lose theirs). The model never writes answer text. Picking two or more steps of a numbered list quotes the whole list. Nothing picked = "not found". No PII masking of answers; logs and prompts stay masked. Shown with `st.text`, never markdown; so are questions, citations and anything else another account or a file name supplies (`escaped()` where a styled box is needed).
* **No model, no answer** ([`ollama.py`](rag_lab/pipeline/ollama.py)): temperature 0, fixed seed and `num_ctx` on every request. An unreachable server, a model whose digest is not the pinned one, or an index built by another embedder yields the unavailable message.
* **Review**: only evidence problems hold an answer (`BLOCKING_DEGRADED_PREFIXES`: cut or incomplete context, conflicting versions, a failed search or reranker). An admin's own held answer is released at once, marked unverified and audited (token-verified only). Otherwise `interrupt()` waits for an admin who is not the requester, and the UI shows the held answer to reviewers only.
* **One knowledge base**: `knowledge_base/everyone/` and `admins/`; the top folder alone sets clearance (`public` / `secret`), other files are not indexed, old clearance marks refuse a file. `workspace_id` is an internal column with one value in the app (`company`); eval uses others.
* **Access** ([`access.py`](rag_lab/security/access.py)): `employee` = query + release; `admin` adds review and management. Clearance follows the role (admin: both; employee: `public`). Admins need TOTP before managing or reviewing. The last admin stays. Account changes revoke tokens. A conversation is shown only to the account id that had it, while its clearance still covers it; deleting an account deletes its threads. Older policy files are refused, never converted.
* **Index** ([`vector_store.py`](rag_lab/storage/vector_store.py)): one file; `publish()` replaces a workspace in one transaction; clearance stored once and filtered in both searches, plus `guard_hits()`. Exact cosine search.
* **Ingestion**: one chunk per section, else split between list items, rows or paragraphs, never inside one; every chunk starts with `# File:` and its headings. A passage matching [`injection_patterns.tsv`](rag_lab/security/injection_patterns.tsv) is not indexed. Same-clearance files that differ only in figures are flagged ([`conflicts.py`](rag_lab/ingestion/conflicts.py)). A format is supported only while its visible text comes through whole (`tests/test_formats.py`); an unreadable file is refused with a reason. Changing parser or chunker output means bumping `CHUNKER_VERSION`; an edited pattern list (loaded at start-up) re-indexes at the next `make sync` or app restart, and the index keeps its warnings. Everything but `.txt` parses in a sandboxed child.
* **Retrieval**: dense + BM25, reciprocal rank fusion, cross-encoder rerank, relevance gate. The cutoffs belong to these models: changing a model means measuring new ones (`eval/README.md`, Choosing the models). Models are pinned by SHA-256 ([`model_integrity.py`](rag_lab/security/model_integrity.py)).
* **Split lists** ([`whole_lists.py`](rag_lab/retrieval/whole_lists.py)): the other pieces are added as their own passages; one that cannot be completed holds the answer.
* **Upkeep** ([`maintenance.py`](rag_lab/ops/maintenance.py)): the running app indexes changed files and applies the 90-day retention. [`insights.py`](rag_lab/ops/insights.py): reports and admin counts. The audit log records passage references and a trace, never document text.
* **Chat screen**: questions run through [`ui/turns.py`](rag_lab/ui/turns.py) (one lock per conversation; a run stopped by another click is finished); an answer attaches only to the question with its `turn_id`; the box closes while answering. Check changes to it in a real browser: `AppTest` shows neither concurrent runs nor what the browser remembers.
* **Degradation** is labelled, never silent.

## 4. Rules

* `AGENTS.md` is a byte-identical copy of this file (`cp CLAUDE.md AGENTS.md`); a test fails otherwise.
* Dependencies live in `pyproject.toml`; keep `requirements.txt` in step and regenerate `requirements.lock` with `uv pip compile pyproject.toml --extra dev --generate-hashes --universal --python-version 3.11 -o requirements.lock`.
* Every entry point validates identity through `principal_token` and permissions through `access.py`.
* Every change needs tests and green `make test`, `make test-offline`, `make lint`, `make typecheck`. Tests never contact a model server (stand-ins in `tests/conftest.py`). The UI is tested with Streamlit `AppTest`; assert `not app.exception`.
* A change to answering, retrieval or chunking is measured with `make eval-business`; 0 wrong answers is a hard gate. Choose thresholds on the calibration split only.
* CI: `ci.yml` (lint, mypy, tests online and offline, Python 3.11–3.14), `security.yml` (gitleaks, bandit, pip-audit).
* **After every code or app change:** update the claude.ai artifact "Local RAG Lab Guide" (find it with `list_artifacts`; `read_artifact`, then `edit_version`) and its GitHub Pages copy `index.html` (same content; the screenshot is `docs/ui-screenshot.png`) so both state only what the README and `eval/README.md` state, then commit and push everything to `main`. Standing instruction from Theo: no need to ask first.
