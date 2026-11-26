# Local RAG Lab

A local, offline retrieval-augmented generation pipeline (LangGraph) that checks every answer sentence against its sources with an NLI model, in English, German, French and Greek, with a measured evaluation harness. It is a single-author lab project run on one machine, **not a deployed product**: nobody else uses it, and its benchmark corpus is synthetic and written by the author.

![The web UI: an out-of-scope question is declined, an answerable one is answered with expandable citations](docs/ui-screenshot.png)

*Streamlit UI on the synthetic `engineering` workspace, answers from the deterministic extractive answerer (no LLM), throwaway accounts.*

## What it does

- **Self-correcting pipeline:** guardrail, cache, router, hybrid retrieval (dense + SQLite FTS5/BM25, reranker), relevance and groundedness grading, query rewriting and regeneration with bounded retries, then release or human review. Follow-ups are rewritten into standalone questions from released turns only.
- **Sealed semantic cache:** released answers (not the extractive stand-in for an unavailable model) are reused only within the same workspace and index version, and never above the reader's clearance (AES-256-GCM).
- **Documents:** Markdown, text, PDF (cited by page), DOCX, XLSX and other office formats; table rows keep their column names.
- **Graph retrieval:** experimental and off by default (`ENABLE_GRAPH_RAG=1`); no measured benefit.
- **Grounding by sentence:** figures absent from the sources are rejected first, then each answer sentence must be entailed by a source sentence (pinned fp32 multilingual NLI model).
- **Offline at runtime:** no network after `make models` (`HF_HUB_OFFLINE=1`). Models are pinned by SHA-256. Chat model: Ollama (`qwen3:8b`) or any OpenAI-compatible server.
- **Access control:** roles, per-document clearance, signed session tokens, hash-chained audit log, human review for answers that fail a check. See [Threat model](#threat-model).

```text
[START] ──> [guardrail] ──(fail)──> [END]
                 │ (pass)
          [contextualize]   (follow-up -> standalone question)
                 │
           [cache_lookup] ──(hit)──> [END]
                 │ (miss)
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

The generated topology is [`docs/architecture.mmd`](docs/architecture.mmd) (`make graph`); a test fails when it goes stale.

## Measured findings

Details and tables: [eval/README.md](eval/README.md). Choices, and which were never measured: [Design decisions](#design-decisions).

1. **int8 NLI weights give different verdicts on different CPUs.** CI was the first run on another machine. On an AMD EPYC (x86) the int8 model scored a sentence 0.12 that an Apple-silicon Mac scored 0.93, and a false claim 0.64 instead of 0.01; 25 of 42 labelled claims differed by more than 0.1 between the two. The fp32 weights matched to under 0.0001, so the NLI model is pinned in full precision, and a test refuses quantized NLI weights. The price: 3 of 52 correct qwen3:8b answer sentences are now rejected and go to review.
2. **Candidate-pool size only matters at the extreme.** A 72-chunk near-duplicate stress suite (12 regional policy files with the same six limits) gave recall 0.92 at a pool of 1+1 and 1.00 from 2+2 up. The default 5+5 stays; a 20+20 pool took the median from 158 ms to 360 ms (one noisy run each) for no gain.
3. **Running the real model found a grader defect the deterministic run could not.** qwen3:8b answered the stress questions correctly, but only 1 of 12 answers passed the groundedness check, because the office name appeared only in a heading, which was never offered as an NLI premise. Titled premises fixed it (stress entailment 1.00).
4. **The Ollama embedding path was removed after measurement.** Against thresholds calibrated for the ONNX model it scored retrieval recall 0.75 and abstention accuracy 0.27 (gates: 0.9), could not be hash-pinned, and took 11 ms per query against 4.5 ms. Retrieval quality itself was close (recall@1 0.90 vs 0.93), and its integration never added the task prefixes `nomic-embed-text` expects, so the comparison is not clean.

## Quickstart

Needs Python 3.11–3.14, about 2 GB for the pinned models (network needed once), and optionally Ollama for real model answers.

```bash
make setup                    # virtualenv and dependencies
make models                   # download and verify the pinned models (the only network use)
make add-user ACCOUNT=me ADMIN=1   # first account becomes the owner; prompts for a password
make sync ADMIN=me            # index knowledge_base/: one workspace, local_rag_lab, which describes this project (prompts for the password)
make ui ADMIN=me              # Streamlit on 127.0.0.1
make test                     # 1,000+ tests; those needing Postgres, Qdrant or pgvector skip without them
make eval                     # offline benchmark gates over eval/golden.json
```

For real model answers run `ollama serve` and `make ollama-pull` (`qwen3:8b`, about 5 GB). Without a model server the app quotes the sources itself and labels the answer as extractive. `make status` shows the health of models, accelerator, LLM, keys, workspaces and audit chain; `make verify-models` checks the pinned weights offline. The Rust accelerator is optional: `make setup` installs or builds it when it can (`make rust-build` to build by hand).

## Settings

Set these in `.env` (see `.env.example`); every setting and its default is in `rag_lab/config.py`.

| Setting | Default | Meaning |
|---|---|---|
| `MODEL_PROFILE` | `multilingual` | embedder, reranker and thresholds: also `multilingual-large` or `en`. After a change: `make models`, then `make sync ADMIN=<admin> FORCE=1` |
| `LLM_PROVIDER` | `auto` | `auto` (Ollama if running, else extractive), `ollama`, `openai`, `deterministic` |
| `OLLAMA_MODEL` | `qwen3:8b` | chat model name |
| `RETRIEVAL_DENSE_K`, `RETRIEVAL_SPARSE_K`, `RETRIEVAL_FUSION_TOP_N`, `RETRIEVAL_RERANK_TOP_K` | 5, 5, 8, 3 | candidate pool and final passages |
| `MAX_RETRIEVAL_RETRIES`, `MAX_GENERATION_RETRIES` | 2, 1 | query rewrites and regenerations |
| `RETENTION_DAYS` | 183 | age at which `make retention` prunes audit records, idle checkpoints and cached answers (the cache also skips expired entries on read) |
| `RAG_ACCEL` | `preferred` | `required` refuses to start without the Rust accelerator |

Relevance and grading thresholds are calibrated per model profile (`make calibrate-models`): do not reuse them across models.

## Evaluation, and what it does not show

`make eval` runs the real LangGraph pipeline over a synthetic corpus (six workspaces, EN/DE/FR/EL) with a deterministic extractive answerer; CI gates it. Scores on the held-out test split are 1.00 on most metrics (`eval/README.md` lists them all), which means **the suite is saturated: it can catch regressions but cannot rank improvements**. The corpus and the questions have the same author, there is no public data in the gated suites, and the real-model run (`make eval-llm`) is weekly and non-blocking. For data the author did not write, `make eval-external` runs 895 cases from the public XQuAD benchmark (English, German, Greek; opt-in, ungated): the gold paragraph is cited in 851 of 895 and every sentence of 850 of 851 answers is entailed, but the gold answer span appears in only 732 (82%); with the right paragraph cited, the deterministic extractive answerer often quotes another sentence (fixing sentence splits inside names and dates moved it from 708). With the real model (qwen3:8b) the same-language span rate is 80.6% against 87.2%, entailment 94.4% against 100%; cross-lingual span scores are not meaningful because the model answers in the question's language. GraphRAG is experimental: on a 12-case multi-hop ablation it completed no chain and changed no answer (`make eval-graph`). Unanswerable questions are a weak spot: with the deterministic answerer, 32 of 335 (15 of 67 English to English) were answered with an unrelated quoted passage, which entailment cannot catch because a quote is always entailed (`make eval-unanswerable`); with `qwen3:8b`, one run released a false claim for 1 of the 335 and held 3 for review. Held-out counts with 95% intervals, the limits of each suite and the weaker numbers are in [eval/README.md](eval/README.md).

## Operating it

`make help` lists every command. Once an administrator exists, commands that change users or workspaces need `ADMIN=<admin>`.

### Accounts, roles and review

- **Roles:** `owner` and `admin` (everything, plus administration), `reviewer` (query, review), `trusted` (query, auto_approve), `member` (query), `none`. Only an owner assigns `owner`; the last owner stays. Clearance (`public`, `internal`, `confidential`, `secret`) is separate.
- **Resolution on a workspace:** the account's grant there, then its all-workspaces grant, then its groups' grants (any `none` wins), then its role, then the default role.
- **Review modes:** a fresh install is open (default role `trusted`), so answers that pass every check are released unread; failed ones still wait. For a team, appoint a reviewer and run `make team-mode ADMIN=<admin>`. Nobody can approve their own query.
- **Second factor:** `make totp-enroll ADMIN=<you>` (owners and admins) prints ten single-use recovery codes.

```bash
make add-user ACCOUNT=bob ROLE=reviewer CLEARANCE=internal ADMIN=alice
make create-group GROUP=finance-team ADMIN=alice
make grant-group GROUP=finance-team WS=accounting ROLE=reviewer ADMIN=alice
make reviews                       # paused threads; then make review / approve / reject THREAD=<id> ACCOUNT=<u>
```

| Locked out | Fix |
|---|---|
| Lost the authenticator, has a recovery code | sign in with it, then `make totp-recovery` or `make totp-disable` |
| Lost authenticator and codes | an owner: `make totp-disable ADMIN=<owner> ACCOUNT=<them>`; a sole owner: `make recover ACCOUNT=<them> RESET_TOTP=1` |
| Forgot password | `make set-password ACCOUNT=<them> ADMIN=<admin>` (an owner's: another owner); a sole owner: `make recover ACCOUNT=<them> RESET_PASSWORD=1` |
| Five failed sign-ins | ends by itself within 15 minutes |
| Lost the access or data key | no remedy except the key kept in custody |

`make recover` runs only from a terminal at the machine and is audited; `LOCAL_RECOVERY=off` disables it.

### Keys, audit and backups

- Keys go to the OS keychain when one is usable, else to owner-only files (`KEY_STORE=auto|file|keyring`; `make migrate-keys`, `REVERSE=1` to go back). **`make backup` excludes keys, and a keychain-only key is lost with an OS reinstall: keep a copy in custody** (`make migrate-keys REVERSE=1` writes the files).
- On macOS the keychain item belongs to the Python binary that created it: a rebuilt `venv` can prompt or be refused (`KEY_STORE=file` avoids it).
- `make audit-verify | audit-tail | audit-feedback | audit-harvest | audit-anchor | audit-export`. Set `AUDIT_ANCHOR_COPY_DIR` to a second disk so a rewound anchor file is detected.
- `make retention [DAYS=183]`, `make backup`, `make backup-verify DIR=<dir>`, `make factory-reset` (also deletes `knowledge_base/` and `uploads/`).
- PostgreSQL checkpoints: `make up` writes a random password to `.env`; uncomment `DB_URI` there. A volume from an older version needs `make db-password` once. A single container has no high availability.

### Documents

Put files in `knowledge_base/<workspace>/` or upload them to `uploads/<workspace>/` (merged; `knowledge_base/` wins). `make workspaces`, `make create-workspace WS=<ws>` and `make delete-workspace WS=<ws>` manage them. Then `make sync ADMIN=<admin> [WS=<ws>] [FORCE=1]`; unchanged files are skipped. A `clearance:` front-matter tag or a folder `.clearance` file sets the level, and an unknown one rejects the file. Limits, by design: no OCR or layout analysis (PDF tables flatten, multi-column pages can read out of order), headings only from Markdown and DOCX, no images, charts or legacy `.doc`/`.xls`/`.ppt`.

## Scaling options (all off by default)

Nothing here is needed on one laptop. `make scale-up SERVICE=<qdrant|pgvector|vllm>` starts one compose profile, `make scale-down SERVICE=...` stops it and keeps its data; `make up` starts none. Every service binds `127.0.0.1`.

| Option | Turn it on |
|---|---|
| Qdrant vector store | `pip install 'qdrant-client>=1.9'`, `VECTOR_STORE=qdrant`, `QDRANT_URL`, `QDRANT_API_KEY` (empty = none), `QDRANT_PREFIX` |
| pgvector store (exact scan, no ANN index) | `VECTOR_STORE=pgvector`, `PGVECTOR_URI` (default derived from `POSTGRES_*`), `PGVECTOR_SCHEMA` |
| OpenAI-compatible chat server (vLLM, LM Studio, llama.cpp) | `LLM_PROVIDER=openai`, `LOCAL_LLM_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_API_KEY`, `LOCAL_LLM_TEMPLATE_KWARGS` |
| Shared semantic cache | `CACHE_BACKEND=postgres`, `CACHE_DB_URI` |

- Switching the vector store does not migrate: run `make sync ADMIN=<admin> FORCE=1`.
- **Qdrant and pgvector hold chunk text and clearance tags in the clear** (so does embedded Chroma). Access control is enforced by this application, not the store: keep it private, set a key or password, encrypt its disk and backups.
- `LOCAL_LLM_TEMPLATE_KWARGS` defaults to turning Qwen3's thinking off; set it empty for a server that rejects unknown fields. Ollama's `/v1` endpoint ignores it, so use `LLM_PROVIDER=ollama` there.
- The vLLM profile needs an NVIDIA GPU; its configuration was validated but it has **never run**, and its model is not hash-pinned.
- `pgvector/pgvector:pg16` and `vllm/vllm-openai:latest` are moving tags: pin a digest for a deployment you keep.
- With a shared cache, every process needs the same data key, access key and index manifests; across hosts use `KEY_STORE=file` with one distributed key file.
- **What does not scale** (local files): the keyword index (`bm25_indices/`), source documents, the audit log (`data/audit.db`) and anchors, the access policy (`access_policy.json`) and the keys. SQLite over a network file system is not safe. `make backup` does not cover Qdrant, pgvector or a shared cache.
- At 20,000 random 384-dimensional vectors, median query time was 31.9 ms (Chroma), 9.6 ms (Qdrant) and 12.0 ms (pgvector), one run; a whole query takes about 240 ms. Choose a server to share an index, not for speed.

## LAN HTTPS (optional)

`make ui` serves plain HTTP on `127.0.0.1`. For colleagues: set `RAG_LAN_HOST` and `RAG_HTTPS_PORT` (default `localhost`, `8443`) in `.env`, run `make ui`, then `make lan-tls` (stop: `make lan-tls-down`), and install the root from `make lan-tls-ca` (`data/caddy-root.crt`) on each device.

On Docker Desktop the proxy reaches a loopback-bound Streamlit. On Linux (untested) either use `make ui LAN=1` and firewall port 8501, or run Caddy with host networking and `RAG_UPSTREAM=127.0.0.1:8501`. Anyone who can read the `caddy_data` volume can issue certificates your devices trust; the proxy authenticates nobody; `caddy:2-alpine` is a moving tag. This is not a setup for internet exposure.

## Threat model

| Threat | Defence |
|---|---|
| Direct prompt injection | normalised input matched against `injection_patterns.tsv`; stops before retrieval |
| Indirect injection in documents | chunks screened before the final cut and again before generation; drops are audited |
| Reading above clearance | signed token checked in-node; store-side filter plus fail-closed `guard_hits()` |
| Self-approval | requester cannot approve; reviewer needs `review` and enough clearance |
| PII at rest | redacted before checkpoints and audit; checkpoints sealed with AES-256-GCM |
| Audit tampering | append-only triggers, HMAC hash chain, signed anchors |
| Model tampering | SHA-256 pin on every ONNX model; offline at runtime |
| Cache poisoning | sealed rows keyed by workspace, clearance and index; only released answers |

Not covered: injection detection is pattern matching and can be paraphrased around, PII masking misses names and addresses, and chunk text in the vector and keyword indexes is not encrypted (use disk encryption).

## Design decisions

| Decision | Basis |
|---|---|
| fp32 NLI weights, never int8 (the int8 reranker stays: at most 0.56 logits drift) | measured |
| No Ollama embedding path | measured, one confound (see finding 4) |
| Reranker-gated relevance in the multilingual profiles, because similarity cannot separate in-scope from out-of-scope | measured on the author's calibration split |
| Trigram FTS5 tokenizer (keyword recall@3 86 against 80 for porter and unicode61, 98 questions) | measured, small |
| Two retry budgets: 2 query rewrites, 1 regeneration | reasoned, never swept |
| No OCR | reasoned, no measurement |

## Development

```bash
make test           # full suite
make test-offline   # the same with sockets blocked
make lint           # ruff
make typecheck      # mypy
make graph          # re-export docs/architecture.mmd after changing graph edges
```

CI runs lint, mypy and the suite twice (online and offline) against PostgreSQL, Qdrant and pgvector. Separate workflows score the real model (weekly, never gating), run security scans and build the accelerator wheels.

```text
rag_lab/         pipeline, retrieval, ingestion, security, storage, lang, ops, ui
crates/          Rust accelerator for the injection scan
eval/            golden set, corpora, baselines, measurements
tests/           test suite
knowledge_base/  the shipped workspace
deploy/          Caddyfile for LAN HTTPS
```

## License

Apache-2.0 ([LICENSE](LICENSE)). The XQuAD slice in `eval/external/` is CC BY-SA 4.0 ([notice](eval/external/README.md)).
