# Local RAG Lab

A local, zero-trust question-answering system for a small business: one or more administrators, a few employees, one computer, nothing sent outside it. **Answers are quotes.** A local model picks the sentences that answer the question, and the app copies them word for word with their file, section and date. The model never writes answer text.

It is a single-author portfolio project, **not a deployed product**. Its business test set is invented and written by the author.

![The web UI: an employee asking for a restricted figure gets "not found"; an answerable question is answered with the quoted sentence, its file, section and date](docs/ui-screenshot.png)

## How it works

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

The generated topology is [`docs/architecture.mmd`](docs/architecture.mmd) (`make graph`); a test fails when it goes stale.

| Stage | What is done |
|---|---|
| Knowledge base | two folders, `everyone/` and `admins/`; the folder decides who may read a file |
| Chunking | one passage per section; a long one is split between list items, rows or paragraphs, never inside one, without overlap; each names its file and headings |
| Embeddings | `bge-small-en-v1.5`, in process, pinned by SHA-256 |
| Index | one SQLite file: text, vectors, FTS5 keywords, access level; written all or nothing |
| Retrieval | meaning and keyword search (20 each), rank fusion, `bge-reranker-v2-m3` (int8), up to 5 passages; a list that was split is completed |
| Generation | `qwen3:8b` through Ollama returns line numbers under a JSON schema; temperature 0, fixed seed and context size; picking two or more steps of a numbered list quotes the whole list |
| Review | an answer waits only for conflicting versions, cut or incomplete evidence, a failed search, or a reranker that did not run; an approval from someone not allowed to give it is refused and the answer keeps waiting |
| Observability | audit log with a per-question trace; admin counts, not-found list, "this is wrong" reports |

## Measured

On 46 questions about an invented bike shop (64 documents, three of them admin-only), compared with the previous, larger design of this project (git tag `lab-v1`), same machine and chat model:

| Measure | before | now |
|---|---|---|
| Wrong answers released | 0 | 0 |
| Answerable questions answered correctly without a reviewer | 21 of 35 | 34 of 35 |
| Questions held for a reviewer | 10 of 46 | 1 of 46 |
| All needed sentences reached the model | 32 of 36 | 35 of 36 |
| Admin text reaching an employee | 0 | 0 |
| Median seconds per question (Apple M4, 16 GB) | 2.3 | 3.4 |

Read this with care: the author wrote both documents and questions, the held-out half was looked at after earlier changes, and 46 questions cannot show a wrong-answer rate below roughly 7%. The 98% target for needed text reaching the model is missed by one case. Details, method and what was not measured: [eval/README.md](eval/README.md).

## Quickstart

Needs Python 3.11–3.14, [Ollama](https://ollama.com) (`make setup` installs it with Homebrew when missing), and about 7 GB for the models (network needed once).

```bash
make setup                          # virtualenv, dependencies, Ollama and the chat model
make models                         # download and verify the embedder and reranker
make add-user ACCOUNT=me ADMIN=1    # the first account, an administrator; prompts for a password
make totp-enroll ADMIN=me           # two-factor sign-in, required for administrators
make sync ADMIN=me                  # index knowledge_base/ (the shipped documents describe this system)
make ui                             # http://127.0.0.1:8501
```

`make status` checks models, keys, index and audit chain. `make test` and `make eval` need no model server.

**Why no Docker:** it is one Python virtualenv driven by `make`. The chat model runs in native Ollama so it can use the Mac's GPU, which a container on macOS cannot; keys sit in the macOS keychain; the service is two LaunchAgents; and every measurement here was taken this way on a Mac. A container image would be a different, unmeasured setup.

### Demo: a small business

The shipped `knowledge_base/` only describes this system. To try it on the invented bike shop used for the measurements (after the steps above):

```bash
make demo ADMIN=me          # adds the invented documents under everyone/demo/ and admins/demo/, and indexes them
make ui
make demo-remove ADMIN=me   # back to how it was
```

Sign in as `me` and ask "Who can approve a refund of 120 EUR?". For the access rule, add an employee (`make add-user ACCOUNT=sam ADMIN=me`): what is in `admins/` is "not found" for them. `make demo` refuses when the knowledge base holds documents of your own, so nothing invented is mixed with real policy, and `make demo-remove` keeps any demo file you changed. Remove the demo before adding real documents. Git ignores everything in `knowledge_base/` except the shipped help files, so your own documents are not committed by accident.

## Settings

Set these in `.env` (see `.env.example`); every setting is in `rag_lab/config.py`.

| Setting | Default | Meaning |
|---|---|---|
| `KNOWLEDGE_BASE_DIR` | `knowledge_base/` | the folder holding `everyone/` and `admins/` |
| `OLLAMA_MODEL`, `OLLAMA_MODEL_DIGEST` | `qwen3:8b`, pinned | another model is refused unless its digest is given; its results are unmeasured |
| `OLLAMA_NUM_CTX` | 8192 | context size sent with every request |
| `RETENTION_DAYS` | 90 | age at which audit records and idle conversations are deleted |
| `SCAN_INTERVAL_SEC` | 300 | how often the running app indexes changed documents; 0 turns it off |
| `ADMIN_TOTP_REQUIRED` | on | admins must use two-factor sign-in; only `0`, `false`, `no` or `off` turn it off, any other word keeps it on |
| `ALLOW_LEGACY_PLAINTEXT` | off | set `1` once to open conversations saved unsealed by a version before sealing existed; unset it afterwards |
| `ALLOW_LEGACY_SEAL` | off | set `1` to open conversations sealed before they were bound to one thread (saved by an older release; they are unreadable otherwise); unset it afterwards |

The relevance cutoffs belong to the shipped embedder and reranker. After changing either, measure them again and run `make sync ADMIN=<admin> FORCE=1`.

### A different model

On a machine with more memory you can run another Ollama model. It must support JSON-schema output.

```bash
make ollama-pull OLLAMA_MODEL=<name> OLLAMA_MODEL_DIGEST=   # downloads it and prints the two lines that pin it
# put those lines in .env, replacing any OLLAMA_MODEL and OLLAMA_MODEL_DIGEST lines
make status                            # must say it matches its pinned digest
make eval-business                     # must pass before you rely on it
```

The first command ends with an error on purpose: nothing is pinned until you add the lines. Delete both lines to go back to the default. The measured results above are for `qwen3:8b` only. A model with room for longer prompts can also take a higher `OLLAMA_NUM_CTX`. The embedder and reranker stay as they are: the relevance cutoffs were measured for them.

## Operating it

`make help` lists every command. Once an administrator exists, commands that change accounts need `ADMIN=<admin>`.

### Documents

Put files in `knowledge_base/everyone/` or `knowledge_base/admins/` on the server; there are no uploads, and files elsewhere are not indexed. The running app picks up changes within five minutes, or use "Check documents now" or `make sync`. Unreadable files are listed for the administrator. If every document disappears the old index is kept until `make sync ADMIN=<admin> FORCE=1`.

| Format | Read | Not read |
|---|---|---|
| Word `.docx` | text including tracked insertions, content controls, text boxes, tables, footnotes; headings and lists | headers, footers, comments, hidden and deleted text, tables of contents |
| PowerPoint `.pptx` | slide text including groups, tables and SmartArt (as bullets) | speaker notes, hidden slides, charts |
| Excel `.xlsx` `.xlsm` | visible sheets, rows and columns; percentages and dates as shown | hidden cells, charts, comments; currency signs and fixed decimals appear as plain numbers; a workbook over 500,000 cells is refused |
| OpenDocument text `.odt` | text, text boxes, footnotes, tables, headings and lists | headers, footers, comments, deleted text, tables of contents |
| Web page `.html` `.htm` | all page text, collapsed sections and menus included; headings, lists and tables (a table holding another table is read as page layout: its cells stand apart without column labels) | scripts, templates, drawings |
| Markdown, text, `.csv` `.tsv` | UTF-8, UTF-16 or Windows-1252; Markdown tables and code; CSV with `, ; tab \|` | other encodings (the file is listed as unreadable) |
| PDF | the text layer; a header, footer or page number repeated on most pages is kept once | scans (no OCR); tables flatten to lines, columns can read out of order, hyphenated line ends stay split |

Other types (`.rtf`, `.epub`, `.xml`, `.json`, `.rst`, `.log`, legacy `.doc` `.xls` `.ppt`, images) are skipped and listed for the administrator with what to save them as.

Limits, by design: English only; no OCR or layout analysis.

### Accounts, roles and review

| Role | May |
|---|---|
| employee | ask questions; read `everyone/` |
| admin | the same, plus read `admins/`, review other people's held answers and manage accounts and indexing |

`make add-user ACCOUNT=<name> ADMIN=<admin> [MAKE_ADMIN=1]`, `make set-role`, `make set-password`, `make revoke-sessions`, `make delete-user`, `make users`. The last admin cannot be removed or demoted. A sign-in lasts 8 hours and ends after 30 minutes without activity; the token in the page address follows the same limits, so an old link does not sign anyone in. Turning on two-factor sign-in ends the account's other sessions. An admin's own held answer is shown at once, marked unverified and audited, since nobody may approve their own. Anyone else sees their held answer only once it is approved.

A conversation is shown only to the account that had it, and only while its role still reads what the conversation read: a demoted admin loses the earlier ones. Deleting an account deletes its conversations; the audit log keeps its records. Conversations saved by a version that did not record account ids are hidden from their owners after an upgrade. An answer from then that is still held stays in the review queue, but approving it reaches nobody: decide held answers before upgrading, or ask again afterwards.

| Locked out | Fix |
|---|---|
| Lost authenticator, has a recovery code | sign in with the code |
| Lost authenticator and codes | another admin: `make totp-disable ADMIN=<admin> ACCOUNT=<name>` |
| Forgot the password | any admin: `make set-password ACCOUNT=<name> ADMIN=<admin>` |
| A sole admin | at the machine: `make recover ACCOUNT=<name> RESET_TOTP=1` or `RESET_PASSWORD=1` (audited; `LOCAL_RECOVERY=off` disables it) |
| Lost the access or data key | no remedy except the key kept in custody |

Five wrong passwords or codes lock an account name for 15 minutes, whoever typed them. `make recover` for that account lifts the lock at once.

### Upgrading

After an upgrade, the first `make sync` (or the running app's next scan) re-indexes every file once, because a file's date is now part of what is compared. Conversations saved unsealed by a very old version are refused until you run once with `ALLOW_LEGACY_PLAINTEXT=1`. Conversations sealed before they were bound to one thread are refused until you run once with `ALLOW_LEGACY_SEAL=1`; unset it afterwards. Numbered steps are now quoted with their numbers, as written in the file.

### Keys, audit and backups

- Keys go to the OS keychain when one is usable, else to owner-only files (`KEY_STORE=auto|file|keyring`; `make migrate-keys`, `REVERSE=1` to go back). On macOS the keychain item belongs to the Python binary that created it, so a rebuilt `venv` can be asked again.
- `make audit-verify | audit-anchor`, and with `ADMIN=<admin>` (they print questions and reasons) `make audit-tail | audit-feedback | audit-harvest | audit-export`. The review commands sign you in before showing anything. Commands that run without a sign-in do so on purpose: scheduled upkeep (`audit-verify`, `audit-anchor`, `retention`, `backup`), recovery when nobody can sign in (`recover`, `backup-restore`), and `status` and `users`, which print counts and account names. Anyone who can run commands as this machine's user can reach the keys, so these sign-ins guard against casual reading, not against that user. Set `AUDIT_ANCHOR_COPY_DIR` to a second disk so a rewound anchor file is detected.
- `make retention [DAYS=90]` (the running app also applies it daily).
- `make backup` writes documents, accounts, audit log and conversations to `backups/`, encrypted where they hold content; `make backup-verify DIR=<dir>`, `make backup-restore DIR=<dir> OUT=<empty folder>`. **Backups exclude the keys, and without the data key a backup cannot be read: keep a copy of it elsewhere.**
- `make factory-reset` also deletes `knowledge_base/`.

### Running it as a service (macOS)

`make service-install` adds two LaunchAgents: the UI on `127.0.0.1:8501`, restarted if it stops, and a backup at 02:00 (or when the Mac next wakes) that is verified, followed by an audit anchor. The newest 14 verified backups are kept, and older ones are deleted only after a new one verifies. Folders of failed or part-written backups, and those made with `make backup`, are neither counted nor deleted: remove them by hand. `make status` shows the age of the last verified backup and fails when a scheduled one is over two days old. Logs are in `data/logs/`; `make service-uninstall` removes both jobs. While the service runs, `make ui` cannot use the same port.

- Set `BACKUP_DIR` in `.env` to another disk first: a backup on the same disk does not survive that disk.
- The agents start at **login**, not at power-on. With FileVault on, someone must log in after a restart (`sudo fdesetup authrestart` covers a planned one).
- Ollama must start at login too: turn that on in the Ollama app, or `brew services start ollama`.
- With keys in the keychain, macOS may ask to allow access the first time the service reads them: be at the machine for the first run and the first 02:00 backup.

### Restoring a backup

A backup holds no keys. Fetch `access.key` and `data.key` from custody first (`make migrate-keys REVERSE=1` produces the files to keep). Then, on a stopped app, in a fresh checkout that has had `make setup` and `make models`:

```bash
mkdir -p data && cp <custody>/access.key <custody>/data.key data/
make backup-verify DIR=<backup>
make backup-restore DIR=<backup> OUT=<empty folder>          # decrypts documents and accounts
cp -Rp <empty folder>/knowledge_base/. knowledge_base/        # -p keeps the file dates shown with quotes
cp -p <empty folder>/access_policy.json .
cp -p <backup>/audit.db <backup>/checkpoints.db data/
cp -p <backup>/audit_anchors.jsonl data/                      # if the backup has one
make sync ADMIN=<admin>
make audit-verify
```

## LAN HTTPS (optional)

`make ui` serves plain HTTP on `127.0.0.1` only (`.streamlit/config.toml`). For colleagues: `brew install caddy`, run `make ui`, then `make lan-tls RAG_LAN_HOST=<name of this machine>` (port 8443, `RAG_HTTPS_PORT` changes it; stop with `make lan-tls-down`), and install the certificate from `make lan-tls-ca` (`data/caddy-root.crt`) on each device. Anyone who can read `data/caddy/` can issue certificates those devices trust. The proxy authenticates nobody. This is not a setup for internet exposure.

## Threat model

| Threat | Defence |
|---|---|
| Injected instructions in documents | matching passages are not indexed; the model can only return line numbers, so it cannot be made to write anything of its own |
| Injected instructions in questions | same limit: the answer is document lines the account may read, or nothing |
| Reading above one's role | signed token checked in the pipeline; access filter in both searches plus a fail-closed check on every hit |
| Self-approval | the requester cannot approve; a reviewer must be an admin with two-factor sign-in |
| Personal data | questions are masked in logs and prompts; quotes are shown unmasked to those who may read the file; conversations are sealed with AES-256-GCM |
| Audit tampering | append-only triggers, HMAC hash chain, signed anchors |
| Swapped models | SHA-256 pin on embedder and reranker; digest pin on the chat model |
| Data leaving the machine | no runtime downloads; the model server must be a loopback address, reached without any proxy; Streamlit's browser usage statistics are off |

If you ran `lab-v1` or any commit before `b4df383`: Streamlit's usage statistics were on, and they sent Streamlit the page address, which carries the session token. Such a token stops working 30 minutes after last use and at most 8 hours after sign-in, so updating is enough.

Not covered: injection detection is English pattern matching; a procedure written as prose or bullets (a PDF or text file keeps only the markers written in it), or a numbered one from which the model picks a single step, can be quoted in part; a quoted line can be true to its file and still not answer the question, or lack a condition stated elsewhere; document text in the index is not encrypted (use FileVault or another disk encryption); Ollama itself has no authentication on the loopback port.

**What does not scale:** the index (`data/index.db`), source documents, audit log (`data/audit.db`), access policy (`access_policy.json`) and keys are local files for one machine. SQLite over a network file system is not safe.

## Development

```bash
make test           # full suite
make test-offline   # the same with sockets blocked
make lint           # ruff
make typecheck      # mypy
make eval           # retrieval, abstention and access gates
make eval-business  # the measured set above, with the real model
make graph          # re-export docs/architecture.mmd after changing graph edges
```

CI runs lint, mypy and the suite online and offline on Python 3.11 to 3.14; a separate workflow scans for secrets and vulnerable dependencies.

```text
rag_lab/         pipeline, retrieval, ingestion, security, storage, lang, ops, ui
eval/            golden set, business set, public slice, measurements
tests/           test suite
knowledge_base/  the shipped documents
deploy/          Caddyfile for LAN HTTPS
```

## License

Apache-2.0 ([LICENSE](LICENSE)). The XQuAD slice in `eval/external/` is CC BY-SA 4.0 ([notice](eval/external/README.md)).
