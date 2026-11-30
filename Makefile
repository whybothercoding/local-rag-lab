.DEFAULT_GOAL := help
truthy = $(filter 1 yes true on Yes True On YES TRUE ON,$(1))
.PHONY: help status setup ollama-setup models verify-models ollama-pull test test-offline lint typecheck coverage sync ui demo demo-remove service-install service-uninstall audit-verify audit-tail audit-feedback audit-harvest audit-anchor audit-export retention backup backups backup-verify backup-restore add-user set-role set-password revoke-sessions delete-user users reset-users factory-reset recover lan-tls lan-tls-down lan-tls-ca migrate-keys totp-enroll totp-recovery totp-disable eval eval-business eval-external eval-unanswerable graph clean reviews review approve reject

# 0. Command Reference & System Readiness
help:
	@echo "Local RAG Lab — Available Make Commands"
	@echo ""
	@echo "Setup & Health:"
	@echo "  make setup                                     Create venv and install Python dependencies"
	@echo "  make models                          Download and verify the pinned models"
	@echo "  make verify-models               Verify cached ONNX model SHA-256 hashes offline"
	@echo "  make ollama-pull                               Pull the chat model if absent and check its digest"
	@echo "  make ollama-setup                              Install Ollama if missing, then ollama-pull"
	@echo "  make lan-tls                                   Optional HTTPS for the UI on the LAN (native Caddy, README.md)"
	@echo "  make lan-tls-down                              Stop the LAN TLS proxy"
	@echo "  make lan-tls-ca                                Export Caddy's local root certificate for client devices"
	@echo "  make status                                    Check models, LLM, keys, index, and audit health"
	@echo "  make migrate-keys [REVERSE=1]                  Move the keys into the OS keychain (REVERSE=1: back into their files)"
	@echo ""
	@echo "RBAC & User Management (Admin-Only after first admin is created):"
	@echo "  Roles: employee (asks) | admin (also reviews held answers and manages)"
	@echo "  make users                                     List accounts and roles"
	@echo "  make add-user ACCOUNT=<u> ADMIN=1                The first account: an administrator"
	@echo "  make add-user ACCOUNT=<u> ADMIN=<admin> [MAKE_ADMIN=1]  Another account: an employee, or an administrator"
	@echo "  make set-role ACCOUNT=<u> ROLE=<admin|employee> ADMIN=<admin>"
	@echo "  make totp-enroll ADMIN=<me>                    Turn on two-factor sign-in for yourself (administrators)"
	@echo "  make totp-recovery ADMIN=<me>                  Replace your recovery codes"
	@echo "  make totp-disable ADMIN=<me> [ACCOUNT=<u>]     Turn it off (yours; another account's: administrators)"
	@echo "  make recover ACCOUNT=<u> [RESET_TOTP=1] [RESET_PASSWORD=1]  Operator break-glass at this machine for a locked-out account"
	@echo "  make set-password ACCOUNT=<u> ADMIN=<admin>    Reset a user's password and revoke active tokens"
	@echo "  make revoke-sessions ACCOUNT=<u> ADMIN=<admin> Sign a user out everywhere"
	@echo "  make delete-user ACCOUNT=<u> ADMIN=<admin> [YES=1]"
	@echo "  make reset-users ADMIN=<admin> [CONFIRM=yes]"
	@echo ""
	@echo "Knowledge base & UI:"
	@echo "  make sync ADMIN=<u> [FORCE=1]                  Index knowledge_base/everyone and knowledge_base/admins"
	@echo "  make ui [ADMIN=<u>]                            Launch Streamlit web interface"
	@echo "  make demo ADMIN=<u>                            Add the invented bike shop and index it"
	@echo "  make demo-remove ADMIN=<u>                     Remove it again and re-index"
	@echo "  make service-install                           macOS: UI at login and a nightly verified backup"
	@echo "  make service-uninstall                         Remove those two jobs"
	@echo ""
	@echo "Human-in-the-Loop (HITL) Compliance Review:"
	@echo "  make reviews [ACCOUNT=<u>]                    List held answers you may decide (sign-in)"
	@echo "  make review [THREAD=<id>] [ACCOUNT=<u>]        Interactive review of a paused thread"
	@echo "  make approve THREAD=<id> [ACCOUNT=<u>] [REASON=\"...\"]"
	@echo "  make reject THREAD=<id> [ACCOUNT=<u>] [REASON=\"...\"]"
	@echo ""
	@echo "Audit, Backups & Governance:"
	@echo "  make audit-verify                              Verify HMAC audit hash chain and anchors"
	@echo "  make audit-tail ADMIN=<u> [N=20]     Show most recent audit events"
	@echo "  make audit-feedback ADMIN=<u> [N=20] Show rejected answers and reviewer reasons"
	@echo "  make audit-harvest ADMIN=<u> [OUT=p] Export rejected answers as candidate eval cases"
	@echo "  make audit-anchor                              Record signed audit head hash anchor (+ AUDIT_ANCHOR_COPY_DIR copy)"
	@echo "  make audit-export ADMIN=<u> [OUT=file]         Export decrypted audit trail as JSONL"
	@echo "  make retention [DAYS=90]                       Prune expired audit records and idle checkpoints"
	@echo "  make backup                                    Create checksummed snapshot in backups/"
	@echo "  make backups                                   List existing backup snapshots"
	@echo "  make backup-verify DIR=<backup_dir>            Verify backup checksums, chain, and anchors"
	@echo "  make backup-restore DIR=<backup> OUT=<folder>  Decrypt documents and access policy from a backup"
	@echo ""
	@echo "Testing, Evaluation & Maintenance:"
	@echo "  make test                                      Run test suite (pytest -v)"
	@echo "  make test-offline                              Run test suite with all network sockets blocked"
	@echo "  make lint                                      Lint with ruff (pinned rule set)"
	@echo "  make typecheck                                 Type-check the rag_lab package with mypy"
	@echo "  make coverage                                  Run the suite with a per-module coverage report"
	@echo "  make eval                                      Offline retrieval and access gates (eval/golden.json, no model needed)"
	@echo "  make eval-business                             Small-business set with the local model; fails on a wrong answer"
	@echo "  make eval-external                             Public XQuAD slice (English), reported not gated (eval/external/)"
	@echo "  make eval-unanswerable                         Unanswerable XQuAD questions, every one must abstain (reported, not gated)"
	@echo "  make graph                                     Export LangGraph architecture diagram to docs/"
	@echo "  make clean                                     Remove caches and temporary artifacts"
	@echo "  make factory-reset [CONFIRM=yes]               Wipe all data, keys, users, indexes, and logs"

status:
	./venv/bin/python -m rag_lab.storage.workspace_manager

# 1. Bootstrap: create the venv and install pure-Python dependencies.
setup:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.lock
	./venv/bin/pip install -e . --no-build-isolation --no-deps
	@$(MAKE) --no-print-directory ollama-setup
	@echo "Setup complete. Next steps:"
	@echo "  1. 'make models' (one-time download; requires network)"
	@echo "  2. 'make add-user ACCOUNT=<name> ADMIN=1' to create your admin account"
	@echo "  3. (optional) 'make add-user ACCOUNT=<colleague> ADMIN=<name>' adds employees (MAKE_ADMIN=1 for another administrator)"
	@echo "  4. 'make sync ADMIN=<name>' to index knowledge_base/"
	@echo "  5. 'make ui' to launch the application"

# 2. One-time, network-enabled: download the pinned embedding model and verify its SHA-256
models:
	./venv/bin/python -m rag_lab.ops.fetch_models

# 3. Check the cached model against its pins without any network access
verify-models:
	./venv/bin/python -m rag_lab.ops.fetch_models --verify-only

# Optional HTTPS in front of the Streamlit UI, with a natively installed Caddy (`brew install caddy`).
lan-tls:
	@command -v caddy >/dev/null || { echo "Error: Caddy is not installed (brew install caddy)."; exit 1; }
	caddy start --config deploy/Caddyfile --adapter caddyfile

lan-tls-down:
	caddy stop

lan-tls-ca:
	@cp data/caddy/pki/authorities/local/root.crt data/caddy-root.crt && echo "Wrote data/caddy-root.crt (public certificate; install it as a trusted root on your devices)."

# 5. Optional: pull the Ollama chat model (name resolved by config.py, so .env applies). Embeddings are in-process ONNX.
ollama-pull:
	./venv/bin/python -m rag_lab.pipeline.ollama

# Install Ollama when missing (Homebrew), fetch the chat model if absent and check it is the pinned one. NO_OLLAMA=1 skips.
ollama-setup:
	@if [ -n "$(NO_OLLAMA)" ]; then echo "Skipping Ollama."; exit 0; fi; \
	if ! command -v ollama >/dev/null; then \
		command -v brew >/dev/null || { echo "Install Ollama from https://ollama.com/download, then run 'make ollama-setup'."; exit 1; }; \
		brew install ollama && brew services start ollama && sleep 5; \
	fi; \
	./venv/bin/python -m rag_lab.pipeline.ollama

# 6. Run the test suite
test:
	./venv/bin/pytest -v

# 7. Same suite with every outbound connection blocked, proving the app needs no network
test-offline:
	RAG_OFFLINE=1 ./venv/bin/pytest -v

# Lint gate (rule set pinned in pyproject.toml) and the coverage report CI prints
lint:
	./venv/bin/ruff check .

typecheck:
	./venv/bin/mypy rag_lab

coverage:
	./venv/bin/pytest -q --cov=. --cov-report=term-missing:skip-covered

# 8. Indexing: unchanged files are skipped unless FORCE=1.
sync:
	@test -n "$(ADMIN)" || (echo "Indexing is an administrative action. Run: make sync ADMIN=<admin account> [FORCE=1]" && exit 1)
	./venv/bin/python -m rag_lab.ingestion.ingest $(if $(call truthy,$(FORCE)),--force,) --as "$(ADMIN)"

# The invented small business (the evaluation corpus) in everyone/demo/ and admins/demo/, and its removal.
demo:
	@test -n "$(ADMIN)" || (echo "Usage: make demo ADMIN=<admin account>" && exit 1)
	./venv/bin/python -m rag_lab.ops.demo add --as "$(ADMIN)"

demo-remove:
	@test -n "$(ADMIN)" || (echo "Usage: make demo-remove ADMIN=<admin account>" && exit 1)
	./venv/bin/python -m rag_lab.ops.demo remove --as "$(ADMIN)"

# macOS LaunchAgents: the UI at login (restarted if it stops) and a nightly verified backup.
service-install:
	./venv/bin/python -m rag_lab.ops.service install

service-uninstall:
	./venv/bin/python -m rag_lab.ops.service uninstall

# 9. Sync, then launch the UI headlessly, on 127.0.0.1 (.streamlit/config.toml). Colleagues connect through 'make lan-tls'.
ui:
	@if [ -n "$(LAN)" ]; then echo "LAN=1 served plain HTTP and was removed. Run 'make ui', then 'make lan-tls RAG_LAN_HOST=<name of this machine>'."; exit 1; fi
	@if [ -n "$(ADMIN)" ]; then ./venv/bin/python -m rag_lab.ingestion.ingest --as "$(ADMIN)" || echo "Indexing failed; launching the UI anyway."; else echo "Skipping indexing. To index knowledge_base/ on launch: make ui ADMIN=<admin account>"; fi
	STREAMLIT_SERVER_HEADLESS=$${STREAMLIT_SERVER_HEADLESS:-true} STREAMLIT_BROWSER_GATHER_USAGE_STATS=false ./venv/bin/streamlit run ui.py

# 10. Verify the audit hash chain (exits non-zero if any record was altered or removed)
audit-verify:
	./venv/bin/python -m rag_lab.security.audit verify

# 11. Show recent audit events (defaults to N=20)
audit-tail:
	@test -n "$(ADMIN)" || (echo "Usage: make audit-tail ADMIN=<admin account>" && exit 1)
	./venv/bin/python -m rag_lab.security.audit tail -n "$(or $(N),20)" --as "$(ADMIN)"

# 15. Anchor the audit head hash. Run on a schedule. With AUDIT_ANCHOR_COPY_DIR the anchors are also written to a
# second location (another disk or share); the command exits non-zero when that copy cannot be updated.
audit-anchor:
	./venv/bin/python -m rag_lab.security.audit anchor

# Export decrypted audit trail as JSON lines (to stdout or OUT=<file>)
audit-export:
	@test -n "$(ADMIN)" || (echo "Usage: make audit-export ADMIN=<admin account>" && exit 1)
	./venv/bin/python -m rag_lab.security.audit export $(if $(OUT),-o "$(OUT)",) --as "$(ADMIN)"

# 16. Apply the retention policy (90 days by default) to audit records and idle checkpoint threads
retention:
	./venv/bin/python -m rag_lab.storage.retention $(if $(DAYS),--days "$(DAYS)",)

# 17. Consistent, checksummed backup of the audit log, checkpoints, anchors, and policy (keys excluded)
backup:
	./venv/bin/python -m rag_lab.storage.backup create

backups:
	./venv/bin/python -m rag_lab.storage.backup list

# 18. Verify a backup: make backup-verify DIR=backups/backup-<timestamp>
backup-verify:
	@test -n "$(DIR)" || (echo "Set DIR=<backup directory>" && exit 1)
	./venv/bin/python -m rag_lab.storage.backup verify "$(DIR)"

# Decrypt a backup's documents and access policy into an empty folder
backup-restore:
	@test -n "$(DIR)" && test -n "$(OUT)" || (echo "Usage: make backup-restore DIR=<backup directory> OUT=<empty folder>" && exit 1)
	./venv/bin/python -m rag_lab.storage.backup restore "$(DIR)" "$(OUT)"

# 11b. Keys: move the access and data keys into the OS keychain, or back into their owner-only files.
# Keys in the keychain are not covered by `make backup`: keep a copy in custody (REVERSE=1 restores the files).
migrate-keys:
	./venv/bin/python -m rag_lab.security.keystore migrate $(if $(call truthy,$(REVERSE)),--reverse,)

# 12. Account & Role-Based Access Control (RBAC) Management
users:
	./venv/bin/python -m rag_lab.security.access list

add-user:
	@test -n "$(ACCOUNT)" || (echo "Usage: make add-user ACCOUNT=<username> [ADMIN=1|<admin>] [MAKE_ADMIN=1]" && exit 1)
	@if [ "$(ADMIN)" = "1" ]; then \
		./venv/bin/python -m rag_lab.security.access add-user "$(ACCOUNT)" --admin; \
	else \
		./venv/bin/python -m rag_lab.security.access $(if $(ADMIN),--as "$(ADMIN)",) add-user "$(ACCOUNT)" $(if $(call truthy,$(or $(MAKE_ADMIN),$(IS_ADMIN))),--admin,); \
	fi

set-role:
	@test -n "$(ACCOUNT)" && test -n "$(ROLE)" || (echo "Usage: make set-role ACCOUNT=<username> ROLE=<admin|employee> ADMIN=<admin>" && exit 1)
	./venv/bin/python -m rag_lab.security.access $(if $(ADMIN),--as "$(ADMIN)",) set-role "$(ACCOUNT)" "$(ROLE)"

# Break-glass for an account that cannot sign in (lost authenticator and codes, forgotten password), including a sole
# admin. No sign-in: run it at the machine, from a terminal. See README "When someone is locked out".
recover:
	@test -n "$(ACCOUNT)" && { test -n "$(call truthy,$(RESET_TOTP))" || test -n "$(call truthy,$(RESET_PASSWORD))"; } || (echo "Usage: make recover ACCOUNT=<account> [RESET_TOTP=1] [RESET_PASSWORD=1]" && exit 1)
	./venv/bin/python -m rag_lab.security.access recover "$(ACCOUNT)" $(if $(call truthy,$(RESET_TOTP)),--totp,) $(if $(call truthy,$(RESET_PASSWORD)),--password,)

totp-enroll:
	@test -n "$(ADMIN)" || (echo "Usage: make totp-enroll ADMIN=<your account>" && exit 1)
	./venv/bin/python -m rag_lab.security.access --as "$(ADMIN)" totp-enroll

totp-recovery:
	@test -n "$(ADMIN)" || (echo "Usage: make totp-recovery ADMIN=<your account>" && exit 1)
	./venv/bin/python -m rag_lab.security.access --as "$(ADMIN)" totp-recovery

totp-disable:
	@test -n "$(ADMIN)" || (echo "Usage: make totp-disable ADMIN=<your account> [ACCOUNT=<account to reset>]" && exit 1)
	./venv/bin/python -m rag_lab.security.access --as "$(ADMIN)" totp-disable $(if $(ACCOUNT),"$(ACCOUNT)",)

set-password:
	@test -n "$(ACCOUNT)" || (echo "Usage: make set-password ACCOUNT=<username> ADMIN=<admin>" && exit 1)
	./venv/bin/python -m rag_lab.security.access $(if $(ADMIN),--as "$(ADMIN)",) set-password "$(ACCOUNT)"

revoke-sessions:
	@test -n "$(ACCOUNT)" || (echo "Usage: make revoke-sessions ACCOUNT=<username> ADMIN=<admin>" && exit 1)
	./venv/bin/python -m rag_lab.security.access $(if $(ADMIN),--as "$(ADMIN)",) revoke-sessions "$(ACCOUNT)"

delete-user:
	@test -n "$(ACCOUNT)" || (echo "Usage: make delete-user ACCOUNT=<username> ADMIN=<admin> [YES=1]" && exit 1)
	./venv/bin/python -m rag_lab.security.access $(if $(ADMIN),--as "$(ADMIN)",) delete-user "$(ACCOUNT)" $(if $(call truthy,$(or $(YES),$(CONFIRM))),-y,)

# 12. Human-in-the-Loop compliance review CLI targets
# List all threads awaiting human review
reviews:
	./venv/bin/python -m rag_lab.ops.approve --list $(if $(ACCOUNT),--approver "$(ACCOUNT)",)

# Interactive review of a paused thread (auto-selects first pending thread if THREAD not set)
review:
	./venv/bin/python -m rag_lab.ops.approve $(if $(THREAD),--thread "$(THREAD)",) $(if $(ACCOUNT),--approver "$(ACCOUNT)",)

# Direct approval of a candidate answer
approve:
	@test -n "$(THREAD)" || (echo "Usage: make approve THREAD=<thread_id> [ACCOUNT=<reviewer>] [REASON=\"reason\"]" && exit 1)
	./venv/bin/python -m rag_lab.ops.approve --thread "$(THREAD)" --action approved $(if $(ACCOUNT),--approver "$(ACCOUNT)",) $(if $(REASON),--reason "$$REASON",)

# Direct rejection of a candidate answer
reject:
	@test -n "$(THREAD)" || (echo "Usage: make reject THREAD=<thread_id> [ACCOUNT=<reviewer>] [REASON=\"reason\"]" && exit 1)
	./venv/bin/python -m rag_lab.ops.approve --thread "$(THREAD)" --action rejected $(if $(ACCOUNT),--approver "$(ACCOUNT)",) $(if $(REASON),--reason "$$REASON",)

# 13. Offline evaluation gate: retrieval, answer, and access-control metrics on eval/corpus
eval:
	./venv/bin/python -m rag_lab.ops.eval

# The small-business set with the real model (needs 'ollama serve'): fails on any wrong or leaked answer
eval-business:
	@mkdir -p eval/out
	HF_HUB_OFFLINE=1 PYTHONPATH=. ./venv/bin/python eval/business/run_lab_v1.py eval/out/business.json current
	./venv/bin/python eval/business/score.py eval/out/business.json --gate

# Public XQuAD slice (eval/external/): reported, never gated
eval-external:
	./venv/bin/python -m rag_lab.ops.eval --external

# Questions the public slice's documents cannot answer (eval/external/): reported, never gated
eval-unanswerable:
	./venv/bin/python -m rag_lab.ops.eval --unanswerable

# Export LangGraph topology to docs/architecture.mmd (and .png if mmdc is installed)
graph:
	./venv/bin/python -m rag_lab.ops.export_graph

# List answers reviewers rejected, with their reasons (defaults to N=20)
audit-feedback:
	@test -n "$(ADMIN)" || (echo "Usage: make audit-feedback ADMIN=<admin account>" && exit 1)
	./venv/bin/python -m rag_lab.security.audit feedback -n "$(or $(N),20)" --as "$(ADMIN)"

# Export reviewer rejections as candidate golden eval cases (feedback loop)
audit-harvest:
	@test -n "$(ADMIN)" || (echo "Usage: make audit-harvest ADMIN=<admin account>" && exit 1)
	./venv/bin/python -m rag_lab.security.audit harvest -n "$(or $(N),50)" $(if $(OUT),--output "$(OUT)",) --as "$(ADMIN)"

# 14. Clean caches and test artifacts
clean:
	find . \( -path ./venv -o -path ./.git \) -prune -o -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name ".DS_Store" -delete
	rm -rf .pytest_cache .coverage htmlcov eval/out *.log *.egg-info

# 19. Delete all users and reset the access policy
reset-users:
	./venv/bin/python -m rag_lab.security.access $(if $(ADMIN),--as "$(ADMIN)",) reset-users $(if $(call truthy,$(or $(CONFIRM),$(YES))),-y,)

# 20. Complete zero-trace factory reset (wipes policy, data, audit, checkpoints, keys, vectors, source documents, and caches)
factory-reset:
	@if [ "$(CONFIRM)" != "yes" ] && [ "$(YES)" != "1" ] && [ "$(YES)" != "yes" ]; then \
		printf "WARNING: This permanently deletes all user accounts, audit logs, checkpoints, encryption keys, indexed vectors and source documents (knowledge_base/).\nType 'yes' to proceed: "; \
		read ans; \
		if [ "$$ans" != "yes" ]; then \
			echo "Factory reset cancelled."; \
			exit 1; \
		fi; \
	fi
	./venv/bin/python -m rag_lab.security.keystore forget || echo "Warning: keychain entries could not be removed; delete the local-rag-lab entries in your keychain app by hand."
	rm -f access_policy.json access_policy.json.*.bak access_policy.json.lock
	rm -rf data
	rm -rf knowledge_base
	rm -rf backups
	rm -rf eval/out
	find . \( -path ./venv -o -path ./.git \) -prune -o -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name ".DS_Store" -delete
	rm -rf .pytest_cache .coverage htmlcov *.log *.egg-info
	@echo "Factory reset complete. System restored to clean initial state."
