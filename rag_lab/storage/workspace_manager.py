#!/usr/bin/env python3
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

from rag_lab.config import settings
from rag_lab.storage.vector_store import WorkspaceNotIndexed, get_vector_store, vector_store_status

if TYPE_CHECKING:
    from rag_lab.ingestion.ingest import IngestResult

logger = logging.getLogger("workspace_manager")

# Keeps ids short enough for thread names and file paths.
_MAX_WORKSPACE_ID = 48
# The one knowledge base. The index, audit log and checkpoints file their rows under this name.
KNOWLEDGE_BASE = "company"


def sanitize_workspace_id(raw_name: str) -> str:
    """Sanitizes user input into a safe filesystem/collection slug.
    Collapses spaces, dashes, and symbols into single underscores.
    """
    cleaned = raw_name.strip().lower()
    # Replace any sequence of non-alphanumeric characters with a single underscore
    cleaned = re.sub(r'[^a-z0-9]+', '_', cleaned)
    return cleaned.strip('_')[:_MAX_WORKSPACE_ID].strip('_')


def ensure_base_dirs():
    """Ensure all required root directories exist on disk."""
    os.makedirs(Path(settings.index_path).parent, exist_ok=True)


def sync_knowledge_base(force: bool = False, actor: str = "system") -> "IngestResult":
    """Index `everyone/` and `admins/` under KNOWLEDGE_BASE_DIR. Unchanged files are skipped by their hashes."""
    from rag_lab.ingestion.ingest import ingest_workspace
    from rag_lab.security.access import FOLDER_CLEARANCE

    ensure_base_dirs()
    root = Path(settings.knowledge_base_dir)
    for folder in FOLDER_CLEARANCE:
        (root / folder).mkdir(parents=True, exist_ok=True)
    result = ingest_workspace(KNOWLEDGE_BASE, str(root), force=force, actor=actor)
    # Text indexed under the workspaces of earlier versions is removed, not kept out of sight.
    try:
        store = get_vector_store()
        for stale in store.workspaces() - {KNOWLEDGE_BASE}:
            store.delete(stale)
    except Exception as exc:
        if result.ok:
            raise
        logger.debug("Skipping stale workspace cleanup after failed sync: %s", exc)
    return result


def get_stats() -> Dict[str, Any]:
    """Indexed files and chunks, and the embedding model that built them."""
    store = get_vector_store()
    try:
        chunks = store.count(KNOWLEDGE_BASE)
    except WorkspaceNotIndexed:
        chunks = 0
    manifest = store.manifest(KNOWLEDGE_BASE) or {}
    return {"files": len(manifest.get("files", {})), "chunks": chunks, "embedding": manifest.get("embedding")}


def print_status() -> int:
    """Print an end-to-end operational readiness and health summary."""
    from rag_lab.security.access import PolicyIntegrityError, list_users
    import httpx

    from rag_lab.config import TESTED_OLLAMA_VERSION, settings

    from rag_lab.ops.approve import list_pending_threads
    from rag_lab.pipeline.graph import workflow
    from rag_lab.security.audit import verify_anchors, verify_chain
    from rag_lab.storage.checkpointer import get_checkpointer
    from rag_lab.retrieval.embedding_provider import EmbeddingUnavailableError, embedding_fingerprint
    from rag_lab.pipeline.ollama import ModelUnavailableError, local_client, ollama_models, ollama_version, verify_chat_model
    from rag_lab.security.model_integrity import ModelIntegrityError, verify_model

    ok = True
    print("=== Local RAG Lab: System Status ===")

    # 1. Embedding provider and pinned ONNX models. Only the models this configuration loads are required.
    runtime_fingerprint: str | None = None
    provider = ""
    try:
        runtime_fingerprint = embedding_fingerprint()
        provider = runtime_fingerprint.split(":", 1)[0]
        print(f"[OK] Models              : {settings.fastembed_model}, reranker {settings.reranker_model} ("
              f"relevance gate: {settings.relevance_gate})")
        print(f"[OK] Embedding provider  : {runtime_fingerprint}")
    except EmbeddingUnavailableError as exc:
        print(f"[!!] Embedding provider  : {exc}")
        ok = False
    required = ([settings.fastembed_model] if provider == "fastembed" else []) + ([settings.reranker_model] if settings.enable_reranker else [])
    for model_name in required:
        try:
            verify_model(model_name, settings.models_dir)
            print(f"[OK] Model verified      : {model_name}")
        except ModelIntegrityError as exc:
            print(f"[!!] Model unverified    : {model_name} ({exc})")
            ok = False

    # 2. Ollama. Optional unless a setting depends on it.
    pulled = ollama_models(settings.ollama_base_url)
    if pulled is None:
        print(f"[!!] Ollama              : offline at {settings.ollama_base_url}; no question can be answered")
        ok = False
    elif settings.chat_model in pulled:
        with local_client(5) as client:
            try:
                verify_chat_model(client)
                print(f"[OK] Ollama              : {settings.chat_model} matches its pinned digest")
            except (ModelUnavailableError, httpx.HTTPError, ValueError) as exc:
                print(f"[!!] Ollama              : {exc}; no question can be answered")
                ok = False
        version = ollama_version()
        if version != TESTED_OLLAMA_VERSION:
            print(f"[--] Ollama version      : {version}; measured with {TESTED_OLLAMA_VERSION} (run 'make eval-business')")
    else:
        print(f"[!!] Ollama              : up, but {settings.chat_model} is not pulled (run 'make ollama-pull')")
        ok = False

    # 3. Accounts & RBAC policy
    try:
        users = list_users()
        admins = sum(1 for u in users if u["admin"])
        print(f"[OK] Accounts            : {len(users)} ({admins} admin, {len(users) - admins} employee)")
        if users and not admins:
            print("[--] Review coverage     : no administrator, so a held answer would wait forever")
    except PolicyIntegrityError as exc:
        print(f"[!!] RBAC policy error   : {exc}")
        ok = False

    # 3b. Keys: the OS keychain, or key files (advisory where no keychain exists, a fault if a pointer is broken)
    from rag_lab.security.keystore import key_storage_report
    for marker, text in key_storage_report(
        {"access": Path(settings.access_key_path), "data": Path(settings.data_key_path)}
    ):
        print(f"[{marker}] Key storage          : {text}")
        ok = ok and marker != "!!"

    # 3c. Where the vectors live, and whether that place answers
    store_ok, store_line = vector_store_status()
    print(f"[{'OK' if store_ok else '!!'}] Vector store        : {store_line}")
    ok = ok and store_ok

    # 4. Knowledge base
    if store_ok:
        stats = get_stats()
        if not stats["chunks"]:
            print(f"[--] Knowledge base      : nothing indexed (put files in {settings.knowledge_base_dir}/everyone or /admins, "
                  "then 'make sync ADMIN=<admin>')")
        elif stats["embedding"] and runtime_fingerprint and stats["embedding"] != runtime_fingerprint:
            print(f"[!!] Knowledge base      : indexed with {stats['embedding']} but the runtime uses {runtime_fingerprint}; "
                  "run 'make sync ADMIN=<admin> FORCE=1'")
            ok = False
        else:
            print(f"[OK] Knowledge base      : {stats['files']} files, {stats['chunks']} chunks")

    # 5. Pending HITL reviews
    try:
        with get_checkpointer() as saver:
            app = workflow.compile(checkpointer=saver)
            pending = list_pending_threads(app)
        print(f"[OK] Pending HITL reviews: {len(pending)} thread(s)")
    except Exception as exc:
        print(f"[!!] Checkpointer error  : {exc}")
        ok = False

    # 6. Audit chain & anchors
    from rag_lab.config import settings
    if not Path(settings.audit_db_path).exists():
        print("[OK] Audit log integrity : 0 record(s) verified (not initialized yet)")
    else:
        chain_ok, bad_seq, count = verify_chain()
        anchors_ok, problems, anchor_count = verify_anchors()
        if chain_ok and anchors_ok:
            print(f"[OK] Audit log integrity : {count} record(s) verified, {anchor_count} anchor(s) intact")
        else:
            if not chain_ok:
                print(f"[!!] Audit chain broken  : seq {bad_seq}")
            for problem in problems:
                print(f"[!!] Audit anchor error  : {problem}")
            ok = False
        if settings.audit_anchor_copy_dir:
            if chain_ok and anchors_ok:
                print(f"[OK] Anchor copy         : {settings.audit_anchor_copy_dir} (in step with the primary)")
        else:
            print("[--] Anchor copy         : none (set AUDIT_ANCHOR_COPY_DIR to a second location so a rewound "
                  "anchor file is detectable)")

    # 7. Scheduled backups: a job that fails does so silently, so its age is shown here
    from rag_lab.ops.service import backup_status

    marker, line = backup_status()
    print(f"[{marker}] Backups             : {line}")
    ok = ok and marker != "!!"

    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    import argparse

    argparse.ArgumentParser(description="Show system health: models, accounts, keys, index and audit log").parse_args(argv)
    return print_status()


if __name__ == "__main__":
    import sys
    sys.exit(main())
