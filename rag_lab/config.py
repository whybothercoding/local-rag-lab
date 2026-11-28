"""Runtime configuration for the local RAG lab: one mutable `settings` object, read at call time.

Values come from the environment, with a `.env` file in the project root filling gaps (existing
environment variables win). `settings` is built once, when this module is first imported, so a caller
that redirects stores through the environment (eval, the test setup) must do so before any project
import. Code reads `settings.<field>` when it runs, never a copy taken at import, so tests and tools
can override a field with `monkeypatch.setattr(settings, "<field>", value)`.

Defaults match the models a fresh `make setup` machine downloads.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields

from dotenv import load_dotenv

# Importing the package sets the offline defaults (HF_HUB_OFFLINE) and ROOT.
from rag_lab import ROOT

load_dotenv(ROOT / ".env")

# Fixed values: not configuration, so they stay plain constants.
DEFAULT_SQLITE_PATH = str(ROOT / "data" / "checkpoints.db")
DEFAULT_DB_URI = f"sqlite:///{DEFAULT_SQLITE_PATH}"


# The chat model (eval/README.md, Chat model choice): Apache 2.0, about 6 GB at the context size sent.
DEFAULT_CHAT_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
# What was measured (eval/README.md). Other weights under the same name are refused; another Ollama version is
# reported by `make status`, because its desktop app updates itself and refusing would stop the system unasked.
DEFAULT_CHAT_MODEL_DIGEST = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
TESTED_OLLAMA_VERSION = "0.40.16"


# The models and the numbers measured for them (eval/README.md, "Choosing the models"). The cutoffs live on these
# models' score scales: changing a model means measuring them again on the calibration questions, never reusing them.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# The query prefix the embedder's authors recommend; passages take none.
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3-int8"


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    # --- storage -------------------------------------------------------------------------------
    db_uri: str
    # The one index file: chunk text, vectors, keywords, clearance and manifests (rag_lab.storage.vector_store).
    index_path: str
    knowledge_base_dir: str
    audit_db_path: str
    access_policy_path: str
    access_key_path: str
    # Encrypts audit payloads and checkpoint state. Keep its backup custody separate from the backups themselves.
    data_key_path: str
    anchor_path: str
    # A second place for audit anchors (another disk, a mount, a synced folder). Empty means none.
    audit_anchor_copy_dir: str
    # Where the two keys above live: "auto" (OS keychain when one is usable, else the key files), "file",
    # or "keyring" (required; an unusable keychain is an error). Existing key files stay files until
    # `make migrate-keys`. See rag_lab/security/keystore.py.
    key_store: str
    # Service name for keychain entries; each key gets its own random account name, stored in its key file.
    key_service: str
    # Whether `make recover` (the operator-run break-glass for a locked-out account) may run. On by default: this
    # is a local-first tool and its operator owns the machine. Turn it off on a shared host.
    local_recovery: bool
    # Administrators can do nothing administrative, and review nothing, until two-factor sign-in is on.
    admin_totp_required: bool
    # Sent with every model request: the context size and the seed (temperature is always 0).
    ollama_num_ctx: int
    ollama_seed: int
    # Name of a registered envelope-encryption provider (Vault/KMS) that wraps newly created keys. Empty: none.
    key_envelope: str
    backup_dir: str
    # Audit records and idle checkpoint threads older than this are deleted. Six months.
    retention_days: int
    # How often the running app looks for changed documents; 0 turns the scan off.
    scan_interval_sec: int
    # Keep source files bounded so one huge file cannot exhaust memory.
    max_source_bytes: int

    ollama_base_url: str
    # The only weights `chat_model` may have. A model other than the default needs OLLAMA_MODEL_DIGEST.
    chat_model_digest: str
    chat_model: str
    # A hung model server must not hang the app: every chat request gives up after this many seconds.
    ollama_timeout_sec: float
    embedding_provider: str
    fastembed_model: str
    reranker_model: str
    embedding_query_prefix: str
    embedding_passage_prefix: str
    enable_reranker: bool
    models_dir: str

    # Relevance gate: retrieval abstains unless the best chunk clears one of these. Calibrated on the
    # eval calibration split (see eval/README.md): answerable questions scored similarity 0.72-0.91 and
    # coverage 0.50-1.00; out-of-scope ones 0.42-0.54 and 0.00-0.25. The thresholds sit in those gaps.
    relevance_min_similarity: float
    # Relevance gate: "reranker" (the best passage's cross-encoder logit, used when the reranker runs) or
    # "similarity" (vector similarity or word coverage).
    relevance_gate: str
    relevance_min_rerank_score: float
    # With the reranker gate, a passage is kept only if it clears the relevance floor and scores within this
    # many logits of the best one; the best passage is always kept.
    rerank_keep_margin: float
    relevance_min_coverage: float
    # Candidate retrieval widths: dense candidates, sparse candidates, fused candidate pool, and reranked top passages
    retrieval_dense_k: int
    retrieval_sparse_k: int
    retrieval_fusion_top_n: int
    retrieval_rerank_top_k: int

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            db_uri=_env("DB_URI", DEFAULT_DB_URI),
            index_path=_env("INDEX_PATH", str(ROOT / "data" / "index.db")),
            knowledge_base_dir=_env("KNOWLEDGE_BASE_DIR", str(ROOT / "knowledge_base")),
            audit_db_path=_env("AUDIT_DB_PATH", str(ROOT / "data" / "audit.db")),
            access_policy_path=_env("ACCESS_POLICY_PATH", str(ROOT / "access_policy.json")),
            access_key_path=_env("ACCESS_KEY_PATH", str(ROOT / "data" / "access.key")),
            data_key_path=_env("DATA_KEY_PATH", str(ROOT / "data" / "data.key")),
            anchor_path=_env("ANCHOR_PATH", str(ROOT / "data" / "audit_anchors.jsonl")),
            audit_anchor_copy_dir=_env("AUDIT_ANCHOR_COPY_DIR", ""),
            key_store=_env("KEY_STORE", "auto").strip().lower(),
            key_service=_env("KEY_SERVICE", "local-rag-lab"),
            key_envelope=_env("KEY_ENVELOPE", "").strip(),
            local_recovery=_flag("LOCAL_RECOVERY", "on"),
            admin_totp_required=_flag("ADMIN_TOTP_REQUIRED", "on"),
            ollama_num_ctx=int(_env("OLLAMA_NUM_CTX", "8192")),
            ollama_seed=int(_env("OLLAMA_SEED", "7")),
            backup_dir=_env("BACKUP_DIR", str(ROOT / "backups")),
            retention_days=int(_env("RETENTION_DAYS", "90")),
            scan_interval_sec=int(_env("SCAN_INTERVAL_SEC", "300")),
            max_source_bytes=int(_env("MAX_SOURCE_BYTES", str(25 * 1024 * 1024))),
            ollama_base_url=_env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
            chat_model=_env("OLLAMA_MODEL", DEFAULT_CHAT_MODEL),
            chat_model_digest=_env("OLLAMA_MODEL_DIGEST", DEFAULT_CHAT_MODEL_DIGEST
                                   if _env("OLLAMA_MODEL", DEFAULT_CHAT_MODEL) == DEFAULT_CHAT_MODEL else ""),
            ollama_timeout_sec=float(_env("OLLAMA_TIMEOUT_SEC", "120")),
            embedding_provider=_env("EMBEDDING_PROVIDER", "fastembed"),
            fastembed_model=_env("FASTEMBED_MODEL", EMBEDDING_MODEL),
            reranker_model=_env("RERANKER_MODEL", RERANKER_MODEL),
            embedding_query_prefix=_env("EMBEDDING_QUERY_PREFIX", EMBEDDING_QUERY_PREFIX),
            embedding_passage_prefix=_env("EMBEDDING_PASSAGE_PREFIX", ""),
            enable_reranker=_flag("ENABLE_RERANKER", "true"),
            models_dir=_env("MODELS_DIR", str(ROOT / "models")),
            relevance_min_similarity=float(_env("RELEVANCE_MIN_SIMILARITY", "0.65")),
            relevance_gate=_env("RELEVANCE_GATE", "reranker"),
            relevance_min_rerank_score=float(_env("RELEVANCE_MIN_RERANK_SCORE", "-9")),
            rerank_keep_margin=float(_env("RERANK_KEEP_MARGIN", "5.0")),
            relevance_min_coverage=float(_env("RELEVANCE_MIN_COVERAGE", "0.40")),
            retrieval_dense_k=int(_env("RETRIEVAL_DENSE_K", "20")),
            retrieval_sparse_k=int(_env("RETRIEVAL_SPARSE_K", "20")),
            retrieval_fusion_top_n=int(_env("RETRIEVAL_FUSION_TOP_N", "20")),
            retrieval_rerank_top_k=int(_env("RETRIEVAL_RERANK_TOP_K", "5")),
        )


settings = Settings.from_env()

# Former module constant name -> settings field, for tooling and the migration test.
LEGACY_NAMES = {f.name.upper(): f.name for f in fields(Settings)} | {"OLLAMA_MODEL": "chat_model", "CHAT_MODEL": "chat_model"}
