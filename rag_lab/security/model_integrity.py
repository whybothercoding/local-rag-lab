"""SHA-256 verification for locally cached model weights.

Every model the application loads must be pinned here. Files are checked before
they are handed to ONNX Runtime, and unpinned or altered weights are refused.

The pins were taken from a download made on this project's first setup. They
protect against tampering after that download; they do not vouch for the
download itself. Review any change to a pin deliberately.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from rag_lab.config import settings


class ModelIntegrityError(RuntimeError):
    """A model is missing, unpinned, or does not match its pinned hashes."""


# Model name -> Hugging Face repo, exact revision (commit), and SHA-256 of each file the loader needs.
PINNED_MODELS: dict[str, dict] = {
    "BAAI/bge-small-en-v1.5": {
        "repo": "Qdrant/bge-small-en-v1.5-onnx-Q",
        "revision": "aa8f8b060edb00e03bfdd08813a2949946c8ba55",
        "files": {
            "config.json": "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
            "model_optimized.onnx": "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
            "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
        },
    },
    "BAAI/bge-reranker-v2-m3-int8": {
        "repo": "onnx-community/bge-reranker-v2-m3-ONNX",
        "revision": "6f5ff65298512715a1e669753bc754d2bc8f367b",
        "files": {
            "config.json": "122e922dcfed6503c8721e6fe1daf090340c3d95ca7f3aa3a72730b321a51cfd",
            "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
            "tokenizer.json": "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
            "tokenizer_config.json": "b87c8703482b0300d3da30e201519aa641f6a450f5eb5bf1e624afbf70c74d80",
            "onnx/model_int8.onnx": "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
        },
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_path(repo: str, revision: str, cache_dir: str) -> Path:
    """Path of one revision inside the Hugging Face cache layout used by fastembed."""
    return Path(cache_dir) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def verify_model(model_name: str | None = None, cache_dir: str | None = None) -> Path:
    """Return the verified snapshot directory, or raise ModelIntegrityError."""
    model_name = settings.fastembed_model if model_name is None else model_name
    cache_dir = settings.models_dir if cache_dir is None else cache_dir
    spec = PINNED_MODELS.get(model_name)
    if spec is None:
        raise ModelIntegrityError(f"Model '{model_name}' has no pinned SHA-256 entries; refusing to load it.")

    snapshot = snapshot_path(spec["repo"], spec["revision"], cache_dir)
    if not snapshot.is_dir():
        raise ModelIntegrityError(
            f"Model '{model_name}' is not cached in {cache_dir}. Run 'make models' once on a connected machine."
        )

    for filename, expected in spec["files"].items():
        path = snapshot / filename
        if not path.is_file():
            raise ModelIntegrityError(f"Missing model file: {path}. Run 'make models' again.")
        actual = sha256_file(path)
        if actual != expected:
            raise ModelIntegrityError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}. "
                f"Delete {cache_dir} and run 'make models' again."
            )
    return snapshot
