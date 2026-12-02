#!/usr/bin/env python3
"""Parse a folder of source documents into one workspace index.

Vectors and keywords go into one SQLite index. Embeddings are computed
before either store is replaced, so a failed embedding call leaves the previous index in place.

Who may read a file is decided by its top folder: `everyone/` (all accounts) or `admins/` (administrators).
Anything elsewhere is not indexed, and an old clearance mark refuses the file.
"""
import argparse
import getpass
import hashlib
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import rag_lab.storage.workspace_manager as workspace_manager
from rag_lab.ingestion.conflicts import find_conflicts
from rag_lab.pipeline.text import split_prose
from rag_lab.security.access import DEFAULT_CLEARANCE, FOLDER_CLEARANCE, prompt_second_factor, require_admin, sign_in
from rag_lab.security.audit import record as audit_record
from rag_lab.config import settings
from rag_lab.security.context_sanitizer import PATTERNS_FINGERPRINT, scan_chunk
from rag_lab.retrieval.embedding_provider import (
    EmbeddingUnavailableError,
    embedding_fingerprint,
    get_embedding_model,
    stored_fingerprint,
)
from rag_lab.ingestion.parsers import (
    PDF_PAGE_BREAK,
    SUPPORTED_EXTENSIONS,
    _extract_plain,
    extract_text_from_file,
    unsupported_reason,
)
from rag_lab.storage.vector_store import get_vector_store
from rag_lab.storage.workspace_manager import ensure_base_dirs, sanitize_workspace_id

logger = logging.getLogger("ingest")

_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_HEADER_TAG = re.compile(r"\A(?:#\s*clearance:\s*|\[clearance\]:\s*)([a-zA-Z0-9_-]+)[ \t]*(?:\r?\n|\Z)", re.IGNORECASE)


@dataclass
class IngestResult:
    workspace_id: str
    documents: int = 0
    chunks: int = 0
    indexed_files: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    unchanged: bool = False
    cleared: bool = False
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    # Vectors taken over from the previous index (chunks whose text did not change) and chunks embedded afresh.
    reused: int = 0
    embedded: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None and (self.chunks > 0 or self.unchanged or self.cleared)


# Bump when chunk text changes for the same input, so unchanged files are still re-indexed.
# Bump when parser or chunker output changes: every workspace then re-indexes its unchanged files on the next sync.
# v2: DOCX in document order with headings, table rows labelled by column. v3: PDFs chunked per page.
# v9: Word's own list numbering and bullets kept; a blank line between paragraphs kept.
# v10: the same for PowerPoint, HTML and ODT; HTML and ODT headings and tables kept; text boxes stand apart.
# v11: every format read in full (tracked insertions, text boxes, footnotes, groups, encodings, Markdown tables).
# v12: nested and unclosed HTML tables, CSV cells over several lines, ODT cells read once, Markdown front matter below
# blank lines.
# v13: a Word table cell spanning columns no longer shifts the cells after it.
CHUNKER_VERSION = "sections-v14"
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


# A section longer than this is split, between units only. About 375 tokens: every candidate model reads 512.
CHUNK_CHARS = 1500
_HEADING_CHARS = 200
_LIST_ITEM = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,3}[.)])\s+")
_TABLE_ROW = re.compile(r"\S \| \S")


def _units(lines: list[str]) -> list[str]:
    """The pieces a section may be split between: list items (with their continuation lines), table rows, paragraphs.

    A paragraph that had a blank line before it keeps one (a leading empty line), so it is not read as the rest of
    the paragraph or list item above it."""
    units: list[list[str]] = []
    open_unit = blank = False
    for line in lines:
        if not line.strip():
            open_unit, blank = False, True
            continue
        row = bool(_TABLE_ROW.search(line))
        item = bool(_LIST_ITEM.match(line))
        if row or item or not open_unit:
            apart = blank and not row and not item
            units.append(["", line.rstrip()] if apart else [line.rstrip()])
        else:
            units[-1].append(line.rstrip())
        open_unit, blank = not row, False
    return ["\n".join(unit) for unit in units]


def _fitting(unit: str, budget: int) -> list[str]:
    """A unit that is itself too long is cut between sentences, and a sentence too long between words."""
    if len(unit) <= budget:
        return [unit]
    pieces: list[str] = []
    for sentence in split_prose(" ".join(unit.split())):
        words = sentence.split(" ")
        while len(" ".join(words)) > budget and len(words) > 1:
            cut = max(1, len(words) // 2)
            pieces.extend(_fitting(" ".join(words[:cut]), budget))
            words = words[cut:]
        pieces.append(" ".join(words))
    if unit.startswith("\n") and pieces:
        pieces[0] = f"\n{pieces[0]}"
    return pieces


def chunk_document(text: str, source: str = "", max_chars: int = CHUNK_CHARS) -> list[str]:
    """One chunk per section where it fits; a longer section is split between units, never inside one, without overlap.

    Every chunk starts with the file it came from and the headings it sits under: a piece read on its own
    ("Service: Brake bleed | Price EUR: 35") must still say what it belongs to.
    """
    sections: list[tuple[list[str], list[str]]] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        if any(line.strip() for line in body):
            sections.append(([f"{'#' * level} {title}" for level, title in path], list(body)))
        body.clear()

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = [(lvl, title) for lvl, title in path if lvl < level] + [(level, match.group(2))]
        else:
            body.append(line)
    flush()

    name = " ".join(re.split(r"[_\-\s]+", Path(source).stem)).strip()
    chunks: list[str] = []
    for headings, lines in sections:
        header = "\n".join(([f"# File: {name}"] if name else []) + headings)
        # A very long title must not push every chunk past the limit: a heading line keeps its first 200 characters.
        header = "\n".join(line if len(line) <= _HEADING_CHARS else line[:_HEADING_CHARS - 1] + "…"
                           for line in header.split("\n"))
        budget = max(max_chars - len(header) - 1, max_chars // 2)
        piece: list[str] = []

        def close() -> None:
            body = "\n".join(piece).lstrip("\n")
            chunks.append(f"{header}\n{body}" if header else body)

        for unit in (part for unit in _units(lines) for part in _fitting(unit, budget)):
            if piece and len("\n".join([*piece, unit])) > budget:
                close()
                piece = []
            piece.append(unit)
        if piece:
            close()
    return chunks


def _reusable_vectors(ws_id: str, fingerprint: str, manifest: dict | None, force: bool) -> dict[str, list[float]]:
    """Vectors of the live index by exact chunk text, for chunks that need not be embedded again.

    A vector depends only on the model and on the text it embedded (prefix included), so an unchanged chunk keeps
    its vector however the rest of the workspace changed. Reuse is limited to the same workspace and to an index
    built by the same model fingerprint with the same passage prefix; an older manifest that did not record the
    prefix is not trusted, and neither is an index that cannot be read in full. FORCE=1 recomputes everything.
    """
    if force or manifest is None:
        return {}
    if manifest.get("embedding") != fingerprint or manifest.get("passage_prefix") != settings.embedding_passage_prefix:
        return {}
    try:
        store = get_vector_store()
        if stored_fingerprint(store.collection_metadata(ws_id), manifest) != fingerprint:
            return {}
        found: dict[str, list[float]] = {}
        for text, vector in store.read_vectors(ws_id):
            array = np.asarray(vector, dtype=np.float64)
            if text and array.ndim == 1 and array.size and bool(np.isfinite(array).all()):
                found.setdefault(text, array.tolist())
        return found
    except Exception:
        logger.debug("Could not read the previous vectors of %s; embedding everything", ws_id, exc_info=True)
        return {}


def _load_manifest(ws_id: str) -> dict | None:
    """What the live index recorded about its sources and settings, or None."""
    try:
        return get_vector_store().manifest(ws_id)
    except Exception:
        logger.warning("Could not read the manifest of %s; indexing as new", ws_id, exc_info=True)
        return None


def _clear_index(ws_id: str) -> None:
    """Remove everything the index holds about a workspace."""
    get_vector_store().delete(ws_id)


def _is_indexed(ws_id: str) -> bool:
    return get_vector_store().exists(ws_id)


def _folder_clearance(relative: Path) -> str:
    """Who may read a file is decided by its top folder and by nothing else."""
    top = relative.parts[0] if len(relative.parts) > 1 else ""
    if top not in FOLDER_CLEARANCE:
        raise ValueError(f"not indexed: put it under {' or '.join(f'{name}/' for name in FOLDER_CLEARANCE)}")
    return FOLDER_CLEARANCE[top]


def _refuse_old_tags(file_path: Path, root: Path, text: str) -> None:
    """Earlier versions marked access inside files and with `.clearance` markers. Such a mark is refused, not
    ignored: a file once marked restricted must not become readable by everyone."""
    text = text.lstrip()
    front = _FRONT_MATTER.match(text)
    tagged = _HEADER_TAG.match(text) or (front and re.search(r"(?im)^\s*[\"']?clearance[\"']?\s*:", front.group(1)))
    marked = any((folder / ".clearance").exists() for folder in file_path.parents if folder.is_relative_to(root))
    if tagged or marked:
        raise ValueError("carries an old clearance mark: move it to admins/ if restricted, then remove the mark")


# Extracted text by file identity, so that a long-running process parses only the files that changed.
_PARSED: dict[tuple[str, int, int, int, int], str] = {}


def _extract(file_path: Path) -> str:
    info = file_path.stat()
    key = (str(file_path), info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    if key not in _PARSED:
        text = extract_text_from_file(file_path)  # a failure is not remembered: it is tried again next time
        for stale in [k for k in _PARSED if k[0] == key[0]]:
            del _PARSED[stale]
        _PARSED[key] = text
    return _PARSED[key]


def _collect_documents(source_path: Path) -> tuple[list[dict], list[str]]:
    raw_docs: list[dict] = []
    skipped: list[str] = []
    files = sorted(
        path
        for path in source_path.rglob("*")
        if path.is_file() and not path.is_symlink()
        and not any(part.startswith(".") for part in path.relative_to(source_path).parts)  # .git/, .obsidian/ ...
    )
    for file_path in files:
        relative = str(file_path.relative_to(source_path))
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            skipped.append(f"{relative}: {unsupported_reason(ext)}")
            continue
        try:
            st = file_path.stat()
            if st.st_size > settings.max_source_bytes:
                skipped.append(f"{relative}: larger than {settings.max_source_bytes} bytes")
                continue
            clearance = _folder_clearance(file_path.relative_to(source_path))
            raw_content = _extract(file_path)
            if not raw_content.replace(PDF_PAGE_BREAK, "").strip():
                hint = " (a scanned PDF has no text layer)" if ext == ".pdf" else ""
                skipped.append(f"{relative}: no extractable text{hint}")
                continue
            modified = datetime.fromtimestamp(st.st_mtime, UTC).date().isoformat()
            _refuse_old_tags(file_path, source_path, raw_content)
            if ext in (".md", ".markdown"):
                # The conversion can rewrite the line that holds a mark, so the file is also checked as written.
                _refuse_old_tags(file_path, source_path, _extract_plain(file_path))
        except Exception as exc:
            skipped.append(f"{relative}: {exc}")
            continue
        raw_docs.append({
            "content": raw_content,
            "clearance": clearance,
            "source": relative,
            "modified": modified,
            # Hashed with the clearance, so moving a file between the folders re-indexes it, and with the date shown
            # beside quotes, so a changed file date does too.
            "doc_hash": hashlib.sha256(f"{clearance}\0{modified}\0{raw_content}".encode("utf-8")).hexdigest(),
        })
    return raw_docs, skipped


_SENTENCE_END = (".", "!", "?", ":")


def _stitch_pages(pages: list[str]) -> set[int]:
    """Move the rest of a sentence that runs over a page break back to the page it began on.

    Only when it plainly runs over: the page ends without closing punctuation and the next one starts in lower case.
    Changes `pages` in place and returns the numbers of the pages that now hold text from the following page.
    """
    crossed: set[int] = set()
    for i in range(len(pages) - 1):
        before, after = pages[i].rstrip(), pages[i + 1].lstrip()
        if not before or before.endswith(_SENTENCE_END) or not after[:1].islower():
            continue
        end = re.search(r"[.!?](?=\s|$)", after)
        cut = end.end() if end else len(after)
        pages[i], pages[i + 1] = f"{before} {after[:cut]}", after[cut:].lstrip()
        crossed.add(i + 1)
    return crossed


def _chunks_with_pages(source: str, content: str, max_chars: int = CHUNK_CHARS) -> tuple[list[tuple[str, int | str | None]], list[int]]:
    """Chunks with the page each came from (PDFs only), plus the pages that had no text.

    A PDF is chunked page by page so a citation names an exact page. A sentence that runs across a page break is
    kept whole in the first page's last chunk, which is cited with both pages. Other formats have no pages.
    """
    if not source.lower().endswith(".pdf"):
        return [(chunk, None) for chunk in chunk_document(content, source, max_chars)], []
    pages = content.split(PDF_PAGE_BREAK)
    blank = [number for number, page in enumerate(pages, 1) if not page.strip()]
    crossed = _stitch_pages(pages)
    pieces: list[tuple[str, int | str | None]] = []
    for number, page in enumerate(pages, 1):
        chunks = chunk_document(page, source, max_chars) if page.strip() else []
        for position, chunk in enumerate(chunks, 1):
            both = number in crossed and position == len(chunks)
            pieces.append((chunk, f"{number}-{number + 1}" if both else number))
    return pieces, blank


def ingest_workspace(
    workspace_id: str,
    source_dir: str,
    chunk_size: int = CHUNK_CHARS,
    force: bool = False,
    actor: str = "system",
) -> IngestResult:
    """Index every supported file under source_dir into one workspace.

    Re-running replaces that workspace's part of the index in one transaction.
    Other workspaces are left untouched.
    """
    ws_id = sanitize_workspace_id(workspace_id)
    result = IngestResult(workspace_id=ws_id)
    if not ws_id:
        result.error = "Invalid workspace name."
        return result

    ensure_base_dirs()
    source_path = Path(source_dir)
    if not source_path.is_dir():
        result.error = f"Directory not found: {source_dir}"
        return result

    # The model that will embed this sync. A misconfigured provider is reported, never raised to the caller.
    try:
        fingerprint = embedding_fingerprint()
    except EmbeddingUnavailableError as exc:
        result.error = str(exc)
        return result

    raw_docs, skipped = _collect_documents(source_path)

    result.skipped = skipped
    if not raw_docs:
        if _is_indexed(ws_id):
            # A file refused for an old clearance mark must stop being served, as it does when other files remain.
            refused = any("carries an old clearance mark" in line for line in skipped)
            if not force and not refused:
                result.error = (
                    f"No supported documents found in {source_dir}, but '{ws_id}' is still indexed. "
                    "If every document was removed on purpose, re-run with --force (make sync FORCE=1) to purge the index."
                )
                return result
            try:
                _clear_index(ws_id)
            except Exception as exc:
                logger.exception("Could not purge index for %s", ws_id)
                result.error = f"Could not purge the index: {exc}"
                return result
            audit_record("index_cleared", workspace_id=ws_id, session_id="", data={"actor": actor})
            result.cleared = True
            return result
        result.error = f"No supported documents with extractable text found in {source_dir}"
        return result

    file_hashes = {doc["source"]: doc["doc_hash"] for doc in raw_docs}

    # Content-Addressable idempotency check: bypass re-indexing if files match
    manifest = _load_manifest(ws_id)
    if not force and manifest is not None:
        if (
            manifest.get("files") == file_hashes
            and manifest.get("chunk_size") == chunk_size
            and manifest.get("embedding") == fingerprint
            and manifest.get("passage_prefix") == settings.embedding_passage_prefix
            and manifest.get("chunker") == CHUNKER_VERSION
            and manifest.get("patterns") == PATTERNS_FINGERPRINT
        ):
            try:
                if get_vector_store().exists(ws_id):
                    result.documents = len(raw_docs)
                    result.chunks = manifest.get("total_chunks", 0)
                    result.indexed_files = list(file_hashes.keys())
                    result.unchanged = True
                    # What was found when this index was built still holds.
                    result.warnings = manifest.get("warnings", [])
                    logger.info("Workspace '%s' unchanged; skipping redundant embedding.", ws_id)
                    return result
            except Exception:
                logger.debug("Could not confirm the existing index for %s; re-indexing", ws_id, exc_info=True)

    chunks: list[str] = []
    metadatas: list[dict] = []
    chunk_ids: list[str] = []
    for doc_idx, doc in enumerate(raw_docs):
        doc_hash_short = doc["doc_hash"][:12]
        doc_clearance = doc.get("clearance", DEFAULT_CLEARANCE)
        pieces, blank_pages = _chunks_with_pages(doc["source"], doc["content"], chunk_size)
        if blank_pages:
            result.warnings.append(
                f"{doc['source']}: page(s) {', '.join(map(str, blank_pages))} have no text layer (scanned?) "
                "and were not indexed; OCR them first if they matter"
            )
        for chunk_idx, (chunk_text, page) in enumerate(pieces):
            chunk_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:12]
            cid = f"{ws_id}_{doc_idx}_{chunk_idx}_{chunk_hash}"
            safe, reason = scan_chunk(chunk_text)
            if not safe:
                result.warnings.append(
                    f"{doc['source']}: chunk {chunk_idx} contains an injected-instruction pattern ({reason}); "
                    "it was not indexed"
                )
                continue  # never searchable, so it can never be quoted
            chunks.append(chunk_text)
            metadatas.append({
                "source": doc["source"],
                "modified": doc["modified"],
                **({"page": page} if page else {}),
                "workspace": ws_id,
                "clearance": doc_clearance,
                "id": cid,
                "chunk_hash": chunk_hash,
                "doc_hash": doc_hash_short,
            })
            chunk_ids.append(cid)

    conflicting: set[tuple[str, str]] = set()
    for position, sentence, other in find_conflicts(chunks, metadatas):
        metadatas[position].setdefault("conflicts", {})[sentence] = other
        conflicting.add(tuple(sorted((metadatas[position]["source"], other))))  # type: ignore[arg-type]
    for first, second in sorted(conflicting):
        result.warnings.append(f"{first} and {second} state different figures for the same rule: keep one current "
                               "copy; until then, answers quoting them wait for review")

    if not chunks:
        result.error = "Documents were read but produced no chunks."
        return result

    # Only chunks whose text is new are embedded; the rest keep the vector they already have (one call, fastembed
    # batches it internally: measured, other batch sizes, thread counts and worker processes were not faster).
    stored = _reusable_vectors(ws_id, fingerprint, manifest, force)
    to_embed = list(dict.fromkeys(text for text in chunks if text not in stored))
    try:
        fresh = get_embedding_model().embed_documents(to_embed) if to_embed else []
    except Exception as exc:
        logger.exception("Embedding failed for workspace %s", ws_id)
        result.error = (
            f"Embedding calculation failed: {exc}. "
            "The existing index was not changed."
        )
        return result

    if len(fresh) != len(to_embed):
        result.error = "Embedding service returned a different number of vectors than chunks."
        return result
    by_text = {**stored, **dict(zip(to_embed, fresh))}
    vectors = [by_text[text] for text in chunks]
    result.reused = sum(1 for text in chunks if text in stored)
    result.embedded = len(to_embed)

    manifest_data = {
        "workspace_id": ws_id,
        "files": file_hashes,
        "chunk_size": chunk_size,
        "embedding": fingerprint,
        "passage_prefix": settings.embedding_passage_prefix,
        "chunker": CHUNKER_VERSION,
        "patterns": PATTERNS_FINGERPRINT,
        "warnings": result.warnings,
        "total_chunks": len(chunks),
        "total_docs": len(raw_docs),
    }
    # Text, vectors, keywords, clearance and manifest are one transaction: a failure leaves the old index serving.
    try:
        get_vector_store().publish(ws_id, chunk_ids, chunks, metadatas, vectors, fingerprint, manifest_data)
    except Exception as exc:
        logger.exception("Index write failed for workspace %s", ws_id)
        result.error = f"Index write failed: {exc}. The existing index was not changed."
        return result

    result.documents = len(raw_docs)
    result.chunks = len(chunks)
    result.indexed_files = [doc["source"] for doc in raw_docs]
    audit_record(
        "index_workspace",
        workspace_id=ws_id,
        session_id="",
        data={"actor": actor, "documents": result.documents, "chunks": result.chunks},
    )
    logger.info("Indexed %s chunks from %s files into %s", result.chunks, result.documents, ws_id)
    return result


def authenticate_admin(account: str) -> str:
    """Sign an administrator in with their password. Indexing is an administrative action."""
    password = getpass.getpass(f"Password for admin account '{account}': ")
    result = sign_in(account, password, code_prompt=prompt_second_factor)
    if not result.ok:
        raise SystemExit(f"{result.describe()} Indexing refused.")
    try:
        require_admin(result.username)
    except PermissionError as exc:
        raise SystemExit(f"{exc} Indexing refused.") from exc
    return result.username


def _print_result(result: IngestResult) -> None:
    for note in result.skipped:
        print(f"Skipped {note}")
    for note in result.warnings:
        print(f"Warning: {note}")
    if result.error:
        print(f"Error: {result.error}")
        return
    if result.cleared:
        print(f"Workspace '{result.workspace_id}' had no documents left; its index was purged.")
        return
    if result.unchanged:
        print(
            f"Workspace '{result.workspace_id}' is already up-to-date: "
            f"{result.documents} file(s), {result.chunks} chunks (skipped re-embedding)."
        )
        return
    reuse = f" ({result.reused} stored vector(s) reused, {result.embedded} embedded)" if result.reused else ""
    print(
        f"Workspace '{result.workspace_id}' indexed successfully: "
        f"{result.documents} file(s), {result.chunks} chunks{reuse}."
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Index the knowledge base (everyone/ and admins/)")
    parser.add_argument("--force", action="store_true", help="Force re-indexing even if files are unchanged")
    parser.add_argument("--as", dest="admin", required=True, metavar="ACCOUNT",
                        help="Administrator account performing the indexing (prompts for its password)")
    args = parser.parse_args(argv)
    actor = authenticate_admin(args.admin)

    outcome = workspace_manager.sync_knowledge_base(force=args.force, actor=actor)
    _print_result(outcome)
    if not outcome.ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
