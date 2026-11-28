#!/usr/bin/env python3
"""Add the invented small business (Larkfield Cycle Works, the evaluation corpus) to the knowledge base, or remove it.

The files go into `everyone/demo/` and `admins/demo/`, so every citation shows they are invented. They are added only
beside the shipped help files: an invented price list or policy next to a real one could be quoted as real. Removal
deletes only files that still match what was added, which is
recorded beside them, so an update to the corpus in between does not strand the old copies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from rag_lab.config import ROOT, settings
from rag_lab.ingestion.ingest import _print_result, authenticate_admin
from rag_lab.storage.workspace_manager import sync_knowledge_base

SOURCE = ROOT / "eval" / "business" / "corpus"
FOLDER = "demo"
# What was added, by content. A dot file: never indexed.
RECORD = ".demo.json"
# What a fresh clone has in knowledge_base/: documents about this system, harmless beside the demo.
HELP_FILES = ("everyone/overview.md", "everyone/asking-questions.md", "everyone/adding-documents.md",
              "everyone/privacy-and-security.md", "admins/operations.md")


class DemoError(RuntimeError):
    """The demo cannot be added without risking your documents."""


def _demo_files() -> list[tuple[Path, Path]]:
    """(source file, its place in the knowledge base). The top folder stays first: it alone sets who may read."""
    root = Path(settings.knowledge_base_dir)
    pairs = []
    for source in sorted(SOURCE.rglob("*")):
        if source.is_file() and not source.name.startswith("."):
            top, *rest = source.relative_to(SOURCE).parts
            pairs.append((source, root.joinpath(top, FOLDER, *rest)))
    return pairs


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recorded() -> dict[str, str]:
    """Knowledge-base path -> content hash of each file added. Only places inside a demo folder are believed."""
    try:
        entries = json.loads((Path(settings.knowledge_base_dir) / RECORD).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    found = {}
    for name, digest in entries.items():
        parts = Path(name).parts
        if len(parts) > 2 and parts[1] == FOLDER and ".." not in parts and not Path(name).is_absolute():
            found[name] = str(digest)
    return found


def _untouched(path: Path, recorded: str | None, source: Path | None) -> bool:
    """Still what was added: by the record, or the same as the corpus has it now."""
    if not path.is_file():
        return False
    digest = _digest(path)
    return digest == recorded or (source is not None and source.is_file() and digest == _digest(source))


def add() -> int:
    """Copy the demo documents in and return how many there are. Nothing is written when anything stands in the way."""
    root = Path(settings.knowledge_base_dir)
    pairs = _demo_files()
    if not pairs:
        raise DemoError(f"no demo documents in {SOURCE}")
    recorded = _recorded()
    targets = {target for _, target in pairs}
    # Copies of files an update has since dropped from the corpus.
    stale = [root / name for name, digest in recorded.items()
             if root / name not in targets and _untouched(root / name, digest, None)]
    expected = targets | set(stale) | {root / name for name in HELP_FILES}
    own = [p for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith(".") and p not in expected]
    if own:
        raise DemoError(f"the knowledge base holds your own files ({own[0].relative_to(root)}"
                        f"{f' and {len(own) - 1} more' if len(own) > 1 else ''}); invented documents are not mixed with them")
    changed = [t for s, t in pairs if t.exists() and not _untouched(t, recorded.get(t.relative_to(root).as_posix()), s)]
    if changed:
        raise DemoError(f"{changed[0].relative_to(root)} was changed after it was added; move it away first")
    for path in stale:
        path.unlink()
    for source, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)  # keeps the file date, which is shown beside each quote
    entries = {target.relative_to(root).as_posix(): _digest(target) for _, target in pairs}
    (root / RECORD).write_text(json.dumps(entries, indent=1, sort_keys=True), encoding="utf-8")
    return len(pairs)


def remove() -> tuple[int, list[str]]:
    """Delete the demo documents that are unchanged. Returns how many, and what is left in the demo folders."""
    root = Path(settings.knowledge_base_dir)
    recorded = _recorded()
    sources = {target.relative_to(root).as_posix(): source for source, target in _demo_files()}
    removed = 0
    for name in sorted({*recorded, *sources}):
        if _untouched(root / name, recorded.get(name), sources.get(name)):
            (root / name).unlink()
            removed += 1
    kept: list[str] = []
    for folder in sorted(root.glob(f"*/{FOLDER}")):
        left = [p for p in sorted(folder.rglob("*")) if p.is_file() and not p.name.startswith(".")]
        kept += [p.relative_to(root).as_posix() for p in left]
        # Deepest first, so that emptied folders go too; a folder that still holds your files stays.
        for directory in [*sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True), folder]:
            if not any(not p.name.startswith(".") for p in directory.iterdir()):
                shutil.rmtree(directory)
    if not kept:
        (root / RECORD).unlink(missing_ok=True)
    return removed, kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add or remove the invented small business demo")
    parser.add_argument("action", choices=["add", "remove"])
    parser.add_argument("--as", dest="admin", required=True, metavar="ACCOUNT",
                        help="Administrator account (prompts for its password); the knowledge base is re-indexed")
    args = parser.parse_args(argv)
    actor = authenticate_admin(args.admin)

    if args.action == "add":
        try:
            count = add()
        except DemoError as exc:
            print(f"Demo not added: {exc}.")
            return 1
        print(f"Added {count} demo documents under everyone/demo/ and admins/demo/. Remove them with 'make demo-remove'.")
    else:
        removed, kept = remove()
        print(f"Removed {removed} demo document(s).")
        for name in kept:
            print(f"Kept (changed or added by you): {name}")
    result = sync_knowledge_base(actor=actor)
    _print_result(result)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
