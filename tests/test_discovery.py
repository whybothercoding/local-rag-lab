from pathlib import Path

import pytest

from rag_lab.ingestion.ingest import ingest_workspace
from conftest import indexed_chunks, publish_chunks
from rag_lab.config import settings
from rag_lab.retrieval.sparse_search import search_sparse_chunks
from rag_lab.storage.vector_store import get_vector_store
from rag_lab.storage.workspace_manager import KNOWLEDGE_BASE, get_stats, sync_knowledge_base


@pytest.fixture
def storage(tmp_path: Path, monkeypatch) -> Path:
    kb = tmp_path / "knowledge_base"
    kb.mkdir()
    monkeypatch.setattr(settings, "knowledge_base_dir", str(kb))
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(tmp_path / "knowledge_base"))
    return kb


def test_ingest_ignores_symlinked_files(storage, tmp_path):
    ws_dir = storage / "everyone"
    ws_dir.mkdir()
    (ws_dir / "real.txt").write_text("Incident severity one requires paging within 10 minutes.")
    outside = tmp_path / "outside.txt"
    outside.write_text("Confidential payroll data.")
    (ws_dir / "link.txt").symlink_to(outside)

    result = ingest_workspace("ops", str(storage))
    assert result.ok
    assert result.indexed_files == ["everyone/real.txt"]


def test_manifest_invalidates_when_embedding_model_changes(storage, monkeypatch):
    ws_dir = storage / "everyone"
    ws_dir.mkdir()
    (ws_dir / "a.txt").write_text("The deploy window is Tuesday evening.")

    assert ingest_workspace("ops", str(storage)).ok

    monkeypatch.setattr("rag_lab.ingestion.ingest.embedding_fingerprint", lambda: "fastembed:another-model")
    result = ingest_workspace("ops", str(storage))
    assert result.ok
    assert result.unchanged is False


def test_only_the_two_folders_are_indexed_and_the_folder_decides_who_reads(storage):
    (storage / "everyone" / "sales").mkdir(parents=True)
    (storage / "everyone" / "sales" / "returns.md").write_text("Returns are accepted within 30 days.")
    (storage / "admins").mkdir()
    (storage / "admins" / "salaries.md").write_text("The workshop lead earns 3100 euros.")
    for stray in ("loose.md", "Admins2/plan.md", "drafts/plan.md"):
        (storage / stray).parent.mkdir(exist_ok=True)
        (storage / stray).write_text("Nobody filed this anywhere.")

    result = sync_knowledge_base()
    assert result.ok and sorted(result.indexed_files) == ["admins/salaries.md", "everyone/sales/returns.md"]
    assert sum("put it under everyone/ or admins/" in s for s in result.skipped) == 3
    levels = {m["source"]: m["clearance"] for _, _, m in indexed_chunks(KNOWLEDGE_BASE).values()}
    assert levels == {"admins/salaries.md": "secret", "everyone/sales/returns.md": "public"}
    assert sync_knowledge_base().unchanged
    assert search_sparse_chunks(KNOWLEDGE_BASE, "workshop lead earns", allowed_clearances=["public"]) == []
    assert search_sparse_chunks(KNOWLEDGE_BASE, "workshop lead earns", allowed_clearances=["public", "secret"])


def test_a_link_from_everyone_into_admins_does_not_publish_it(storage):
    (storage / "admins").mkdir()
    (storage / "admins" / "salaries.md").write_text("The workshop lead earns 3100 euros.")
    (storage / "everyone").mkdir()
    (storage / "everyone" / "folder_link").symlink_to(storage / "admins", target_is_directory=True)
    (storage / "everyone" / "file_link.md").symlink_to(storage / "admins" / "salaries.md")

    assert sync_knowledge_base().indexed_files == ["admins/salaries.md"]
    assert {m["clearance"] for _, _, m in indexed_chunks(KNOWLEDGE_BASE).values()} == {"secret"}


@pytest.mark.parametrize("text", ["---\nclearance: secret\n---\nPay bands.", '---\n"Clearance": confidential\n---\nPay bands.',
                                  "# clearance: secret\nPay bands.", "[clearance]: internal\nPay bands.",
                                  "---\nclearance: [broken\n---\nPay bands."])
def test_a_file_with_an_old_clearance_tag_is_refused_not_published(storage, text):
    (storage / "everyone").mkdir()
    (storage / "everyone" / "pay.md").write_text(text)
    result = sync_knowledge_base()
    assert result.indexed_files == [] and any("old clearance mark" in s for s in result.skipped)


@pytest.mark.parametrize("marker", [".clearance", "everyone/.clearance", "everyone/hr/.clearance"])
def test_a_file_under_an_old_clearance_marker_is_refused(storage, marker):
    (storage / "everyone" / "hr").mkdir(parents=True)
    (storage / "everyone" / "hr" / "pay.md").write_text("Pay bands are reviewed in May.")
    (storage / marker).write_text("secret\n")
    result = sync_knowledge_base()
    assert result.indexed_files == [] and any("old clearance mark" in s for s in result.skipped)


def test_moving_a_file_between_the_folders_reindexes_it_and_removing_all_empties_the_index(storage):
    (storage / "everyone").mkdir()
    doc = storage / "everyone" / "runbook.md"
    doc.write_text("Rotate credentials every 14 days.")
    sync_knowledge_base()
    moved = doc.rename(storage / "admins" / "runbook.md")
    assert not sync_knowledge_base().unchanged
    assert {m["clearance"] for _, _, m in indexed_chunks(KNOWLEDGE_BASE).values()} == {"secret"}
    moved.unlink()
    # An unexpectedly empty folder keeps the index (an unmounted disk must not erase it); removing it takes --force.
    assert not sync_knowledge_base().ok
    assert sync_knowledge_base(force=True).cleared
    assert get_stats()["chunks"] == 0


def test_a_sync_removes_text_indexed_under_old_workspaces(storage):
    publish_chunks("local_rag_lab", ["c1"], ["old.md"], ["Left over from an earlier version."], ["public"])
    sync_knowledge_base()
    assert "local_rag_lab" not in get_vector_store().workspaces()


def test_oversized_and_empty_files_are_reported(storage, monkeypatch):
    monkeypatch.setattr(settings, "max_source_bytes", 100)
    (storage / "everyone").mkdir()
    (storage / "everyone" / "valid.md").write_text("Valid short operational runbook.")
    (storage / "everyone" / "empty.txt").write_text("   \n  ")
    (storage / "everyone" / "oversized.txt").write_text("X" * 250)

    result = sync_knowledge_base()
    assert result.indexed_files == ["everyone/valid.md"]
    assert any("everyone/empty.txt: no extractable text" in s for s in result.skipped)
    assert any("everyone/oversized.txt: larger than 100 bytes" in s for s in result.skipped)


def test_chunks_carry_their_file_and_heading_path():
    from rag_lab.ingestion.ingest import chunk_document

    doc = ("# Travel Policy\nIntro line.\n\n## Flights\n" + "Economy class is the default. " * 12 +
           "\n\n## Hotels\nHotel rates above 180 EUR need review.\n")
    chunks = chunk_document(doc, "hr/travel_rules.md", max_chars=120)
    assert chunks[0] == "# File: travel rules\n# Travel Policy\nIntro line."
    flights = [c for c in chunks if "Economy" in c]
    assert len(flights) > 1 and all(c.startswith("# File: travel rules\n# Travel Policy\n## Flights\n") for c in flights)
    assert chunks[-1] == "# File: travel rules\n# Travel Policy\n## Hotels\nHotel rates above 180 EUR need review."


def test_a_section_that_fits_is_one_chunk():
    from rag_lab.ingestion.ingest import chunk_document

    steps = "\n".join(f"{i}. Check item number {i} and record it in the log book." for i in range(1, 13))
    chunks = chunk_document(f"## Closing\n{steps}")
    assert len(chunks) == 1 and chunks[0].count("Check item") == 12


def test_a_long_list_or_table_is_split_between_items_without_repeating_any():
    from rag_lab.ingestion.ingest import chunk_document

    items = [f"{i}. Check item number {i} and record it in the log book before moving on." for i in range(1, 13)]
    rows = [f"Product: Item {i} | Price EUR: {i * 3}" for i in range(40)]
    for units in (items, rows):
        chunks = chunk_document("## Sheet Prices\n" + "\n".join(units), "list.xlsx", max_chars=300)
        assert len(chunks) > 1 and all(c.startswith("# File: list\n## Sheet Prices\n") for c in chunks)
        assert [line for c in chunks for line in c.splitlines()[2:]] == units, "every unit once, whole, in order"
        assert all(len(c) <= 300 for c in chunks)


def test_a_paragraph_longer_than_a_chunk_is_cut_between_sentences():
    from rag_lab.ingestion.ingest import chunk_document

    chunks = chunk_document("This sentence is here to fill the space. " * 10, max_chars=100)
    assert len(chunks) > 1 and all(c.endswith("space.") for c in chunks)


def test_a_new_chunker_version_re_indexes_unchanged_files(storage, monkeypatch):
    ws_dir = storage / "everyone"
    ws_dir.mkdir()
    (ws_dir / "a.md").write_text("# Ops\nThe deploy window is Tuesday evening.")
    assert ingest_workspace("ops", str(storage)).ok
    assert ingest_workspace("ops", str(storage)).unchanged is True
    monkeypatch.setattr("rag_lab.ingestion.ingest.CHUNKER_VERSION", "headings-next")
    assert ingest_workspace("ops", str(storage)).unchanged is False


def _pdf_workspace(storage, pages):
    from tests.test_file_parsers import make_pdf

    ws_dir = storage / "reports" / "everyone"
    ws_dir.mkdir(parents=True)
    make_pdf(ws_dir / "annual.pdf", pages)
    return ws_dir


def test_pdf_chunks_and_citations_carry_their_page(storage):
    from rag_lab.retrieval.citation import source_file
    from rag_lab.retrieval.sparse_search import search_sparse_chunks

    ws_dir = _pdf_workspace(storage, ["Overview of the year.", "The retention period is seven years.", "Appendix."])
    assert ingest_workspace("reports", str(ws_dir.parent)).ok

    hits = search_sparse_chunks("reports", "retention period", top_n=3, allowed_clearances=["public"])
    assert hits[0]["citation"].endswith("annual.pdf (p. 2)")
    assert source_file("annual.pdf (p. 2)") == "annual.pdf"  # the eval and the audit harvest still see the file

    metas = [m for _, _, m in indexed_chunks("reports").values()]
    assert sorted(m["page"] for m in metas) == [1, 2, 3]


def test_a_pdf_with_some_blank_pages_warns_and_a_fully_scanned_one_is_refused(storage, tmp_path):
    ws_dir = _pdf_workspace(storage, ["Text on page one.", "", "Text on page three."])
    result = ingest_workspace("reports", str(ws_dir.parent))
    assert result.ok
    assert any("annual.pdf: page(s) 2 have no text layer" in w for w in result.warnings)

    scanned = storage / "scans" / "everyone"
    scanned.mkdir(parents=True)
    from tests.test_file_parsers import make_pdf

    make_pdf(scanned / "scan.pdf", ["", "", ""])
    refused = ingest_workspace("scans", str(scanned.parent))
    assert not refused.ok


def test_a_sole_file_refused_for_an_old_mark_stops_being_served(storage):
    (storage / "everyone").mkdir()
    doc = storage / "everyone" / "pay.md"
    doc.write_text("Pay bands are reviewed in May.")
    assert sync_knowledge_base().ok and get_stats()["chunks"] > 0
    doc.write_text("# clearance: secret\nPay bands are reviewed in May.")
    result = sync_knowledge_base()
    assert result.cleared and any("old clearance mark" in s for s in result.skipped)
    assert get_stats()["chunks"] == 0


def test_a_changed_file_date_alone_reindexes_and_updates_the_date(storage):
    import os

    (storage / "everyone").mkdir()
    doc = storage / "everyone" / "rota.md"
    doc.write_text("The rota is posted on Fridays.")
    os.utime(doc, (1_500_000_000, 1_500_000_000))
    sync_knowledge_base()
    assert sync_knowledge_base().unchanged
    os.utime(doc, (1_700_000_000, 1_700_000_000))
    assert not sync_knowledge_base().unchanged
    assert {m["modified"] for _, _, m in indexed_chunks(KNOWLEDGE_BASE).values()} == {"2023-11-14"}


def test_hidden_folders_and_empty_text_files_are_not_indexed_and_say_why(storage):
    (storage / "everyone" / ".obsidian").mkdir(parents=True)
    (storage / "everyone" / ".obsidian" / "workspace.md").write_text("Editor state, not a document.")
    (storage / "everyone" / "blank.md").write_text("   \n")
    (storage / "everyone" / "guide.md").write_text("Visitors sign in at the front desk.")
    result = sync_knowledge_base()
    assert result.indexed_files == ["everyone/guide.md"]
    assert [s for s in result.skipped if "blank.md" in s] == ["everyone/blank.md: no extractable text"]
    assert not any(".obsidian" in s for s in result.skipped)


def test_a_very_long_heading_does_not_push_chunks_past_the_limit():
    from rag_lab.ingestion.ingest import chunk_document

    text = "# " + "Very long title " * 80 + "\n## " + "Another long one " * 40 + "\n" + "\n".join(f"- item {i} " + "word " * 20 for i in range(40))
    chunks = chunk_document(text, "policy.md", max_chars=1500)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1500 for chunk in chunks)
    assert all(chunk.startswith("# File: policy") for chunk in chunks)
