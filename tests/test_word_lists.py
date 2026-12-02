"""A procedure written with Word's own numbering is still a numbered list, and paragraphs stay apart."""
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from rag_lab.ingestion.ingest import chunk_document
from rag_lab.ingestion.parsers import extract_text_from_file
from rag_lab.pipeline import quotes

STEPS = ["Raise the alarm.", "Leave by the nearest exit.", "Report to the car park.", "Wait for the all clear."]
NUMBERED = [f"{n}. {step}" for n, step in enumerate(STEPS, 1)]


def _chunks(tmp_path: Path, document, max_chars: int = 1500) -> list[str]:
    path = tmp_path / "fire.docx"
    document.save(str(path))
    return chunk_document(extract_text_from_file(path), "fire.docx", max_chars)


def _number(paragraph, num_id: int, level: int = 0) -> None:
    """Numbering set on the paragraph itself, as Word's toolbar button does."""
    properties = paragraph._p.get_or_add_pPr()
    numbering = OxmlElement("w:numPr")
    for tag, value in (("w:ilvl", level), ("w:numId", num_id)):
        child = OxmlElement(tag)
        child.set(qn("w:val"), str(value))
        numbering.append(child)
    properties.append(numbering)


def _pick(monkeypatch, chunks: list[str], numbers: list[int]) -> list[str]:
    monkeypatch.setattr(quotes, "_chat", lambda system, user, _t=None: {"lines": numbers, "prompt_tokens": 1})
    return quotes.select_quotes("q", chunks).quotes


def test_style_numbering_quotes_the_whole_procedure(tmp_path, monkeypatch):
    document = docx.Document()
    document.add_heading("Fire drill", 1)
    for step in STEPS:
        document.add_paragraph(step, style="List Number")
    chunks = _chunks(tmp_path, document)
    assert "1. Raise the alarm.\n2. Leave by the nearest exit." in chunks[0]
    assert _pick(monkeypatch, chunks, [1, 2]) == NUMBERED


def test_numbering_set_on_the_paragraph_is_read_too(tmp_path, monkeypatch):
    document = docx.Document()
    document.add_heading("Fire drill", 1)
    for step in STEPS:
        _number(document.add_paragraph(step, style="List Paragraph"), 5)
    assert _pick(monkeypatch, _chunks(tmp_path, document), [1, 2]) == NUMBERED


def test_bullets_become_bullets_and_deeper_levels_are_indented(tmp_path):
    document = docx.Document()
    document.add_paragraph("Never charge overnight.", style="List Bullet")
    _number(document.add_paragraph("Open the valve.", style="List Paragraph"), 5)
    _number(document.add_paragraph("Turn it slowly.", style="List Paragraph"), 5, level=1)
    _number(document.add_paragraph("Close the valve.", style="List Paragraph"), 5)
    text = _chunks(tmp_path, document)[0]
    assert "- Never charge overnight." in text
    assert "1. Open the valve.\n  1. Turn it slowly.\n2. Close the valve." in text


def test_a_numbered_list_split_over_chunks_keeps_counting(tmp_path):
    document = docx.Document()
    document.add_heading("Fire drill", 1)
    for step in STEPS:
        document.add_paragraph(step, style="List Number")
    chunks = _chunks(tmp_path, document, max_chars=70)
    assert len(chunks) > 1 and "4. Wait for the all clear." in chunks[-1]


def test_paragraphs_without_full_stops_are_not_glued_together():
    chunk = chunk_document("# Perks\n\nFree parking for staff\n\nLunch vouchers on Fridays\n", "perks.md")[0]
    assert quotes.units(chunk)[1] == ["Free parking for staff", "Lunch vouchers on Fridays"]


def test_a_sentence_wrapped_over_lines_stays_one_unit_and_list_items_stay_together():
    chunk = chunk_document("# A\n\nThe keys stay with\nthe duty manager\n\n1. One.\n\n2. Two.\n", "a.md")[0]
    assert quotes.units(chunk)[1] == ["The keys stay with the duty manager", "1. One.", "2. Two."]
    assert "1. One.\n2. Two." in chunk


def test_blank_lines_count_towards_the_chunk_size():
    text = "# A\n\n" + "\n\n".join(f"Paragraph number {i}." for i in range(40))
    assert all(len(chunk) <= 120 for chunk in chunk_document(text, "a.md", max_chars=120))
