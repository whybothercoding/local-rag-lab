"""PowerPoint, HTML and ODT lists keep their markers, so a procedure written in them is not quoted in part."""
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches

from rag_lab.ingestion.ingest import chunk_document
from rag_lab.ingestion.parsers import extract_text_from_file
from rag_lab.pipeline import quotes

STEPS = ["Raise the alarm.", "Leave by the nearest exit.", "Report to the car park.", "Wait for the all clear."]
NUMBERED = [f"{n}. {step}" for n, step in enumerate(STEPS, 1)]


def _quoted(monkeypatch, path: Path, numbers: list[int]) -> list[str]:
    monkeypatch.setattr(quotes, "_chat", lambda system, user, _t=None: {"lines": numbers, "prompt_tokens": 1})
    return quotes.select_quotes("q", chunk_document(extract_text_from_file(path), path.name)).quotes


def _autonumber(paragraph, start: int | None = None) -> None:
    properties = paragraph._p.get_or_add_pPr()
    number = properties.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod"})
    if start:
        number.set("startAt", str(start))
    properties.append(number)


def test_powerpoint_numbering_quotes_the_whole_procedure(tmp_path, monkeypatch):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Fire drill"
    slide.placeholders[1].text = "\n".join(STEPS)
    for paragraph in slide.placeholders[1].text_frame.paragraphs:
        _autonumber(paragraph)
    path = tmp_path / "drill.pptx"
    deck.save(str(path))
    assert "1. Raise the alarm.\n2. Leave by the nearest exit." in extract_text_from_file(path)
    # Line 1 is the title, which is not part of the list.
    assert _quoted(monkeypatch, path, [2, 3]) == NUMBERED


def test_powerpoint_bullets_levels_and_plain_text_boxes(tmp_path):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Uniform"
    body = slide.placeholders[1].text_frame
    body.text = "Wear closed shoes\nSteel caps in the workshop"
    body.paragraphs[1].level = 1
    box = slide.shapes.add_textbox(Inches(1), Inches(5), Inches(4), Inches(1)).text_frame
    box.text = "Ask the manager\vabout sizes\nLockers are free"
    path = tmp_path / "uniform.pptx"
    deck.save(str(path))
    assert extract_text_from_file(path) == (
        "## Slide 1\nUniform\n\n- Wear closed shoes\n  - Steel caps in the workshop\n\n"
        "Ask the manager about sizes\n\nLockers are free")


def test_html_lists_headings_and_tables(tmp_path):
    path = tmp_path / "drill.html"
    path.write_text(
        "<html><body><h2>Fire drill</h2><p>Do <b>this</b>.\n<ol start=3><li>Raise the\n alarm.<li><p>Leave.</p><p>Stay out.</p>"
        "<ul><li>Use stairs.</ul></li><li value=9>Report.</ol>After<br>the drill."
        "<table><tr><th>Team</th><th>Lead</th></tr><tr><td>Ops<td>Ann</tr></table></body></html>", encoding="utf-8")
    assert extract_text_from_file(path) == (
        "## Fire drill\n\nDo this.\n\n3. Raise the alarm.\n4. Leave.\n\n  Stay out.\n\n  - Use stairs.\n9. Report.\n\n"
        "After the drill.\n\nTeam | Lead\nTeam: Ops | Lead: Ann")


def test_html_numbered_list_quotes_the_whole_procedure(tmp_path, monkeypatch):
    path = tmp_path / "drill.html"
    path.write_text("<ol>" + "".join(f"<li>{step}</li>" for step in STEPS) + "</ol>", encoding="utf-8")
    assert _quoted(monkeypatch, path, [1, 2]) == NUMBERED


_ODT = ('<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0">{styles}<office:body><office:text>{body}'
        "</office:text></office:body></office:document-content>")
_NUMBERED = ('<office:automatic-styles><text:list-style style:name="L1">'
             '<text:list-level-style-number text:level="1" style:num-format="1"/>'
             '<text:list-level-style-bullet text:level="2" text:bullet-char="o"/></text:list-style></office:automatic-styles>')


def _odt(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "drill.odt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", _ODT.format(styles=_NUMBERED, body=body))
    return path


def _item(text: str, inner: str = "") -> str:
    return f"<text:list-item><text:p>{text}</text:p>{inner}</text:list-item>"


def test_odt_lists_headings_and_inline_spans(tmp_path):
    nested = f"<text:list>{_item('Use stairs.')}</text:list>"
    body = ('<text:tracked-changes><text:p>Deleted wording.</text:p></text:tracked-changes>'
            '<text:h text:outline-level="2">Fire drill</text:h>'
            '<text:p>Do <text:span>this</text:span> now<text:s text:c="2"/>please.</text:p>'
            f'<text:list text:style-name="L1">{_item("Raise the alarm.")}{_item("Leave.", nested)}{_item("Report.")}</text:list>'
            f'<text:p>Break.</text:p><text:list text:style-name="L1" text:continue-numbering="true">{_item("Return.")}</text:list>')
    assert extract_text_from_file(_odt(tmp_path, body)) == (
        "## Fire drill\n\nDo this now please.\n\n1. Raise the alarm.\n2. Leave.\n  - Use stairs.\n3. Report.\n\n"
        "Break.\n\n4. Return.")


def test_odt_numbered_list_quotes_the_whole_procedure(tmp_path, monkeypatch):
    body = '<text:list text:style-name="L1">' + "".join(map(_item, STEPS)) + "</text:list>"
    assert _quoted(monkeypatch, _odt(tmp_path, body), [1, 2]) == NUMBERED
