"""Every supported format: each word a reader sees comes through once, hidden or deleted wording never does, and a
file that cannot be read correctly is refused with a reason, not indexed wrong."""
import datetime
import zipfile
from pathlib import Path

import docx
import pytest
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches

from rag_lab.ingestion.ingest import chunk_document, ingest_workspace
from rag_lab.ingestion.parsers import SUPPORTED_EXTENSIONS, ParseError, extract_text_from_file, unsupported_reason
from rag_lab.pipeline import quotes

MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
VML = 'xmlns:v="urn:schemas-microsoft-com:vml"'


def _once(text: str, *tokens: str) -> None:
    assert {token: text.count(token) for token in tokens} == {token: 1 for token in tokens}, text


def _never(text: str, *tokens: str) -> None:
    assert [token for token in tokens if token in text] == [], text


def test_only_formats_that_are_read_properly_are_supported():
    assert SUPPORTED_EXTENSIONS == {".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".odt", ".md", ".markdown", ".txt",
                                    ".csv", ".tsv", ".html", ".htm"}
    for suffix in (".rtf", ".epub", ".xml", ".json", ".jsonl", ".rst", ".log", ".text"):
        assert "save it as" in unsupported_reason(suffix), suffix


# --- text encodings ---------------------------------------------------------------------------

@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
@pytest.mark.parametrize("suffix", [".txt", ".md", ".csv", ".html"])
def test_common_encodings_are_read_as_written(tmp_path, suffix, encoding):
    path = tmp_path / f"fee{suffix}"
    path.write_bytes("Café fee – £5".encode(encoding))
    assert extract_text_from_file(path) == "Café fee – £5"


def test_a_web_page_is_read_in_the_encoding_it_declares(tmp_path):
    path = tmp_path / "a.html"
    path.write_bytes('<meta charset="iso-8859-15"><p>Fee €5</p>'.encode("iso-8859-15"))
    assert extract_text_from_file(path) == "Fee €5"


@pytest.mark.parametrize("data", [b"a\x00b", b"\x81\x8d\x8f"])
def test_text_in_an_unknown_encoding_is_refused(tmp_path, data):
    path = tmp_path / "a.txt"
    path.write_bytes(data)
    with pytest.raises(ParseError, match="UTF-8"):
        extract_text_from_file(path)


def test_an_old_restriction_mark_behind_a_byte_order_mark_still_refuses_the_file(tmp_path):
    (tmp_path / "everyone").mkdir()
    (tmp_path / "everyone" / "pay.md").write_text("---\nclearance: secret\n---\nPay bands.\n", encoding="utf-8-sig")
    result = ingest_workspace("marks", str(tmp_path))
    assert any("old clearance mark" in note for note in result.skipped), result.skipped


@pytest.mark.parametrize("underline", ["---", "==="])
def test_an_old_restriction_line_that_markdown_would_turn_into_a_heading_still_refuses_the_file(tmp_path, underline):
    (tmp_path / "everyone").mkdir()
    (tmp_path / "everyone" / "pay.md").write_text(f"[clearance]: secret\n{underline}\nPay bands.\n", encoding="utf-8")
    result = ingest_workspace("marks", str(tmp_path))
    assert any("old clearance mark" in note for note in result.skipped), result.skipped


@pytest.mark.parametrize("before", [b"\n", b"\n\n", b" \n\t\n", b"\xef\xbb\xbf\n"])
def test_an_old_restriction_mark_below_blank_lines_still_refuses_a_markdown_file(tmp_path, before):
    (tmp_path / "everyone").mkdir()
    (tmp_path / "everyone" / "pay.md").write_bytes(before + b"---\nclearance: secret\n---\nPay bands.\n")
    result = ingest_workspace("marks", str(tmp_path))
    assert any("old clearance mark" in note for note in result.skipped), result.skipped


# --- Markdown ---------------------------------------------------------------------------------

def test_markdown_tables_headings_rules_and_code(tmp_path):
    path = tmp_path / "setup.md"
    path.write_text("Setup\n=====\n\n| Item | Price |\n|------|------:|\n| Brake | 35 |\n\n---\n\nParts\n-----\n\n"
                    "```sh\n# not a heading\nrun it\n```\n", encoding="utf-8")
    text = extract_text_from_file(path)
    assert text == "# Setup\n\nItem | Price\nItem: Brake | Price: 35\n\n## Parts\n\n    # not a heading\n    run it"
    chunks = chunk_document(text, "setup.md")
    code = next(c for c in chunks if "run it" in c)
    assert code.startswith("# File: setup\n# Setup\n## Parts")
    assert any("not a heading" in unit for unit in quotes.units(code)[1])


# --- Word -------------------------------------------------------------------------------------

def _word(tmp_path: Path) -> str:
    document = docx.Document()
    body = document.element.body

    def add(xml: str) -> None:
        body.insert(len(body) - 1, parse_xml(xml))

    run = "<w:r><w:t>{}</w:t></w:r>"
    add(f'<w:p {nsdecls("w")}>{run.format("KEPT ")}<w:ins w:id="1" w:author="a">{run.format("INSERTED ")}</w:ins>'
        '<w:del w:id="2" w:author="a"><w:r><w:delText>DELETED</w:delText></w:r></w:del>'
        '<w:r><w:rPr><w:vanish/></w:rPr><w:t>HIDDEN</w:t></w:r>'
        f'<w:fldSimple w:instr="x">{run.format("FIELD")}</w:fldSimple></w:p>')
    add(f'<w:sdt {nsdecls("w")}><w:sdtContent><w:p>{run.format("CONTROL")}</w:p></w:sdtContent></w:sdt>')
    box = f"<w:txbxContent><w:p>{run.format('BOXED')}</w:p></w:txbxContent>"
    # Word saves a text box twice: the drawing, and an older copy to fall back on.
    add(f'<w:p {nsdecls("w")} {MC} {VML}>{run.format("AROUND")}<w:r><mc:AlternateContent><mc:Choice Requires="wps">'
        f'<w:drawing>{box}</w:drawing></mc:Choice><mc:Fallback><w:pict><v:textbox>{box}</v:textbox></w:pict>'
        "</mc:Fallback></mc:AlternateContent></w:r></w:p>")
    add(f'<w:p {nsdecls("w")} {VML}><w:r><w:pict><v:textbox><w:txbxContent><w:p>{run.format("OLDBOX")}</w:p>'
        "</w:txbxContent></v:textbox></w:pict></w:r></w:p>")
    add(f'<w:p {nsdecls("w")}><w:pPr><w:pStyle w:val="TOC1"/></w:pPr>{run.format("CONTENTSLINE")}</w:p>')
    table = document.add_table(rows=3, cols=2)
    for row, values in enumerate((("Item", "Price"), ("Brake", ""), ("", "40"))):
        for column, value in enumerate(values):
            table.cell(row, column).text = value
    table.cell(1, 1).add_table(rows=1, cols=1).cell(0, 0).text = "NESTED"
    table.cell(1, 0).merge(table.cell(2, 0))
    path = tmp_path / "a.docx"
    document.save(str(path))
    return extract_text_from_file(path)


def test_word_text_comes_through_once_wherever_it_sits(tmp_path):
    text = _word(tmp_path)
    _once(text, "KEPT", "INSERTED", "FIELD", "CONTROL", "AROUND", "BOXED", "OLDBOX", "NESTED")
    _never(text, "DELETED", "HIDDEN", "CONTENTSLINE")
    assert "Item: Brake | Price: NESTED" in text
    assert "Item: Brake | Price: 40" in text, "a cell merged downwards still labels the row below"


def test_word_footnotes_are_read(tmp_path):
    document = docx.Document()
    document.add_paragraph("Holiday is 25 days.")
    path = tmp_path / "a.docx"
    document.save(str(path))
    notes = (f'<w:footnotes {nsdecls("w")}><w:footnote w:type="separator" w:id="0"><w:p><w:r><w:t>SEPARATOR</w:t></w:r></w:p>'
             '</w:footnote><w:footnote w:id="1"><w:p><w:r><w:t>Full-time staff only.</w:t></w:r></w:p></w:footnote></w:footnotes>')
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part

    document = docx.Document(str(path))
    part = Part(PackURI("/word/footnotes.xml"),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml", notes.encode(), document.part.package)
    document.part.relate_to(part, RELATIONSHIP_TYPE.FOOTNOTES)
    document.save(str(path))
    text = extract_text_from_file(path)
    assert text == "Holiday is 25 days.\n\n# Footnotes\n\nFull-time staff only."


# --- spreadsheets and tables ------------------------------------------------------------------

def test_excel_shows_values_as_the_reader_sees_them(tmp_path):
    book = Workbook()
    sheet = book.active
    sheet.title = "Fees"
    sheet.append(["Fee schedule"])
    sheet.append(["Service", "Rate", "From", "Price", "Secret column"])
    sheet.append(["Late", 0.025, datetime.date(2026, 1, 1), 0.1 + 0.2, "HIDDENCOL"])
    sheet.append(["HIDDENROW", 1, None, 1])
    sheet["B3"].number_format = "0.0%"
    sheet.row_dimensions[4].hidden = True
    sheet.column_dimensions["E"].hidden = True
    other = book.create_sheet("Old")
    other.append(["HIDDENSHEET"])
    other.sheet_state = "hidden"
    path = tmp_path / "a.xlsx"
    book.save(str(path))
    assert extract_text_from_file(path) == (
        "## Sheet Fees\nFee schedule\nService | Rate | From | Price\n"
        "Service: Late | Rate: 2.5% | From: 2026-01-01 | Price: 0.3")


def test_excel_formulas_with_no_saved_result_refuse_the_file(tmp_path):
    book = Workbook()
    book.active.append(["Total", "=1+1"])
    path = tmp_path / "a.xlsx"
    book.save(str(path))
    with pytest.raises(ParseError, match="open and save it in Excel"):
        extract_text_from_file(path)


@pytest.mark.parametrize("content", ["Name;Days\nAnn;25\n", "Name|Days\nAnn|25\n", "sep=;\nName;Days\nAnn;25\n",
                                     "Name\tDays\nAnn\t25\n"])
def test_csv_finds_its_separator(tmp_path, content):
    path = tmp_path / "a.csv"
    path.write_text(content, encoding="utf-8")
    assert extract_text_from_file(path) == "Name | Days\nName: Ann | Days: 25"


def test_a_table_with_a_blank_corner_keeps_its_column_labels(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text(",Price\nBrake,35\n", encoding="utf-8")
    assert extract_text_from_file(path) == "Price\nBrake | Price: 35"


# --- PowerPoint -------------------------------------------------------------------------------

def test_powerpoint_reads_groups_and_leaves_out_notes_and_hidden_slides(tmp_path):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Closing"
    inner = slide.shapes.add_group_shape().shapes.add_group_shape()
    inner.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text_frame.text = "GROUPED"
    slide.notes_slide.notes_text_frame.text = "SPEAKERNOTE"
    hidden = deck.slides.add_slide(deck.slide_layouts[5])
    hidden.shapes.title.text = "HIDDENSLIDE"
    hidden._element.set("show", "0")
    path = tmp_path / "a.pptx"
    deck.save(str(path))
    text = extract_text_from_file(path)
    _once(text, "Closing", "GROUPED")
    _never(text, "SPEAKERNOTE", "HIDDENSLIDE")


def test_powerpoint_reads_smartart_text(tmp_path):
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI
    from pptx.oxml import parse_xml as pptx_xml

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    data = ('<dgm:dataModel xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><dgm:ptLst>'
            '<dgm:pt modelId="1"><dgm:t><a:p><a:r><a:t>DIAGRAMSTEP</a:t></a:r></a:p></dgm:t></dgm:pt>'
            "</dgm:ptLst></dgm:dataModel>").encode()
    part = Part(PackURI("/ppt/diagrams/data1.xml"),
                "application/vnd.openxmlformats-officedocument.drawingml.diagramData+xml", slide.part.package, data)
    rid = slide.part.relate_to(part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData")
    slide.shapes._spTree.append(pptx_xml(
        '<p:graphicFrame xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram">'
        '<p:nvGraphicFramePr><p:cNvPr id="9" name="d"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>'
        '<p:xfrm><a:off x="0" y="0"/><a:ext cx="1" cy="1"/></p:xfrm>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/diagram">'
        f'<dgm:relIds r:dm="{rid}"/></a:graphicData></a:graphic></p:graphicFrame>'))
    path = tmp_path / "a.pptx"
    deck.save(str(path))
    assert extract_text_from_file(path) == "## Slide 1\n- DIAGRAMSTEP"


# --- ODT, web pages, PDF ----------------------------------------------------------------------

def test_odt_boxes_notes_repeated_cells_and_contents(tmp_path):
    names = ("office", "text", "table", "draw")
    spaces = " ".join(f'xmlns:{n}="urn:oasis:names:tc:opendocument:xmlns:{"drawing" if n == "draw" else n}:1.0"' for n in names)
    cell = "<table:table-cell{}><text:p>{}</text:p></table:table-cell>"
    body = ("<text:table-of-content><text:index-body><text:p>CONTENTSLINE</text:p></text:index-body></text:table-of-content>"
            "<table:table><table:table-row>" + cell.format("", "Team") + cell.format(' table:number-columns-repeated="2"', "Lead")
            + '<table:table-cell table:number-columns-repeated="1000"/></table:table-row></table:table>'
            "<text:p>Before<draw:frame><draw:text-box><text:p>BOXED</text:p></draw:text-box></draw:frame> after"
            "<text:note><text:note-citation>7</text:note-citation><text:note-body><text:p>FOOTNOTE</text:p></text:note-body>"
            "</text:note>.</text:p>")
    path = tmp_path / "a.odt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", f"<office:document-content {spaces}><office:body><office:text>{body}"
                                        "</office:text></office:body></office:document-content>")
    assert extract_text_from_file(path) == "Team | Lead | Lead\n\nBefore after.\n\nBOXED\n\nFOOTNOTE"


def test_web_pages_leave_out_templates_and_drawings_and_keep_collapsed_text(tmp_path):
    path = tmp_path / "a.html"
    path.write_text("<template><p>TEMPLATE</p></template><svg><title>ICON</title></svg>"
                    "<details><summary>Refunds</summary><div style='display:none'>COLLAPSED</div></details>", encoding="utf-8")
    text = extract_text_from_file(path)
    _once(text, "Refunds", "COLLAPSED")
    _never(text, "TEMPLATE", "ICON")


def test_a_running_header_and_page_numbers_are_kept_once():
    from rag_lab.ingestion.parsers import _drop_running_lines

    pages = [f"Larkfield Handbook\nRule number {n} applies.\nFee: {n}0\nPage {n} of 4" for n in range(1, 5)]
    kept = _drop_running_lines(pages)
    assert kept[0] == pages[0]
    assert kept[2] == "Rule number 3 applies.\nFee: 30"


def _units(tmp_path: Path, name: str, content: str) -> list[str]:
    """What a reader can actually be quoted: the units of the chunks, not the extracted text."""
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return [unit for chunk in chunk_document(extract_text_from_file(path), name) for unit in quotes.units(chunk)[1]]


@pytest.mark.parametrize("data", [b"caf\xc3\xa9 and \xe9", b'<meta charset="utf-8"><p>caf\xe9</p>'])
def test_a_file_that_mixes_encodings_is_refused_not_garbled(tmp_path, data):
    path = tmp_path / ("a.html" if data.startswith(b"<") else "a.txt")
    path.write_bytes(data)
    with pytest.raises(ParseError, match="UTF-8"):
        extract_text_from_file(path)


@pytest.mark.parametrize("name, content", [
    ("a.html", "<p># of staff: 12</p><p>Next.</p>"),
    ("a.csv", "# of staff: 12\n\nNext.\n"),
])
def test_body_text_that_starts_with_a_hash_can_still_be_quoted(tmp_path, name, content):
    assert any("# of staff: 12" in unit for unit in _units(tmp_path, name, content))


def test_an_old_restriction_mark_in_a_word_file_is_still_refused(tmp_path):
    (tmp_path / "everyone").mkdir()
    document = docx.Document()
    document.add_paragraph("# clearance: secret")
    document.add_paragraph("Pay bands.")
    document.save(str(tmp_path / "everyone" / "pay.docx"))
    result = ingest_workspace("marks2", str(tmp_path))
    assert any("old clearance mark" in note for note in result.skipped), result.skipped


@pytest.mark.parametrize("name, content", [
    ("a.csv", "Item\nGloves\nBoots\n"),
    ("a.html", "<table><tr><td>Item</td></tr><tr><td>Gloves</td></tr><tr><td>Boots</td></tr></table>"),
    ("a.md", "| Item |\n|---|\n| Gloves |\n| Boots |\n"),
])
def test_each_row_of_a_one_column_table_is_quoted_on_its_own(tmp_path, name, content):
    assert _units(tmp_path, name, content) == ["Item", "Item: Gloves", "Item: Boots"]


def test_a_figure_near_a_page_number_is_not_taken_for_one():
    from rag_lab.ingestion.parsers import _drop_running_lines

    pages = [f"Handbook\nRule {n}.\nFee\n{40 - n * 3}\nPage {n} of 4" for n in range(1, 5)]
    assert _drop_running_lines(pages)[2] == "Rule 3.\nFee\n31"
    numbered = [f"Rule {n}.\nMore {n}.\n{n + 6}" for n in range(1, 5)]
    assert _drop_running_lines(numbered)[2] == "Rule 3.\nMore 3.", "bare page numbers that step with the page still go"


# --- tables inside tables, tables left open, cells over several lines ----------------------------

def _page_text(tmp_path: Path, html: str) -> str:
    path = tmp_path / "a.html"
    path.write_text(html, encoding="utf-8")
    return extract_text_from_file(path)


def test_web_page_text_around_a_nested_table_comes_through_in_order(tmp_path):
    """A table holding a table is page layout: its cells stand apart and the inner table keeps its rows."""
    text = _page_text(tmp_path, "<table><tr><td>AAA<table><tr><td>BBB</td></tr></table>CCC</td><td>DDD</td></tr></table>"
                                "<p>AFTER</p>")
    assert text == "AAA\n\nBBB\n\nCCC\n\nDDD\n\nAFTER"


def test_a_table_inside_a_layout_table_keeps_its_labelled_rows(tmp_path):
    inner = "<table><tr><td>Item</td><td>Price</td></tr><tr><td>Brake</td><td>35</td></tr></table>"
    text = _page_text(tmp_path, f"<table><tr><td><h2>Fees</h2>{inner}</td></tr></table>")
    assert text == "Fees\n\nItem | Price\nItem: Brake | Price: 35"


@pytest.mark.parametrize("html", ["<table><tr><td>Refunds<td>14 days<p>AFTER</p>",
                                  "<table><tr><td>Refunds</td><td>14 days</td></tr></table",
                                  "<table><tr><td>Refunds<td><table><tr><td>14 days<p>AFTER</p>"])
def test_a_web_page_table_left_open_loses_nothing(tmp_path, html):
    text = _page_text(tmp_path, html)
    _once(text, "Refunds", "14 days")
    assert text.count("AFTER") == html.count("AFTER"), text


def test_web_page_text_between_cells_is_kept(tmp_path):
    _once(_page_text(tmp_path, "<table><tr><td>AAA</td>STRAY<td>BBB</td></tr></table>"), "AAA", "STRAY", "BBB")


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_a_csv_cell_over_several_lines_keeps_its_words_apart(tmp_path, ending):
    path = tmp_path / "a.csv"
    path.write_bytes(f'Item,Note{ending}"Opening\nhours","Bring receipt\nand ID"{ending}'.encode())
    assert extract_text_from_file(path) == "Item | Note\nItem: Opening hours | Note: Bring receipt and ID"


def test_odt_table_cells_are_read_once_and_nested_tables_stay_inside_them(tmp_path):
    names = ("office", "text", "table", "draw")
    spaces = " ".join(f'xmlns:{n}="urn:oasis:names:tc:opendocument:xmlns:{"drawing" if n == "draw" else n}:1.0"' for n in names)

    def cell(inner: str) -> str:
        return f"<table:table-cell>{inner}</table:table-cell>"

    def row(*cells: str) -> str:
        return f"<table:table-row>{''.join(map(cell, cells))}</table:table-row>"

    boxed = ("<text:p>CELLTEXT<office:annotation><text:p>COMMENT</text:p></office:annotation>"
             "<draw:frame><draw:text-box><text:p>BOXED</text:p></draw:text-box></draw:frame>"
             "<text:note><text:note-citation>1</text:note-citation><text:note-body><text:p>FOOTNOTE</text:p>"
             "</text:note-body></text:note></text:p>")
    nested = f"<table:table>{row('<text:p>INNERHEAD</text:p>')}{row('<text:p>INNERVALUE</text:p>')}</table:table>"
    body = (f"<table:table><table:table-header-rows>{row('<text:p>Left</text:p>', '<text:p>Right</text:p>')}"
            f"</table:table-header-rows><table:table-row-group>{row(boxed, nested)}</table:table-row-group></table:table>")
    path = tmp_path / "a.odt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", f"<office:document-content {spaces}><office:body><office:text>{body}"
                                        "</office:text></office:body></office:document-content>")
    text = extract_text_from_file(path)
    _once(text, "CELLTEXT", "BOXED", "FOOTNOTE", "INNERVALUE")
    assert text.count("INNERHEAD: INNERVALUE") == 1, text
    _never(text, "COMMENT")
    assert len(text.splitlines()) == 2, text
