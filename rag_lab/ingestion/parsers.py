"""Text extraction for source documents dropped into a workspace.

Each parser returns plain text: headings as `#` lines, list items with their markers, table rows labelled by column.
What a reader sees comes through once; deleted and hidden wording does not. A format is supported only while that
holds, and a file that cannot be read correctly is refused with a reason. Callers decide how to chunk and index it.
Binary office formats are imported lazily so a missing optional library
fails that file only when someone actually uploads one.
"""
import codecs
import csv
import datetime
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET


class ParseError(ValueError):
    """A document was refused or could not be read."""


PARSE_TIMEOUT_SEC = int(os.getenv("PARSE_TIMEOUT_SEC", "60"))
PARSER_MEMORY_LIMIT_BYTES = 1536 * 1024 * 1024
MAX_PDF_PAGES = 1000
PDF_PAGE_BREAK = "\f"
ZIP_SUFFIXES = frozenset({".docx", ".pptx", ".xlsx", ".xlsm", ".odt"})
# Formats whose whole "parser" is a decode: there is no structure to exploit, so no sandbox is needed. Each used
# to cost a Python start-up (about 43 ms) in a child process, which dominated re-syncs of unchanged workspaces.
# Markdown is parsed, so it is not one of them.
PLAIN_SUFFIXES = frozenset({".txt"})
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100
# A spreadsheet or ODT table cell may claim to repeat thousands of times, mostly as empty padding.
MAX_REPEATED_CELLS = 50
# A workbook is held whole in memory: 500,000 cells peaked at about 350 MB, 3,000,000 at 1.85 GB (macOS has no cap).
MAX_SHEET_CELLS = 500_000


def _join(blocks: list[tuple[bool, str]]) -> str:
    """(is a list item, text) blocks as text: items follow each other line by line, anything else stands apart."""
    out = ""
    for position, (item, text) in enumerate(blocks):
        if position:
            out += "\n" if item and blocks[position - 1][0] else "\n\n"
        out += text
    return out


def _body(text: str) -> str:
    """Body text that starts like a heading ("# of staff") is set one space in, or it would never be quotable."""
    return f" {text}" if re.match(r"#{1,6}\s", text) else text


def _count(counts: dict[int, int], level: int, start: int | None = None, first: int = 1) -> int:
    """The next number at one list level. Going back up a level starts the deeper ones again."""
    counts[level] = start if start is not None else counts[level] + 1 if level in counts else first
    for deeper in [k for k in counts if k > level]:
        del counts[deeper]
    return counts[level]


def _integer(value: str | None) -> int | None:
    return int(value) if value and value.isdigit() else None


class _HTMLText(HTMLParser):
    """Visible text as blocks: headings as `#` lines, list items with their markers, tables row by row. Script,
    style and noscript are skipped. End tags that HTML allows to be left out are implied."""

    _BLOCKS = frozenset({"address", "article", "aside", "blockquote", "body", "caption", "dd", "div", "dl", "dt",
                         "figure", "footer", "head", "header", "main", "nav", "p", "pre", "section", "title"})
    _HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
    _UNSEEN = frozenset({"script", "style", "noscript", "template", "svg"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[bool, str]] = []
        self._skip = 0
        self._text: list[str] = []
        self._marker = ""
        self._heading = 0
        self._lists: list[dict] = []
        self._tables: list[list[list[str]]] = []
        # One per open table: whether it holds another table, which makes it page layout and not a table of values.
        self._layout: list[bool] = []
        self._cell = False

    def _flush(self) -> None:
        text = " ".join("".join(self._text).split())
        if self._cell:
            return  # a cell is one piece, whatever it holds
        self._text.clear()
        if not text:
            return
        if self._heading:
            self.blocks.append((False, f"{'#' * self._heading} {text}"))
        elif self._marker:
            self.blocks.append((True, self._marker + text))
        else:
            # More text under a list item stays indented, so it is read as part of that item.
            inside = bool(self._lists) and self._lists[-1]["open"]
            self.blocks.append((False, "  " * len(self._lists) + text if inside else _body(text)))
        self._marker = ""

    def _end_cell(self) -> None:
        if self._cell:
            self._tables[-1][-1].append(" ".join("".join(self._text).split()))
            self._text.clear()
            self._cell = False

    def _emit_table(self) -> None:
        """What the innermost table holds so far. A layout table's cells stand apart, with no column labels."""
        rows = self._tables[-1]
        if self._layout[-1]:
            self.blocks += [(False, _body(cell)) for row in rows for cell in row if cell]
        elif lines := _table_lines(rows):
            self.blocks.append((False, "\n".join(lines)))
        rows.clear()

    def _end_table(self) -> None:
        self._end_cell()
        self._flush()
        self._emit_table()
        self._tables.pop()
        self._layout.pop()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag in self._UNSEEN:
            self._skip += 1
        elif self._skip:
            return
        elif tag == "table":
            self._end_cell()
            self._flush()
            if self._tables:  # what the outer table held comes first
                self._layout[-1] = True
                self._emit_table()
            self._tables.append([])
            self._layout.append(False)
        elif tag == "tr" and self._tables:
            self._end_cell()
            self._tables[-1].append([])
        elif tag in {"td", "th"} and self._tables:
            self._end_cell()
            if not self._tables[-1]:
                self._tables[-1].append([])
            self._flush()  # words between two cells
            self._cell = True
        elif tag == "br":
            self._text.append(" ")
        elif self._cell:
            self._text.append(" ")
        elif tag in {"ol", "ul"}:
            self._flush()
            self._lists.append({"ordered": tag == "ol", "next": _integer(values.get("start")) or 1, "open": False})
        elif tag == "li":
            self._flush()
            level = max(len(self._lists) - 1, 0)
            current = self._lists[-1] if self._lists else {"ordered": False, "next": 1}
            if current["ordered"]:
                number = _integer(values.get("value"))
                number = current["next"] if number is None else number
                current["next"] = number + 1
                self._marker = f"{'  ' * level}{number}. "
            else:
                self._marker = f"{'  ' * level}- "
            current["open"] = True
        elif tag in self._HEADINGS:
            self._flush()
            self._heading = int(tag[1])
        elif tag in self._BLOCKS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in self._UNSEEN:
            self._skip = max(self._skip - 1, 0)
        elif self._skip:
            return
        elif tag in {"td", "th"}:
            self._end_cell()
        elif tag == "table" and self._tables:
            self._end_table()
        elif self._cell:
            self._text.append(" ")
        elif tag in {"ol", "ul"}:
            self._flush()
            self._marker = ""
            if self._lists:
                self._lists.pop()
        elif tag == "li":
            self._flush()
            self._marker = ""
            if self._lists:
                self._lists[-1]["open"] = False
        elif tag in self._HEADINGS:
            self._flush()
            self._heading = 0
        elif tag in self._BLOCKS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._text.append(data)

    def close(self) -> None:
        super().close()
        while self._tables:  # left open: a browser shows it all the same
            self._end_table()
        self._flush()


# A well-formed multi-byte UTF-8 character.
_UTF8_CHARACTER = re.compile(rb"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}")
_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_.:-]+)""", re.IGNORECASE)


def _decode(data: bytes, declared: str | None = None) -> str:
    """Bytes as text: a byte order mark says which encoding, then the one a web page declares, then UTF-8, then the
    Windows one older editors save. Anything else is refused rather than indexed as stray symbols, and so is a file
    that mixes them: the Windows encoding would "read" its UTF-8 characters as nonsense."""
    if data.startswith(codecs.BOM_UTF8):
        candidates = ["utf-8-sig"]
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ["utf-16"]
    else:
        candidates = ["utf-8", "cp1252"]
        if declared:
            # Browsers read a page that says Latin-1 or ASCII as the Windows encoding.
            name = declared.lower()
            name = "cp1252" if name in ("iso-8859-1", "latin-1", "latin1", "us-ascii", "ascii") else name
            try:
                codecs.lookup(name)
                candidates = [name]  # a page that is not what it says it is gets refused
            except LookupError:
                pass
    for encoding in candidates:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            if encoding == "utf-8" and _UTF8_CHARACTER.search(data):
                raise ParseError("mixes text encodings; save it as UTF-8") from None
            continue
        if "\x00" not in text:
            return text.replace("\r\n", "\n").replace("\r", "\n")
    raise ParseError("unknown text encoding; save it as UTF-8")


def _extract_plain(file_path: Path) -> str:
    return _decode(file_path.read_bytes())


_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_RULE = re.compile(r"^\s{0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_TABLE_DIVIDER = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$")
_SETEXT = re.compile(r"^\s{0,3}(=+|-{2,})[ \t]*$")
_BLOCK_START = re.compile(r"^\s*(?:#|>|\||[-*+] |\d{1,3}[.)] )")


def _cells(line: str) -> list[str]:
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def _markdown(text: str) -> str:
    """Markdown as the other formats arrive: underlined headings as `#`, pipe tables with labelled rows, code indented
    so a `#` in it is not a heading, and no rules or fences to be quoted. Front matter is left as it is, blank lines
    above it or not: the check for old restriction marks reads it."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    start = next((n for n, line in enumerate(lines) if line.strip()), 0)
    if lines[start].strip() == "---":
        end = next((n for n in range(start + 1, len(lines)) if lines[n].rstrip() == "---"), None)
        if end is not None:
            out, i = lines[start : end + 1], end + 1
    fence = ""
    while i < len(lines):
        line = lines[i]
        opened = _FENCE.match(line)
        following = lines[i + 1] if i + 1 < len(lines) else ""
        if fence:
            if opened and opened.group(1).startswith(fence):
                fence = ""
                out.append("")
            else:
                out.append(f"    {line}" if line.strip() else "")
        elif opened:
            fence = opened.group(1)
            out.append("")
        elif "|" in line and "|" in following and _TABLE_DIVIDER.match(following):
            rows = [_cells(line)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_cells(lines[i]))
                i += 1
            out += ["", *_table_lines(rows), ""]
            continue
        elif (line.strip() and _SETEXT.match(following) and not _BLOCK_START.match(line)
              and (not out or not out[-1].strip())):
            out.append(f"{'#' if following.strip().startswith('=') else '##'} {line.strip()}")
            i += 1
        elif _RULE.match(line):
            out.append("")
        else:
            out.append(line)
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def _extract_markdown(file_path: Path) -> str:
    return _markdown(_decode(file_path.read_bytes()))


def _extract_html(file_path: Path) -> str:
    data = file_path.read_bytes()
    declared = _META_CHARSET.search(data[:2048])
    parser = _HTMLText()
    parser.feed(_decode(data, declared.group(1).decode("ascii") if declared else None))
    parser.close()
    return _join(parser.blocks)


def _extract_csv(file_path: Path) -> str:
    """The separator is the one Excel's `sep=` line names, else the one that cuts the first line into most columns."""
    text = _decode(file_path.read_bytes())
    named = re.match(r"sep=(.)\n", text, re.IGNORECASE)
    if named:
        delimiter, text = named.group(1), text[named.end():]
    else:
        usual = "\t" if file_path.suffix.lower() == ".tsv" else ","
        first = next((line for line in text.split("\n") if line.strip()), "")
        delimiter = max([usual, ",", ";", "\t", "|"], key=lambda d: len(next(csv.reader([first], delimiter=d), [])))
    return "\n".join(_table_lines(list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))))


def _table_lines(rows: list[list[str]]) -> list[str]:
    """Render a table so every row names its columns: a chunk holding one row still says what each value is.

    The header row is kept as `A | B | C`; each data row becomes `A: x | B: y | C: z`. Empty cells are
    dropped from a row but the labels keep the remaining values in their columns. A table without a
    second non-empty row has no header to carry and is joined plainly. A title above the table (rows with
    only their first cell filled) is not the header.
    """
    rows = [[" ".join(cell.split()) for cell in row] for row in rows]
    rows = [row for row in rows if any(row)]
    titles: list[str] = []
    while len(rows) > 2 and len(rows[0]) > 1 and rows[0][0] and not any(rows[0][1:]):
        titles.append(rows.pop(0)[0])
    if len(rows) < 2:
        return list(map(_body, titles + [" | ".join(cell for cell in row if cell) for row in rows]))
    header = rows[0]
    lines = [*titles, " | ".join(cell for cell in header if cell)]
    for row in rows[1:]:
        cells = [f"{header[i]}: {cell}" if i < len(header) and header[i] else cell
                 for i, cell in enumerate(row) if cell]
        lines.append(" | ".join(cells))
    lines = list(map(_body, lines))
    if all(len(row) < 2 for row in rows):
        # Without a separator in them, rows next to each other would be read as one paragraph.
        return [piece for line in lines for piece in (line, "")][:-1]
    return lines


_PAGE_NUMBER = re.compile(r"(?i)^\W*(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?\W*$")


def _drop_running_lines(pages: list[str]) -> list[str]:
    """Headers, footers and page numbers repeated down a document are kept on the first page only, so they do not
    cut a sentence in two on every page. Only a line at the very top or bottom that is the same on most pages goes."""
    split = [page.split("\n") for page in pages]
    filled = [lines for lines in split if any(line.strip() for line in lines)]
    if len(filled) < 3:
        return pages

    def key(lines: list[str], n: int, page: int) -> str:
        """What makes two edge lines "the same". A page number is one that steps with the page; a bare number counts
        only on the very first or last line, so a figure next to the page number is never taken for one."""
        line = lines[n].strip()
        if not _PAGE_NUMBER.match(line):
            return line
        if n not in (0, len(lines) - 1) and "page" not in line.lower():
            return ""
        first = re.search(r"\d+", line)
        assert first  # _PAGE_NUMBER matched
        return f"#page{int(first.group()) - page}"

    def edges(lines: list[str]) -> set[int]:
        return {n for n in (0, 1, len(lines) - 2, len(lines) - 1) if 0 <= n < len(lines)}

    seen = Counter(k for page, lines in enumerate(split) for k in {key(lines, n, page) for n in edges(lines)} if k)
    running = {k for k, count in seen.items() if count >= max(3, 0.6 * len(filled))}
    kept: set[str] = set()
    result = []
    for page, lines in enumerate(split):
        drop = set()
        for n in sorted(edges(lines)):
            k = key(lines, n, page)
            if k in running:
                if k in kept:
                    drop.add(n)
                kept.add(k)
        result.append("\n".join(line for n, line in enumerate(lines) if n not in drop).strip())
    return result


def _extract_pdf(file_path: Path) -> str:
    import pypdf

    reader = pypdf.PdfReader(str(file_path))
    if reader.is_encrypted:
        raise ValueError("password-protected PDF; remove the password and upload it again")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ParseError(f"PDF has more than {MAX_PDF_PAGES} pages")
    # One entry per page, blank pages included, joined by a form feed: the ingester splits on it to number chunks,
    # so a blank cover page must not shift every later page number.
    pages = _drop_running_lines([(page.extract_text() or "").strip() for page in reader.pages])
    return PDF_PAGE_BREAK.join("\n".join(map(_body, page.split("\n"))) for page in pages)


class _WordLists:
    """The markers Word draws for its own lists. They are not part of a paragraph's text, so without this a numbered
    procedure arrives as loose paragraphs and could be quoted in part."""

    def __init__(self, document) -> None:
        from docx.opc.constants import RELATIONSHIP_TYPE
        from docx.oxml.ns import qn

        self._qn = qn
        self._counts: dict[tuple[str, int], int] = {}
        self._restarted: set[tuple[str, int]] = set()
        try:
            self._numbering = document.part.part_related_by(RELATIONSHIP_TYPE.NUMBERING).element
        except KeyError:
            self._numbering = None

    def _val(self, element, *path: str) -> str | None:
        for tag in path:
            element = None if element is None else element.find(self._qn(tag))
        return None if element is None else element.get(self._qn("w:val"))

    def _find(self, tag: str, attribute: str, value: str | None, within):
        return next((e for e in within.findall(self._qn(tag)) if e.get(self._qn(attribute)) == value), None)

    def _numbering_of(self, paragraph) -> tuple[str | None, int]:
        """(list id, level), set on the paragraph itself or on its style or a style that one is based on."""
        sources, style = [paragraph._p.pPr], paragraph.style
        while style is not None:
            sources.append(style.element.pPr)
            style = style.base_style
        found = [self._val(s, "w:numPr", "w:numId") for s in sources]
        levels = [self._val(s, "w:numPr", "w:ilvl") for s in sources]
        return next((v for v in found if v is not None), None), int(next((v for v in levels if v is not None), 0))

    def marker(self, paragraph) -> str:
        """"1. ", "- " or "", indented by the list level."""
        num_id, level = self._numbering_of(paragraph)
        if self._numbering is None or num_id in (None, "0"):
            return ""
        num = self._find("w:num", "w:numId", num_id, self._numbering)
        if num is None:
            return ""
        list_id = self._val(num, "w:abstractNumId") or ""
        abstract = self._find("w:abstractNum", "w:abstractNumId", list_id, self._numbering)
        definition = None if abstract is None else self._find("w:lvl", "w:ilvl", str(level), abstract)
        kind = self._val(definition, "w:numFmt")
        indent = "  " * level
        if kind == "none":
            return ""
        if kind == "bullet":
            return f"{indent}- "
        # Letters and roman numerals are written as digits: the marker is not part of what gets quoted.
        override = self._find("w:lvlOverride", "w:ilvl", str(level), num)
        restart = self._val(override, "w:startOverride")
        key = (list_id, level)
        if restart is not None and (num_id, level) not in self._restarted:
            self._restarted.add((num_id, level))
            self._counts[key] = int(restart)
        elif key in self._counts:
            self._counts[key] += 1
        else:
            self._counts[key] = int(self._val(definition, "w:start") or 1)
        for deeper in [k for k in self._counts if k[0] == list_id and k[1] > level]:
            del self._counts[deeper]
        return f"{indent}{self._counts[key]}. "


_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


class _WordText:
    """A Word body as parts, in document order. python-docx's own `.text` sees only plain runs, so the XML is walked:
    tracked insertions, fields, content controls, text boxes and nested tables are all text a reader sees."""

    def __init__(self, document) -> None:
        from docx.oxml.ns import qn

        self._qn = qn
        self._document = document
        self._lists = _WordLists(document)
        self.parts: list[str] = []

    def _gone(self, element) -> bool:
        """Deleted, moved away, hidden, or the second copy Word keeps for older programs."""
        qn = self._qn
        if element.tag in (qn("w:del"), qn("w:moveFrom"), f"{_MC}Fallback"):
            return True
        if element.tag != qn("w:r"):
            return False
        hidden = element.find(f"{qn('w:rPr')}/{qn('w:vanish')}")
        return hidden is not None and hidden.get(qn("w:val")) not in ("0", "false")

    def _inline(self, element, boxes: list) -> str:
        qn = self._qn
        out = []
        for child in element:
            if self._gone(child) or child.tag in (qn("w:pPr"), qn("w:rPr")):
                continue
            if child.tag == qn("w:t"):
                out.append(child.text or "")
            elif child.tag == qn("w:tab"):
                out.append("\t")
            elif child.tag in (qn("w:br"), qn("w:cr")):
                out.append("\n")
            elif child.tag == qn("w:noBreakHyphen"):
                out.append("-")
            elif child.tag == qn("w:txbxContent"):
                boxes.append(child)  # its paragraphs stand on their own, not inside this sentence
            else:
                out.append(self._inline(child, boxes))
        return "".join(out)

    def _paragraph(self, element) -> None:
        from docx.text.paragraph import Paragraph

        properties = element.find(self._qn("w:pPr"))
        style_id = "" if properties is None else self._style_id(properties)
        boxes: list = []
        text = self._inline(element, boxes).strip()
        # A table of contents repeats the headings with page numbers.
        if text and not re.match(r"TOC\d", style_id):
            paragraph = Paragraph(element, self._document._body)
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            match = re.fullmatch(r"Heading (\d)", style)
            if match:
                text = f"{'#' * min(int(match.group(1)), 6)} {text}"
            elif style == "Title":
                text = f"# {text}"
            else:
                text = _body(self._lists.marker(paragraph) + text)
            self.parts.append(text)
        for box in boxes:
            self.walk(box)

    def _style_id(self, properties) -> str:
        style = properties.find(self._qn("w:pStyle"))
        return "" if style is None else style.get(self._qn("w:val"), "")

    def _unwrapped(self, element, tag: str):
        """The rows of a table or the cells of a row, including those inside content controls and insertions."""
        qn = self._qn
        for child in element:
            if child.tag == qn(tag):
                yield child
            elif not self._gone(child) and child.tag in (qn("w:sdt"), qn("w:sdtContent"), qn("w:ins"), qn("w:customXml")):
                yield from self._unwrapped(child, tag)

    def _cell(self, cell) -> str:
        outer, self.parts = self.parts, []
        self.walk(cell)
        inner, self.parts = self.parts, outer
        return " ".join(inner)

    def _table(self, table) -> None:
        qn = self._qn
        rows: list[list[str]] = []
        above: dict[int, str] = {}
        for row in self._unwrapped(table, "w:tr"):
            if row.find(f"{qn('w:trPr')}/{qn('w:del')}") is not None:
                continue
            cells: list[str] = []
            column = 0
            for cell in self._unwrapped(row, "w:tc"):
                span = cell.find(f"{qn('w:tcPr')}/{qn('w:gridSpan')}")
                merged = cell.find(f"{qn('w:tcPr')}/{qn('w:vMerge')}")
                colspan = max(1, int(span.get(qn("w:val"), "1"))) if span is not None else 1
                is_vmerge_cont = merged is not None and merged.get(qn("w:val"), "continue") == "continue"
                cell_text = above.get(column, "") if is_vmerge_cont else self._cell(cell)
                for offset in range(colspan):
                    if not is_vmerge_cont:
                        above[column + offset] = cell_text
                    cells.append(cell_text if offset == 0 else "")
                column += colspan
            rows.append(cells)
        lines = _table_lines(rows)
        if lines:
            self.parts.append("\n".join(lines))

    def walk(self, element) -> None:
        qn = self._qn
        for child in element:
            if self._gone(child):
                continue
            if child.tag == qn("w:p"):
                self._paragraph(child)
            elif child.tag == qn("w:tbl"):
                self._table(child)
            elif child.tag == qn("w:sdt"):
                gallery = child.find(f"{qn('w:sdtPr')}/{qn('w:docPartObj')}/{qn('w:docPartGallery')}")
                if gallery is None or gallery.get(qn("w:val")) != "Table of Contents":
                    self.walk(child)
            elif child.tag not in (qn("w:sdtPr"), qn("w:tcPr")):
                self.walk(child)

    def notes(self) -> None:
        """Footnotes and endnotes live in their own parts, and often state a condition."""
        from docx.opc.constants import RELATIONSHIP_TYPE
        from docx.oxml import parse_xml

        outer, self.parts = self.parts, []
        for kind in (RELATIONSHIP_TYPE.FOOTNOTES, RELATIONSHIP_TYPE.ENDNOTES):
            try:
                part = self._document.part.part_related_by(kind)
            except KeyError:
                continue
            for note in parse_xml(part.blob):
                if note.get(self._qn("w:type")) is None:  # the others are the separator lines
                    self.walk(note)
        found, self.parts = self.parts, outer
        if found:
            self.parts += ["# Footnotes", *found]


def _extract_docx(file_path: Path) -> str:
    """Paragraphs and tables in document order; Heading/Title styles become `#` lines so chunks keep their section.
    Headers and footers repeat on every page and are not read."""
    import docx

    document = docx.Document(str(file_path))
    reader = _WordText(document)
    reader.walk(document.element.body)
    reader.notes()
    return "\n\n".join(reader.parts)


def _pptx_blocks(shape) -> list[tuple[bool, str]]:
    """The paragraphs of one text frame. A paragraph is a list item when it says how it is marked, or, in a body
    placeholder, unless it says it has no bullet (the bullet then comes from the slide master)."""
    from pptx.enum.shapes import PP_PLACEHOLDER
    from pptx.oxml.ns import qn

    body = shape.is_placeholder and shape.placeholder_format.type in (
        PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT, PP_PLACEHOLDER.VERTICAL_BODY, PP_PLACEHOLDER.VERTICAL_OBJECT)
    blocks: list[tuple[bool, str]] = []
    counts: dict[int, int] = {}
    for paragraph in shape.text_frame.paragraphs:
        text = " ".join(paragraph.text.split())  # a line break inside a paragraph is a vertical tab
        if not text:
            continue
        level, properties = paragraph.level, paragraph._p.pPr
        marked = {} if properties is None else {child.tag: child for child in properties}
        number = marked.get(qn("a:buAutoNum"))
        if number is not None:
            start = _integer(number.get("startAt")) or 1
            blocks.append((True, f"{'  ' * level}{_count(counts, level, first=start)}. {text}"))
            continue
        for deeper in [k for k in counts if k >= level]:
            del counts[deeper]
        bullet = qn("a:buChar") in marked or qn("a:buBlip") in marked or (body and qn("a:buNone") not in marked)
        blocks.append((True, f"{'  ' * level}- {text}") if bullet else (False, _body(text)))
    return blocks


def _smartart(slide, shape) -> list[tuple[bool, str]]:
    """The words of a diagram, which sit in a part of their own. As bullets: their order is not a numbered one."""
    from pptx.oxml.ns import qn

    ids = shape._element.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/diagram}relIds")
    blocks: list[tuple[bool, str]] = []
    for found in ids:
        data = ET.fromstring(slide.part.related_part(found.get(qn("r:dm"))).blob)  # nosec B314 - sandboxed parser child
        for point in data.iter("{http://schemas.openxmlformats.org/drawingml/2006/diagram}pt"):
            for paragraph in point.iter(qn("a:p")):
                words = " ".join("".join(t.text or "" for t in paragraph.iter(qn("a:t"))).split())
                if words:
                    blocks.append((True, f"- {words}"))
    return blocks


def _pptx_shapes(slide, shapes) -> list[str]:
    """The text of each shape, those inside groups included."""
    found: list[str] = []
    for shape in shapes:
        if hasattr(shape, "shapes"):  # a group
            found += _pptx_shapes(slide, shape.shapes)
            continue
        blocks: list[tuple[bool, str]] = []
        if getattr(shape, "has_text_frame", False):
            blocks = _pptx_blocks(shape)
        elif getattr(shape, "has_table", False):
            lines = _table_lines([[cell.text or "" for cell in row.cells] for row in shape.table.rows])
            blocks = [(False, "\n".join(lines))] if lines else []
        else:
            blocks = _smartart(slide, shape)
        if blocks:
            found.append(_join(blocks))
    return found


def _extract_pptx(file_path: Path) -> str:
    """The slides as shown: hidden slides, speaker notes and charts are not read."""
    from pptx import Presentation

    presentation = Presentation(str(file_path))
    slides: list[str] = []
    for index, slide in enumerate(presentation.slides, 1):
        if slide._element.get("show") in ("0", "false"):
            continue
        shapes = _pptx_shapes(slide, slide.shapes)
        if shapes:
            # Shapes stand apart: a title is not the first words of the text under it.
            slides.append(f"## Slide {index}\n" + "\n\n".join(shapes))
    return "\n\n".join(slides)


def _shown(cell) -> str:
    """A cell as the reader sees it, for the formats that change what a value means: percentages and dates.
    Currency signs and fixed decimals are not reproduced."""
    value = cell.value
    if value is None:
        return ""
    if isinstance(value, datetime.datetime) and value.time() == datetime.time():
        return value.date().isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        pattern = re.sub(r'"[^"]*"|\\.', "", cell.number_format or "")
        if "%" in pattern:
            places = re.search(r"\.(0+)%", pattern)
            return f"{value * 100:.{len(places.group(1)) if places else 0}f}%"
        return format(value, ".15g")
    return str(value)


def _extract_xlsx(file_path: Path) -> str:
    """The visible sheets, rows and columns. Charts and comments are not read."""
    from openpyxl import load_workbook
    from openpyxl.utils import column_index_from_string

    formulas = load_workbook(str(file_path), read_only=True)
    try:
        # A file written by a program rather than saved by Excel can hold formulas with no results.
        # Counted here, before the full load. A sheet counts as the rectangle up to its last row and widest column.
        asked, cells = [], 0
        for sheet in formulas.worksheets:
            sheet.reset_dimensions()  # the file's own claim about its size is not trusted
            height = width = 0
            for height, row in enumerate(sheet.iter_rows(), 1):
                width = max(width, len(row))
                if cells + height * width > MAX_SHEET_CELLS:
                    raise ParseError(f"spreadsheet is larger than {MAX_SHEET_CELLS:,} cells; split it into smaller files")
                asked += [(sheet.title, cell.coordinate) for cell in row if cell.data_type == "f"]
            cells += height * width
        workbook = load_workbook(str(file_path), data_only=True)
        if asked and all(workbook[title][where].value is None for title, where in asked):
            raise ParseError("its formulas have no saved results; open and save it in Excel first")
    finally:
        formulas.close()
    sheets: list[str] = []
    for worksheet in workbook.worksheets:
        if worksheet.sheet_state != "visible":
            continue
        hidden: set[int] = set()
        for letter, size in worksheet.column_dimensions.items():
            if size.hidden:
                first = size.min or column_index_from_string(letter)
                hidden.update(range(first, (size.max or first) + 1))
        rows = _table_lines([[_shown(cell) for column, cell in enumerate(row, row[0].column) if column not in hidden]
                             for row in worksheet.iter_rows() if row and not worksheet.row_dimensions[row[0].row].hidden])
        if rows:
            sheets.append(f"## Sheet {worksheet.title}\n" + "\n".join(rows))
    return "\n\n".join(sheets)


_ODF = {name: f"{{urn:oasis:names:tc:opendocument:xmlns:{name}:1.0}}" for name in ("office", "style", "table", "text")}
_ODF["draw"] = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}"


class _ODTText:
    """An ODT body as blocks. Whether a list is numbered or bulleted is said by its list style, not by the list."""

    def __init__(self, roots: list) -> None:
        text, style = _ODF["text"], _ODF["style"]
        # style name -> level (1-based) -> the first number, or None for a bullet
        self._styles: dict[str, dict[int, int | None]] = {}
        for root in roots:
            for found in root.iter(f"{text}list-style"):
                levels = self._styles.setdefault(found.get(f"{style}name", ""), {})
                for level in found:
                    number = level.tag == f"{text}list-level-style-number" and level.get(f"{style}num-format", "") != ""
                    depth = _integer(level.get(f"{text}level")) or 1
                    levels[depth] = (_integer(level.get(f"{text}start-value")) or 1) if number else None
        self._counts: dict[str, dict[int, int]] = {}
        self.blocks: list[tuple[bool, str]] = []

    def _inline(self, element, apart: list) -> str:
        """A paragraph's words: its own text, its spans' and what follows each of them. Text boxes and footnotes
        anchored in it are collected in `apart`, to follow it."""
        text = _ODF["text"]
        parts = [element.text or ""]
        for child in element:
            if child.tag == f"{text}s":
                parts.append(" " * (_integer(child.get(f"{text}c")) or 1))
            elif child.tag in (f"{text}tab", f"{text}line-break"):
                parts.append(" ")
            elif child.tag == f"{_ODF['draw']}text-box":
                apart.append(child)
            elif child.tag == f"{text}note":
                apart.extend(child.findall(f"{text}note-body"))
            elif child.tag != f"{_ODF['office']}annotation":
                parts.append(self._inline(child, apart))
            parts.append(child.tail or "")
        return "".join(parts)

    def _words(self, paragraph) -> tuple[str, list]:
        apart: list = []
        return " ".join(self._inline(paragraph, apart).split()), apart

    def _cell(self, cell) -> str:
        outer, self.blocks = self.blocks, []
        self.walk(cell)
        inner, self.blocks = self.blocks, outer
        return " ".join(text for _, text in inner)

    def _row(self, row) -> list[str]:
        table = _ODF["table"]
        cells: list[str] = []
        for cell in row:
            if cell.tag in (f"{table}table-cell", f"{table}covered-table-cell"):
                repeated = _integer(cell.get(f"{table}number-columns-repeated")) or 1
                cells += [self._cell(cell)] * min(repeated, MAX_REPEATED_CELLS)
        while cells and not cells[-1]:
            cells.pop()
        return cells

    def _rows(self, element):
        """A table's own rows, those in header and group wrappers included; not the rows of a table inside a cell."""
        table = _ODF["table"]
        for child in element:
            if child.tag == f"{table}table-row":
                yield child
            elif child.tag in (f"{table}table-header-rows", f"{table}table-rows", f"{table}table-row-group"):
                yield from self._rows(child)

    def walk(self, element) -> None:
        text, table = _ODF["text"], _ODF["table"]
        for child in element:
            if child.tag in (f"{text}tracked-changes", f"{_ODF['office']}annotation", f"{text}table-of-content"):
                continue  # deleted wording and comments are not what the document says; contents repeat the headings
            if child.tag in (f"{text}p", f"{text}h"):
                words, apart = self._words(child)
                if words:
                    level = min(_integer(child.get(f"{text}outline-level")) or 1, 6)
                    self.blocks.append((False, f"{'#' * level} {words}" if child.tag == f"{text}h" else _body(words)))
                for extra in apart:
                    self.walk(extra)
            elif child.tag == f"{text}list":
                self._list(child, 0, "")
            elif child.tag == f"{table}table":
                lines = _table_lines([self._row(row) for row in self._rows(child)])
                if lines:
                    self.blocks.append((False, "\n".join(lines)))
            else:
                self.walk(child)

    def _list(self, element, depth: int, inherited: str) -> None:
        text = _ODF["text"]
        name = element.get(f"{text}style-name") or inherited
        counts = self._counts.setdefault(name, {})
        if depth == 0 and element.get(f"{text}continue-numbering") != "true" and not element.get(f"{text}continue-list"):
            counts.clear()
        first = self._styles.get(name, {}).get(depth + 1)
        for item in element:
            numbered = first is not None and item.tag == f"{text}list-item"
            marker = "- "
            if numbered:
                marker = f"{_count(counts, depth, _integer(item.get(f'{text}start-value')), first or 1)}. "
            elif item.tag == f"{text}list-header":
                marker = ""
            for part in item:
                if part.tag == f"{text}list":
                    self._list(part, depth + 1, name)
                    continue
                words, apart = self._words(part)
                if words:
                    indent = "  " * (depth if marker else depth + 1)
                    self.blocks.append((bool(marker), indent + marker + words))
                    marker = ""
                for extra in apart:
                    self.walk(extra)


def _extract_odt(file_path: Path) -> str:
    with zipfile.ZipFile(file_path) as archive:
        roots = [ET.fromstring(archive.read(name)) for name in ("content.xml", "styles.xml") if name in archive.namelist()]  # nosec B314 - sandboxed parser child
        if "content.xml" not in archive.namelist():
            return ""
    reader = _ODTText(roots)
    reader.walk(roots[0])
    return _join(reader.blocks)


PARSERS = {
    ".txt": _extract_plain,
    ".md": _extract_markdown,
    ".markdown": _extract_markdown,
    ".html": _extract_html,
    ".htm": _extract_html,
    ".csv": _extract_csv,
    ".tsv": _extract_csv,
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".xlsm": _extract_xlsx,
    ".odt": _extract_odt,
}

SUPPORTED_EXTENSIONS = frozenset(PARSERS)

# Formats people often drop in that this lab cannot read. The message is
# shown by the ingester instead of a generic "unsupported" line.
UNSUPPORTED_HINTS = {
    **{suffix: f"{suffix} files are not read correctly enough to quote; save it as .docx, .pdf or .md"
       for suffix in (".rtf", ".epub", ".rst", ".text", ".log")},
    **{suffix: f"{suffix} is data, not a document; save it as .csv, .xlsx or .md"
       for suffix in (".xml", ".json", ".jsonl")},
    ".doc": "legacy Word .doc is not supported; save it as .docx",
    ".xls": "legacy Excel .xls is not supported; save it as .xlsx",
    ".ppt": "legacy PowerPoint .ppt is not supported; save it as .pptx",
    ".png": "images are not OCR'd; export a text, PDF, or Office file",
    ".jpg": "images are not OCR'd; export a text, PDF, or Office file",
    ".jpeg": "images are not OCR'd; export a text, PDF, or Office file",
    ".gif": "images are not OCR'd; export a text, PDF, or Office file",
    ".webp": "images are not OCR'd; export a text, PDF, or Office file",
    ".tif": "images are not OCR'd; export a text, PDF, or Office file",
    ".tiff": "images are not OCR'd; export a text, PDF, or Office file",
    ".bmp": "images are not OCR'd; export a text, PDF, or Office file",
    ".heic": "images are not OCR'd; export a text, PDF, or Office file",
}


def unsupported_reason(suffix: str) -> str:
    """Human-readable reason a file extension was not indexed."""
    ext = suffix.lower()
    if ext in UNSUPPORTED_HINTS:
        return UNSUPPORTED_HINTS[ext]
    return f"unsupported type {ext or '(none)'}"


def _check_archive(file_path: Path) -> None:
    """Refuse office files whose contents would expand far beyond their size on disk (zip bombs)."""
    try:
        with zipfile.ZipFile(file_path) as archive:
            expanded = 0
            for info in archive.infolist():
                expanded += info.file_size
                if expanded > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise ParseError("file expands to more than 200 MB when unpacked")
                large = info.file_size > 1024 * 1024
                if large and (info.compress_size == 0 or info.file_size / info.compress_size > MAX_COMPRESSION_RATIO):
                    raise ParseError("file has a suspicious compression ratio")
            actual_total = 0
            for info in archive.infolist():
                member_bytes = 0
                with archive.open(info) as member:
                    while chunk := member.read(65536):
                        member_bytes += len(chunk)
                        actual_total += len(chunk)
                        if actual_total > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                            raise ParseError("file expands to more than 200 MB when unpacked")
                        if member_bytes > 1024 * 1024 and (
                            info.compress_size == 0 or member_bytes / info.compress_size > MAX_COMPRESSION_RATIO
                        ):
                            raise ParseError("file has a suspicious compression ratio")
    except zipfile.BadZipFile as exc:
        raise ParseError("file is not a valid Office or OpenDocument file") from exc


def _trimmed(text: str) -> str:
    """Without surrounding blank lines. A leading space stays: it may mark body text (see _body)."""
    return text.rstrip(" \t\r\n").lstrip("\r\n")


def _extract_in_process(file_path: Path) -> str:
    """Run the matching parser in this process. Called by parser_worker.py, never by the server directly."""
    suffix = file_path.suffix.lower()
    parser = PARSERS.get(suffix)
    if parser is None:
        return ""
    if suffix in ZIP_SUFFIXES:
        _check_archive(file_path)
    # strip() would also eat a form feed, so leading blank PDF pages would vanish and shift page numbers.
    return _trimmed(parser(file_path))


def _limit_child_resources() -> None:
    """Cap CPU time and address space inside the parser child, where the OS supports it."""
    try:
        import resource
    except ImportError:
        return

    cpu_seconds = int(PARSE_TIMEOUT_SEC) + 5
    for kind, limit in (
        (resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds)),
        (resource.RLIMIT_AS, (PARSER_MEMORY_LIMIT_BYTES, PARSER_MEMORY_LIMIT_BYTES)),
    ):
        try:
            resource.setrlimit(kind, limit)
        except (ValueError, OSError):
            pass


def _extract_plain_bounded(file_path: Path, limit: int) -> str:
    """Read a plain-text file in this process: the same text the child would return, bounded by `limit`."""
    try:
        with open(file_path, "rb") as handle:
            data = handle.read(limit + 1)
    except OSError as exc:
        raise ParseError(str(exc) or type(exc).__name__) from exc
    if len(data) > limit:
        raise ParseError(f"larger than {limit} bytes")
    return _trimmed(_decode(data))


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a supported file. Unknown types return an empty string.

    Everything but plain text is parsed in a child process with time limits, so a hostile file cannot hang the
    server. Its memory is capped only where the OS accepts the cap; macOS does not. Plain-text files
    (PLAIN_SUFFIXES) within the size limit are decoded in this process, with identical output. Failures raise
    ParseError.
    """
    file_path = Path(file_path)
    if file_path.suffix.lower() not in PARSERS:
        return ""
    from rag_lab.config import settings

    if file_path.suffix.lower() in PLAIN_SUFFIXES:
        try:
            small = file_path.stat().st_size <= settings.max_source_bytes
        except OSError as exc:
            raise ParseError(str(exc) or type(exc).__name__) from exc
        if small:
            return _extract_plain_bounded(file_path, settings.max_source_bytes)
    return _extract_in_child(file_path)


def _extract_in_child(file_path: Path) -> str:
    # The worker runs as a module, so the child imports the package from the directory holding it.
    package_parent = str(Path(__file__).resolve().parents[2])
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "rag_lab.ingestion.parser_worker", str(file_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PARSE_TIMEOUT_SEC,
            # The child re-reads PARSE_TIMEOUT_SEC to set its own CPU cap: without forwarding it, the cap
            # desyncs from this wall-clock timeout and a slow parse dies at 65 s CPU with an empty stderr.
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": package_parent,
                "PARSE_TIMEOUT_SEC": str(PARSE_TIMEOUT_SEC),
            },
        )
    except subprocess.TimeoutExpired as exc:
        raise ParseError(f"parsing took longer than {PARSE_TIMEOUT_SEC} seconds") from exc
    if completed.returncode != 0:
        reasons = completed.stderr.strip().splitlines()
        raise ParseError(reasons[-1] if reasons else "the document could not be parsed")
    lines = completed.stdout.strip().splitlines()
    if not lines:
        raise ParseError("the parser returned no output")
    try:
        return str(json.loads(lines[-1])["text"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ParseError("the parser returned malformed output") from exc
