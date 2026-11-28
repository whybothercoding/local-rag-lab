"""Text extraction for source documents dropped into a workspace.

Each parser returns plain text. Callers decide how to chunk and index it.
Binary office formats are imported lazily so a missing optional library
fails that file only when someone actually uploads one.
"""
import csv
import json
import os
import re
import subprocess
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET


class ParseError(ValueError):
    """A document was refused or could not be read."""


PARSE_TIMEOUT_SEC = int(os.getenv("PARSE_TIMEOUT_SEC", "60"))
PARSER_MEMORY_LIMIT_BYTES = 1536 * 1024 * 1024
MAX_PDF_PAGES = 1000
PDF_PAGE_BREAK = "\f"
ZIP_SUFFIXES = frozenset({".docx", ".pptx", ".xlsx", ".xlsm", ".odt", ".epub"})
# Formats whose whole "parser" is a decode: there is no structure to exploit, so no sandbox is needed. Each used
# to cost a Python start-up (about 43 ms) in a child process, which dominated re-syncs of unchanged workspaces.
PLAIN_SUFFIXES = frozenset({".txt", ".md", ".markdown", ".rst", ".log", ".text"})
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100


class _HTMLText(HTMLParser):
    """Collect visible HTML text and skip script, style, and noscript blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip:
            self._skip -= 1
        if tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        text = data.strip()
        if text:
            self.parts.append(text)


def _extract_plain(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="replace")


def _extract_html(file_path: Path) -> str:
    parser = _HTMLText()
    parser.feed(file_path.read_text(encoding="utf-8", errors="replace"))
    return " ".join(parser.parts)


def _extract_csv(file_path: Path) -> str:
    delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","
    with open(file_path, newline="", encoding="utf-8", errors="replace") as handle:
        return "\n".join(_table_lines(list(csv.reader(handle, delimiter=delimiter))))


def _extract_json(file_path: Path) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def _extract_jsonl(file_path: Path) -> str:
    lines: list[str] = []
    for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            lines.append(json.dumps(json.loads(stripped), ensure_ascii=False))
        except json.JSONDecodeError:
            lines.append(stripped)
    return "\n".join(lines)


def _extract_xml(file_path: Path) -> str:
    root = ET.parse(file_path).getroot()
    return "\n".join(part.strip() for part in root.itertext() if part and part.strip())


def _table_lines(rows: list[list[str]]) -> list[str]:
    """Render a table so every row names its columns: a chunk holding one row still says what each value is.

    The header row is kept as `A | B | C`; each data row becomes `A: x | B: y | C: z`. Empty cells are
    dropped from a row but the labels keep the remaining values in their columns. A table without a
    second non-empty row has no header to carry and is joined plainly.
    """
    rows = [[" ".join(cell.split()) for cell in row] for row in rows]
    rows = [row for row in rows if any(row)]
    if len(rows) < 2:
        return [" | ".join(cell for cell in row if cell) for row in rows]
    header = rows[0]
    lines = [" | ".join(cell for cell in header if cell)]
    for row in rows[1:]:
        cells = [f"{header[i]}: {cell}" if i < len(header) and header[i] else cell
                 for i, cell in enumerate(row) if cell]
        lines.append(" | ".join(cells))
    return lines


def _extract_pdf(file_path: Path) -> str:
    import pypdf

    reader = pypdf.PdfReader(str(file_path))
    if reader.is_encrypted:
        raise ValueError("password-protected PDF; remove the password and upload it again")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ParseError(f"PDF has more than {MAX_PDF_PAGES} pages")
    # One entry per page, blank pages included, joined by a form feed: the ingester splits on it to number chunks,
    # so a blank cover page must not shift every later page number.
    return PDF_PAGE_BREAK.join((page.extract_text() or "").strip() for page in reader.pages)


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


def _extract_docx(file_path: Path) -> str:
    """Paragraphs and tables in document order; Heading/Title styles become `#` lines so chunks keep their section."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(file_path))
    lists = _WordLists(document)
    parts: list[str] = []
    for element in document.element.body.iterchildren():
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            match = re.fullmatch(r"Heading (\d)", style)
            if match:
                text = f"{'#' * min(int(match.group(1)), 6)} {text}"
            elif style == "Title":
                text = f"# {text}"
            else:
                text = lists.marker(paragraph) + text
            parts.append(text)
        elif element.tag.endswith("}tbl"):
            table = Table(element, document)
            rows = []
            for row in table.rows:
                seen: set[int] = set()
                cells = []
                for cell in row.cells:
                    if id(cell._tc) not in seen:  # a merged cell is returned once per column it spans
                        seen.add(id(cell._tc))
                        cells.append(cell.text)
                rows.append(cells)
            lines = _table_lines(rows)
            if lines:
                parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _extract_pptx(file_path: Path) -> str:
    from pptx import Presentation

    presentation = Presentation(str(file_path))
    slides: list[str] = []
    for index, slide in enumerate(presentation.slides, 1):
        bits: list[str] = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                text = shape.text_frame.text.strip()
                if text:
                    bits.append(text)
            if getattr(shape, "has_table", False):
                bits.extend(_table_lines([[cell.text or "" for cell in row.cells] for row in shape.table.rows]))
        if bits:
            slides.append(f"## Slide {index}\n" + "\n".join(bits))
    return "\n\n".join(slides)


def _extract_xlsx(file_path: Path) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(str(file_path), read_only=True, data_only=True)
    try:
        sheets: list[str] = []
        for worksheet in workbook.worksheets:
            rows = _table_lines([["" if cell is None else str(cell) for cell in row]
                                 for row in worksheet.iter_rows(values_only=True)])
            if rows:
                sheets.append(f"## Sheet {worksheet.title}\n" + "\n".join(rows))
        return "\n\n".join(sheets)
    finally:
        workbook.close()


def _extract_rtf(file_path: Path) -> str:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"\\'[0-9a-fA-F]{2}", " ", raw)
    raw = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", raw)
    raw = raw.replace("\\{", "{").replace("\\}", "}").replace("\\\\", "\\")
    raw = raw.replace("{", " ").replace("}", " ")
    raw = re.sub(r"[ \t]+\n", "\n", raw)
    return re.sub(r"\n{3,}", "\n\n", raw)


def _zip_markup_text(file_path: Path, names: list[str] | None, suffixes: tuple[str, ...]) -> str:
    texts: list[str] = []
    with zipfile.ZipFile(file_path) as archive:
        if names is None:
            chosen = sorted(
                name
                for name in archive.namelist()
                if name.lower().endswith(suffixes) and not name.startswith("__MACOSX")
            )
        else:
            chosen = [name for name in names if name in archive.namelist()]
        for name in chosen:
            try:
                root = ET.fromstring(archive.read(name))
            except ET.ParseError:
                continue
            parts = [part.strip() for part in root.itertext() if part and part.strip()]
            if parts:
                texts.append("\n".join(parts))
    return "\n\n".join(texts)


def _extract_odt(file_path: Path) -> str:
    return _zip_markup_text(file_path, ["content.xml"], ())


def _extract_epub(file_path: Path) -> str:
    return _zip_markup_text(file_path, None, (".xhtml", ".html", ".htm"))


PARSERS = {
    ".txt": _extract_plain,
    ".md": _extract_plain,
    ".markdown": _extract_plain,
    ".rst": _extract_plain,
    ".log": _extract_plain,
    ".text": _extract_plain,
    ".html": _extract_html,
    ".htm": _extract_html,
    ".csv": _extract_csv,
    ".tsv": _extract_csv,
    ".json": _extract_json,
    ".jsonl": _extract_jsonl,
    ".xml": _extract_xml,
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".xlsm": _extract_xlsx,
    ".rtf": _extract_rtf,
    ".odt": _extract_odt,
    ".epub": _extract_epub,
}

SUPPORTED_EXTENSIONS = frozenset(PARSERS)

# Formats people often drop in that this lab cannot read. The message is
# shown by the ingester instead of a generic "unsupported" line.
UNSUPPORTED_HINTS = {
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
                if large and info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
                    raise ParseError("file has a suspicious compression ratio")
    except zipfile.BadZipFile as exc:
        raise ParseError("file is not a valid Office or EPUB archive") from exc


def _extract_in_process(file_path: Path) -> str:
    """Run the matching parser in this process. Called by parser_worker.py, never by the server directly."""
    suffix = file_path.suffix.lower()
    parser = PARSERS.get(suffix)
    if parser is None:
        return ""
    if suffix in ZIP_SUFFIXES:
        _check_archive(file_path)
    # strip() would also eat a form feed, so leading blank PDF pages would vanish and shift page numbers.
    return parser(file_path).strip(" \t\r\n")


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
        with open(file_path, encoding="utf-8", errors="replace") as handle:
            text = handle.read(limit + 1)
    except OSError as exc:
        raise ParseError(str(exc) or type(exc).__name__) from exc
    if len(text) > limit:
        raise ParseError(f"larger than {limit} bytes")
    return text.strip()


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a supported file. Unknown types return an empty string.

    Everything but plain text is parsed in a child process with a time limit and resource caps, so a hostile
    file cannot hang the server or exhaust its memory. Plain-text files (PLAIN_SUFFIXES) within the size limit
    are decoded in this process, with identical output. Failures raise ParseError.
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
    return str(json.loads(lines[-1])["text"])
