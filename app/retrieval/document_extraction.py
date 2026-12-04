"""Text extraction for knowledge-base uploads: PDF, DOCX and plain text.

Output is plain text with markdown-style headings (``#``, ``##`` ...) for the document's
section structure and ``- `` for list items, which is exactly what the existing ingestion
pipeline (``indexing.chunk_document``) understands - there is no separate pipeline per format.

Validation (all failures raise :class:`ExtractionError` with a stable ``code``):

==================  =========================================================================
``empty_file``      zero bytes
``too_large``       above SEARCH_MAX_UPLOAD_MB (or a DOCX whose uncompressed size is excessive)
``unsupported_type`` extension / content does not match PDF, DOCX or text (e.g. legacy .doc)
``encrypted``       password-protected PDF, or an encrypted Office file
``corrupted``       the file cannot be parsed
``no_text``         parsing worked but no usable text came out (e.g. a scanned PDF without OCR)
==================  =========================================================================

Error messages never include document content.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy .doc and encrypted OOXML containers
MIN_TEXT_CHARS = 40
_MAX_DOCX_UNCOMPRESSED = 200 * 1024 * 1024
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){1,3})\.?\s+(\S.{1,100})$")  # "5.1 Title", "5.1.2 Title"
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class ExtractionError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class ExtractedDocument:
    text: str
    format: str  # pdf | docx | txt
    title: str | None = None
    pages: int | None = None
    headings: int = 0
    warnings: list[str] = field(default_factory=list)


def detect_format(filename: str, content_type: str | None, data: bytes) -> str:
    ext = PurePath(filename or "").suffix.lower()
    if data.startswith(PDF_MAGIC):
        if ext not in ("", ".pdf"):
            raise ExtractionError("unsupported_type", f"file content is PDF but the extension is '{ext}'")
        return "pdf"
    if data.startswith(OLE_MAGIC):
        if ext == ".docx":
            raise ExtractionError("encrypted", "the DOCX file is password-protected (encrypted Office container)")
        raise ExtractionError("unsupported_type", "legacy binary Office files (.doc) are not supported; save as .docx")
    if data.startswith(ZIP_MAGIC):
        if ext not in ("", ".docx"):
            raise ExtractionError("unsupported_type", f"ZIP-based file with extension '{ext}' is not supported")
        return "docx"
    if ext in (".txt", ".md", "") or (content_type or "").startswith("text/"):
        return "txt"
    raise ExtractionError("unsupported_type", f"unsupported file type '{ext or content_type or 'unknown'}'")


def extract_document(filename: str, content_type: str | None, data: bytes, max_bytes: int) -> ExtractedDocument:
    if not data:
        raise ExtractionError("empty_file", "the uploaded file is empty")
    if len(data) > max_bytes:
        raise ExtractionError("too_large", f"file is {len(data)} bytes; the limit is {max_bytes} bytes")
    fmt = detect_format(filename, content_type, data)
    if fmt == "pdf":
        doc = _extract_pdf(data)
    elif fmt == "docx":
        doc = _extract_docx(data)
    else:
        doc = _extract_txt(data)
    doc.text = _finalize(doc.text)
    letters = sum(ch.isalpha() for ch in doc.text)
    if len(doc.text) < MIN_TEXT_CHARS or letters < MIN_TEXT_CHARS // 2:
        hint = " (scanned PDFs need OCR before upload)" if fmt == "pdf" else ""
        raise ExtractionError("no_text", f"no usable text could be extracted{hint}")
    if doc.text.count("�") > len(doc.text) * 0.02:
        raise ExtractionError("corrupted", "extracted text is mostly undecodable characters")
    return doc


def _finalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # folds Arabic presentation forms from PDF fonts
    text = _CONTROL.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


# ----------------------------------------------------------------------------------------- PDF


def _extract_pdf(data: bytes) -> ExtractedDocument:
    from pypdf import PdfReader
    from pypdf.errors import FileNotDecryptedError, PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            # An empty user password still yields readable text (owner-password-only PDFs).
            try:
                if not reader.decrypt(""):
                    raise ExtractionError("encrypted", "the PDF is password-protected")
            except (FileNotDecryptedError, NotImplementedError) as exc:
                raise ExtractionError("encrypted", "the PDF is password-protected") from exc
        page_lines: list[list[tuple[str, float]]] = [_pdf_page_lines(page) for page in reader.pages]
        title = None
        if reader.metadata is not None and reader.metadata.title:
            title = str(reader.metadata.title).strip() or None
    except ExtractionError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise ExtractionError("corrupted", f"the PDF could not be parsed ({type(exc).__name__})") from exc
    text, headings = _structure_pdf(page_lines)
    return ExtractedDocument(text=text, format="pdf", title=title, pages=len(page_lines), headings=headings)


def _pdf_page_lines(page: Any) -> list[tuple[str, float]]:
    """Lines of a page with the dominant font size of each line (from the text visitor)."""
    segments: list[tuple[str, float]] = []

    def visit(text: str, cm: Any, tm: Any, font_dict: Any, font_size: float) -> None:
        if text:
            scale = abs(float(tm[3])) if tm and float(tm[3]) else 1.0
            segments.append((text, round(float(font_size or 0) * scale, 1)))

    plain = page.extract_text(visitor_text=visit) or ""
    if not segments:
        return [(line, 0.0) for line in plain.splitlines()]
    lines: list[tuple[str, float]] = []
    buf, sizes = "", Counter[float]()
    for text, size in segments:
        parts = text.split("\n")
        for i, part in enumerate(parts):
            if part:
                buf += part
                sizes[size] += len(part)
            if i < len(parts) - 1:
                lines.append((buf, sizes.most_common(1)[0][0] if sizes else 0.0))
                buf, sizes = "", Counter()
    if buf:
        lines.append((buf, sizes.most_common(1)[0][0] if sizes else 0.0))
    return lines


_PAGE_NUMBER_HINT = re.compile(r"(\bpage\b|\bp\.\s*#|صفحة|^[-\s#/|]+$|\b# of #\b|# / #)", re.IGNORECASE)


def _furniture_key(text: str) -> str:
    """Identity of a header/footer line. Numbers are ignored only when the line looks like page
    numbering ("page 3", "3 / 47", "- 3 -"); otherwise "1. Category 1" and "2. Category 2"
    (real headings at the top of consecutive pages) would be mistaken for a running header."""
    masked = re.sub(r"\d+", "#", text)
    return masked if _PAGE_NUMBER_HINT.search(masked) else text


def _page_furniture(pages: list[list[tuple[str, float]]]) -> set[str]:
    """Running headers / footers: the same line at the top or bottom of most pages."""
    if len(pages) < 3:
        return set()
    seen: Counter[str] = Counter()
    for lines in pages:
        texts = [t.strip() for t, _ in lines if t.strip()]
        edges = texts[:2] + texts[-2:]  # only the top and bottom of a page can be header/footer
        seen.update({_furniture_key(text) for text in edges})
    threshold = max(3, len(pages) // 2)
    return {key for key, count in seen.items() if count >= threshold}


def _strip_furniture(lines: list[tuple[str, float]], furniture: set[str]) -> list[tuple[str, float]]:
    if not furniture:
        return lines
    idx = [i for i, (t, _) in enumerate(lines) if t.strip()]
    edges = set(idx[:2] + idx[-2:])
    return [(t, s) for i, (t, s) in enumerate(lines) if i not in edges or _furniture_key(t.strip()) not in furniture]


def _structure_pdf(pages: list[list[tuple[str, float]]]) -> tuple[str, int]:
    """Turn lines into markdown: larger-than-body font -> heading levels; fallback: "5.1 Title"."""
    furniture = _page_furniture(pages)
    pages = [_strip_furniture(lines, furniture) for lines in pages]
    weights: Counter[float] = Counter()
    for lines in pages:
        for text, size in lines:
            weights[size] += len(text.strip())
    body = weights.most_common(1)[0][0] if weights else 0.0
    heading_sizes = sorted({s for s in weights if body and s >= body * 1.12}, reverse=True)[:4]
    level_of = {s: i + 1 for i, s in enumerate(heading_sizes)}
    out: list[str] = []
    headings = 0
    last_heading: tuple[int, int] | None = None  # (index in out, level) of the heading just emitted
    for lines in pages:
        for raw, size in lines:
            text = _repair_rtl_punctuation(raw.strip())
            if not text:
                continue
            if size in level_of and len(text) <= 140:
                level = level_of[size]
                if last_heading is not None and last_heading[1] == level:
                    # A long heading wrapped onto the next line: same size, nothing in between.
                    out[last_heading[0]] = f"{out[last_heading[0]]} {text}"
                    continue
                out.extend(["", f"{'#' * level} {text}", ""])
                last_heading = (len(out) - 2, level)
                headings += 1
                continue
            last_heading = None
            m = _NUMBERED_HEADING.match(text)
            if not heading_sizes and m and not text.endswith((".", ":", "؛", "،")):
                out.extend(["", f"{'#' * min(4, m.group(1).count('.') + 1)} {text}", ""])
                headings += 1
                continue
            out.append(text)
        out.append("")  # page boundary ends a paragraph
    return "\n".join(_join_wrapped(out)), headings


_LEADING_RTL_PUNCT = re.compile("^([.!:،؛]+)\\s*(?=[؀-ۿ])")


def _repair_rtl_punctuation(text: str) -> str:
    """PDF text is stored in visual order: the final period of a right-to-left sentence is
    extracted at the *start* of the line (".جملة"). Move such leading punctuation to the end.
    (Digit runs inside Arabic sentences can also be displaced; that is not repaired here.)"""
    m = _LEADING_RTL_PUNCT.match(text)
    return f"{text[m.end() :]}{m.group(1)}" if m else text


def _join_wrapped(lines: list[str]) -> list[str]:
    """Re-join lines that a PDF wrapped mid-sentence inside a paragraph."""
    joined: list[str] = []
    for line in lines:
        if (
            joined
            and line
            and joined[-1]
            and not joined[-1].startswith("#")
            and not line.startswith(("#", "- "))
            and not re.match(r"^[A-Z][A-Za-z /&()-]{1,40}:", line)  # "Scope:" style labels start a line
            and not joined[-1].endswith((".", ":", "?", "!", "؟", "؛"))
        ):
            joined[-1] = f"{joined[-1]} {line}"
        else:
            joined.append(line)
    return joined


# ---------------------------------------------------------------------------------------- DOCX


def _extract_docx(data: bytes) -> ExtractedDocument:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                raise ExtractionError("unsupported_type", "ZIP file is not a Word (.docx) document")
            if sum(i.file_size for i in zf.infolist()) > _MAX_DOCX_UNCOMPRESSED:
                raise ExtractionError("too_large", "the DOCX expands to an excessive size")
    except zipfile.BadZipFile as exc:
        raise ExtractionError("corrupted", "the DOCX archive is damaged") from exc

    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several lxml / KeyError / ValueError types
        raise ExtractionError("corrupted", f"the DOCX could not be parsed ({type(exc).__name__})") from exc
    out: list[str] = []
    headings = 0
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            level = _docx_heading_level(style)
            if level:
                out.extend(["", f"{'#' * level} {text}", ""])
                headings += 1
            elif "List" in style or child.find(f"{qn('w:pPr')}/{qn('w:numPr')}") is not None:
                out.append(f"- {text}")
            else:
                out.extend([text, ""])
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            for row in table.rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = " ".join(cell.text.split())
                    if value and (not cells or cells[-1] != value):  # merged cells repeat their text
                        cells.append(value)
                if cells:
                    out.append(" | ".join(cells))
            out.append("")
    title = (document.core_properties.title or "").strip() or None
    return ExtractedDocument(text="\n".join(out), format="docx", title=title, headings=headings)


def _docx_heading_level(style: str) -> int:
    if style == "Title":
        return 1
    m = re.match(r"^Heading (\d)$", style)
    return min(6, int(m.group(1))) if m else 0


# ----------------------------------------------------------------------------------------- TXT


def _extract_txt(data: bytes) -> ExtractedDocument:
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ExtractionError("unsupported_type", "the file looks binary, not text")
    text: str | None = None
    for bom, encoding in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError as exc:
                raise ExtractionError("corrupted", f"text is not valid {encoding}") from exc
            break
    if text is None:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ExtractionError("corrupted", "text files must be UTF-8 encoded") from exc
    headings = sum(1 for line in text.splitlines() if re.match(r"^#{1,6}\s", line))
    return ExtractedDocument(text=text, format="txt", headings=headings)
