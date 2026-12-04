"""PDF / DOCX / TXT extraction for knowledge-base uploads, using real files generated in the test
(fpdf2, pypdf, python-docx) and the generated synthetic policy PDF in data/seed/policies."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from app.retrieval.document_extraction import ExtractionError, extract_document
from app.retrieval.indexing import DEFAULT_POLICY_ID, KnowledgeIndexer, chunk_document
from tests.unit.test_rag_grounding import FakeSearch
from tests.unit.test_tools_and_retrieval import embedding_service

ROOT = Path(__file__).resolve().parents[2]
SEED_PDF = ROOT / "data" / "seed" / "policies" / "synthetic_policy_kb.pdf"
MB = 1024 * 1024
FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


def _font() -> Path:
    for f in FONT_CANDIDATES:
        if f.exists():
            return f
    pytest.skip("no TrueType font with Arabic glyphs available to build a test PDF")
    raise AssertionError


def make_pdf(pages: int = 3, encrypt: str | None = None, arabic: bool = True) -> bytes:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    class Pdf(FPDF):  # type: ignore[misc]
        def footer(self) -> None:
            self.set_y(-12)
            self.set_font("F", size=8)
            self.cell(0, 6, f"Running footer - page {self.page_no()}", align="C")

    pdf = Pdf()
    pdf.add_font("F", "", str(_font()))
    pdf.set_text_shaping(True)
    nl = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT}
    for i in range(1, pages + 1):
        pdf.add_page()
        pdf.set_font("F", size=16)
        pdf.multi_cell(0, 8, f"{i}. Category {i}", **nl)
        pdf.set_font("F", size=13)
        pdf.multi_cell(0, 7, f"{i}.1 POL-TST-00{i} — Test policy {i}", **nl)
        pdf.set_font("F", size=10)
        pdf.multi_cell(
            0,
            5,
            f"Scope: test scope {i}. Refunds are processed within {i + 6} business days after the "
            "item passes inspection and the customer receives an SMS.",
            **nl,
        )
        if arabic:  # differs per page and is not the last line (identical edge lines are page furniture)
            pdf.multi_cell(
                0, 5, ["إيه شروط استرجاع الفلوس؟", "ممكن ألغي الطلب؟", "الشحن بكام؟"][(i - 1) % 3], align="R", **nl
            )
        pdf.multi_cell(0, 5, "- First step of the procedure.", **nl)
    if encrypt:
        pdf.set_encryption(owner_password="owner", user_password=encrypt)
    return bytes(pdf.output())


def make_docx(title: str = "Returns Policy") -> bytes:
    import docx

    d = docx.Document()
    d.core_properties.title = title
    d.add_heading("Returns", level=1)
    d.add_paragraph("Items can be returned within 14 calendar days of delivery.")
    d.add_heading("POL-RET-002 Opened items", level=2)
    d.add_paragraph("Restocking fee of 10 percent, minimum EGP 150.", style="List Bullet")
    d.add_paragraph("ممكن ترجع المنتج لو مفتوح بشرط يكون سليم.")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Plan", "Fee"
    table.cell(1, 0).text, table.cell(1, 1).text = "Annual", "EGP 150"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------------- PDF


def test_pdf_headings_lists_arabic_and_running_footer() -> None:
    doc = extract_document("policy.pdf", "application/pdf", make_pdf(), 10 * MB)
    assert doc.format == "pdf" and doc.pages == 3 and doc.headings == 6
    assert "## 2.1 POL-TST-002 — Test policy 2" in doc.text and "# 2. Category 2" in doc.text
    assert "Running footer" not in doc.text  # page furniture removed
    assert "إيه شروط استرجاع الفلوس؟" in doc.text  # shaped Arabic extracted in logical order
    assert "within 9 business days after the item passes inspection" in doc.text  # wrapped lines re-joined
    sections = {c.section for c in chunk_document(doc.text, 1200, 150)}
    assert "1. Category 1 > 1.1 POL-TST-001 — Test policy 1" in sections


def test_password_protected_pdf_is_rejected() -> None:
    with pytest.raises(ExtractionError) as err:
        extract_document("secret.pdf", None, make_pdf(1, encrypt="user-secret"), 10 * MB)
    assert err.value.code == "encrypted"


def test_owner_password_only_pdf_is_readable() -> None:
    doc = extract_document("open.pdf", None, make_pdf(1, encrypt=""), 10 * MB)
    assert "POL-TST-001" in doc.text


@pytest.mark.parametrize(
    ("name", "data", "code"),
    [
        ("broken.pdf", b"%PDF-1.7\n1 0 obj << /Type /Catalog >>\nthis is not a pdf", "corrupted"),
        ("empty.pdf", b"", "empty_file"),
        ("policy.txt", b"%PDF-1.4 pretend", "unsupported_type"),  # extension / content mismatch
        ("legacy.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100, "unsupported_type"),
        ("locked.docx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100, "encrypted"),
        ("image.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, "unsupported_type"),
        ("binary.txt", b"abc\x00\x01\x02" * 20, "unsupported_type"),
        (
            "latin1.txt",
            "Rückerstattung innerhalb von 14 Tagen möglich, siehe Bedingungen.".encode("latin-1"),
            "corrupted",
        ),
    ],
)
def test_invalid_files_are_rejected_with_codes(name: str, data: bytes, code: str) -> None:
    with pytest.raises(ExtractionError) as err:
        extract_document(name, None, data, 10 * MB)
    assert err.value.code == code


def test_scanned_pdf_without_text_is_rejected_not_indexed_empty() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.rect(20, 20, 100, 100, style="F")  # image-like page, no text layer
    with pytest.raises(ExtractionError) as err:
        extract_document("scan.pdf", None, bytes(pdf.output()), 10 * MB)
    assert err.value.code == "no_text" and "OCR" in str(err.value)


def test_size_limit() -> None:
    with pytest.raises(ExtractionError) as err:
        extract_document("big.txt", None, b"a" * (MB + 1), MB)
    assert err.value.code == "too_large"


# ---------------------------------------------------------------------------------- DOCX


def test_docx_structure_title_lists_tables_and_arabic() -> None:
    doc = extract_document("returns.docx", None, make_docx(), 10 * MB)
    assert doc.format == "docx" and doc.title == "Returns Policy" and doc.headings == 2
    assert "# Returns" in doc.text and "## POL-RET-002 Opened items" in doc.text
    assert "- Restocking fee of 10 percent, minimum EGP 150." in doc.text
    assert "Annual | EGP 150" in doc.text and "ممكن ترجع المنتج لو مفتوح بشرط يكون سليم." in doc.text


def test_non_word_zip_and_damaged_docx() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "not a word document")
    with pytest.raises(ExtractionError) as err:
        extract_document("x.docx", None, buf.getvalue(), 10 * MB)
    assert err.value.code == "unsupported_type"
    with pytest.raises(ExtractionError) as err:
        extract_document("x.docx", None, make_docx()[:400], 10 * MB)
    assert err.value.code == "corrupted"


# ----------------------------------------------------------------------------------- TXT


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_text_encodings(encoding: str) -> None:
    text = "# سياسة الاسترجاع\n\nيحق للعميل الإرجاع خلال 14 يوم من الاستلام بشرط أن يكون المنتج سليمًا."
    doc = extract_document("policy.txt", "text/plain", text.encode(encoding), 10 * MB)
    assert doc.text.startswith("# سياسة الاسترجاع") and doc.headings == 1


# ------------------------------------------------------------------- generated seed policy PDF


@pytest.mark.skipif(not SEED_PDF.exists(), reason="run python -m scripts.generate_policy_pdf first")
async def test_generated_policy_pdf_extracts_and_indexes_every_policy() -> None:
    import json

    source = json.loads((ROOT / "data/seed/policies/source/policies.json").read_text(encoding="utf-8"))
    expected = [p["id"] for c in source["categories"] for p in c["policies"]]
    doc = extract_document(SEED_PDF.name, "application/pdf", SEED_PDF.read_bytes(), 20 * MB)
    assert "SYNTHETIC DEMO POLICY DATA — NOT REAL COMPANY POLICY" in doc.text
    chunks = chunk_document(doc.text, 1200, 150)
    defined = {DEFAULT_POLICY_ID.findall(c.section)[-1] for c in chunks if DEFAULT_POLICY_ID.findall(c.section)}
    assert defined == set(expected) and len(expected) >= 60
    svc, api = embedding_service()
    search = FakeSearch()
    indexer = KnowledgeIndexer(search, svc, 1200, 150)
    first = await indexer.ingest("synthetic-policy-kb", "KB", doc.text, "en", "blob://kb", version="1.0.0")
    assert first.chunks == len(chunks) and first.embedded == first.chunks and first.sections >= len(expected)
    assert {pid for d in search.docs.values() for pid in d["policy_ids"]} >= set(expected)
    again = await indexer.ingest("synthetic-policy-kb", "KB", doc.text, "en", "blob://kb", version="1.0.0")
    assert again.embedded == 0 and again.unchanged == again.chunks and again.deleted == 0  # idempotent
