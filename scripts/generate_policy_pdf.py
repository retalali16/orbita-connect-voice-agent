"""Generate the SYNTHETIC demo policy knowledge base: PDF + Markdown/TXT + manifest, then verify.

    python -m scripts.generate_policy_pdf                       # defaults below
    python -m scripts.generate_policy_pdf --company "Acme Demo" # configurable fictional name

Source of truth: ``data/seed/policies/source/policies.json`` (edit it, then re-run). Outputs in
``data/seed/policies/``:

* ``synthetic_policy_kb.pdf``  - the document to upload (``POST /admin/kb/files``)
* ``synthetic_policy_kb.txt``  - the same content as Markdown text (``POST /admin/kb/documents``)
* ``manifest.json``            - ids, version, hashes, intended Blob paths, verification results

Verification is executed, not assumed: the PDF is re-read with the application's own extractor
(``app.retrieval.document_extraction``) and chunked with the production chunker; every policy id
and category heading must be found, otherwise the script exits non-zero.

Arabic text is shaped with HarfBuzz (fpdf2 text shaping) using a TrueType font that contains
Arabic glyphs (Tahoma on Windows, DejaVu Sans / Noto on Linux; override with --font/--font-bold).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "seed" / "policies" / "source" / "policies.json"
OUT = ROOT / "data" / "seed" / "policies"
PDF_NAME = "synthetic_policy_kb.pdf"
TXT_NAME = "synthetic_policy_kb.txt"
AR_NAME = "synthetic_policy_summary_ar.txt"
AR_SOURCE = ROOT / "data" / "seed" / "policies" / "source" / "policy_summary_ar.md"
FONT_CANDIDATES = [
    (r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\tahomabd.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
]
FIELDS = [
    ("scope", "Scope"),
    ("eligibility", "Eligibility conditions"),
    ("required_information", "Required customer information"),
    ("steps", "Steps and procedure"),
    ("time_limits", "Time limits"),
    ("fees", "Fees and financial conditions"),
    ("exceptions", "Exceptions"),
    ("supporting_documents", "Required supporting documents"),
    ("escalation", "Escalation conditions"),
]
_ARABIC = re.compile("[\u0600-\u06ff]")


def load(company: str) -> dict[str, Any]:
    raw = SOURCE.read_text(encoding="utf-8").replace("{company}", company)
    return json.loads(raw)


def policies(data: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return [(cat, pol) for cat in data["categories"] for pol in cat["policies"]]


# -------------------------------------------------------------------------------- Markdown


def to_markdown(data: dict[str, Any]) -> str:
    doc, notice = data["document"], data["synthetic_notice"]
    out = [
        f"# {doc['title']}",
        "",
        f"{notice}.",
        "",
        doc["purpose"],
        "",
        f"Document ID: {doc['document_id']}. Version {doc['version']}. Effective date {doc['effective_date']}.",
        "",
        "## Conventions used in this document",
        "",
        *[f"- {c}" for c in data["conventions"]],
        "",
    ]
    for cat in data["categories"]:
        out += [f"## {cat['number']}. {cat['title']}", "", cat["intro"], ""]
        for i, pol in enumerate(cat["policies"], 1):
            out += [f"### {cat['number']}.{i} {pol['id']} — {pol['title']}", ""]
            related = ", ".join(pol["related"]) or "none"
            out += [
                f"Policy ID: {pol['id']}. Version {pol['version']}. Effective date {pol['effective_date']}. "
                f"Related policies: {related}.",
                "",
            ]
            for key, label in FIELDS:
                value = pol.get(key)
                if not value:
                    continue
                if isinstance(value, str):
                    out += [f"{label}: {value}", ""]
                else:
                    out += [f"{label}:", *[f"- {v}" for v in value], ""]
            if pol["examples_en"]:
                out += ["Example customer questions (English):", *[f"- {q}" for q in pol["examples_en"]], ""]
            if pol["examples_ar"]:
                out += ["Example customer questions (Egyptian Arabic):", *[f"- {q}" for q in pol["examples_ar"]], ""]
    out += [f"{notice}. End of document.", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------------------- PDF


def build_pdf(data: dict[str, Any], font: str, font_bold: str, path: Path) -> int:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    doc, notice = data["document"], data["synthetic_notice"]

    class PolicyPdf(FPDF):  # type: ignore[misc]
        def footer(self) -> None:
            self.set_y(-12)
            self.set_font("Body", size=8)
            self.set_text_color(150, 30, 30)
            self.cell(0, 6, f"{notice} - page {self.page_no()}", align="C")
            self.set_text_color(0, 0, 0)

    pdf = PolicyPdf(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_font("Body", "", font)
    pdf.add_font("Body", "B", font_bold)
    pdf.set_text_shaping(True)
    pdf.set_title(doc["title"])
    pdf.set_author("Synthetic demo data generator (scripts/generate_policy_pdf.py)")
    pdf.set_subject(notice)
    pdf.set_keywords("synthetic, demo, test data, not real policy")
    pdf.set_creation_date(datetime(2026, 1, 15, tzinfo=UTC))
    nl = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT}

    def para(text: str, size: float = 10, style: str = "", h: float = 5.2, gap: float = 1.2) -> None:
        pdf.set_font("Body", style, size)
        rtl = bool(_ARABIC.search(text)) and not re.search(r"[A-Za-z]{4,}", text)
        pdf.multi_cell(0, h, text, align="R" if rtl else "L", **nl)
        if gap:
            pdf.ln(gap)

    def bullets(items: list[str]) -> None:
        for item in items:
            para(f"- {item}", gap=0.4)
        pdf.ln(1)

    # --- cover
    pdf.add_page()
    pdf.ln(20)
    para(doc["title"], size=22, style="B", h=10, gap=6)
    pdf.set_fill_color(253, 236, 234)
    pdf.set_draw_color(176, 32, 32)
    pdf.set_text_color(150, 20, 20)
    pdf.set_font("Body", "B", 14)
    pdf.multi_cell(0, 9, notice, border=1, align="C", fill=True, **nl)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(6)
    para(doc["purpose"], size=11, h=6)
    para(
        f"Document ID: {doc['document_id']}. Version {doc['version']}. Effective date {doc['effective_date']}. "
        f"Currency: {doc['currency']}. Policies: {len(policies(data))}. Categories: {len(data['categories'])}.",
        size=11,
        h=6,
    )
    para("Conventions used in this document", size=16, style="B", h=8, gap=2)
    bullets(data["conventions"])

    # --- table of contents
    pdf.add_page()
    para("Contents", size=16, style="B", h=8, gap=2)
    for cat in data["categories"]:
        ids = ", ".join(p["id"] for p in cat["policies"])
        para(f"{cat['number']}. {cat['title']}: {ids}.", size=10, gap=0.6)

    # --- policies
    for cat in data["categories"]:
        pdf.add_page()
        para(f"{cat['number']}. {cat['title']}", size=16, style="B", h=8, gap=2)
        para(cat["intro"])
        for i, pol in enumerate(cat["policies"], 1):
            if pdf.get_y() > 235:
                pdf.add_page()
            pdf.ln(2)
            para(f"{cat['number']}.{i} {pol['id']} — {pol['title']}", size=13, style="B", h=6.5, gap=1)
            related = ", ".join(pol["related"]) or "none"
            para(
                f"Policy ID: {pol['id']}. Version {pol['version']}. Effective date {pol['effective_date']}. "
                f"Related policies: {related}.",
                size=10,
            )
            for key, label in FIELDS:
                value = pol.get(key)
                if not value:
                    continue
                if isinstance(value, str):
                    para(f"{label}: {value}")
                else:
                    para(f"{label}:", style="B", gap=0.4)
                    bullets(value)
            if pol["examples_en"]:
                para("Example customer questions (English):", style="B", gap=0.4)
                bullets(pol["examples_en"])
            if pol["examples_ar"]:
                para("Example customer questions (Egyptian Arabic):", style="B", gap=0.4)
                for q in pol["examples_ar"]:
                    para(q, gap=0.4)
                pdf.ln(1)
    pdf.ln(4)
    para(f"{notice}. End of document.", style="B")
    pdf.output(str(path))
    return int(pdf.pages_count)


# ------------------------------------------------------------------------------- verification


def verify(data: dict[str, Any], pdf_path: Path) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    from app.core.config import SearchSettings
    from app.retrieval.document_extraction import extract_document
    from app.retrieval.indexing import DEFAULT_POLICY_ID, chunk_document

    raw = pdf_path.read_bytes()
    extracted = extract_document(pdf_path.name, "application/pdf", raw, 20 * 1024 * 1024)
    s = SearchSettings()
    chunks = chunk_document(extracted.text, s.chunk_chars, s.chunk_overlap_chars)
    expected_ids = [p["id"] for _, p in policies(data)]
    text = extracted.text
    missing_ids = [pid for pid in expected_ids if pid not in text]
    missing_categories = [c["title"] for c in data["categories"] if c["title"] not in text]
    sections_with_ids = {pid for c in chunks for pid in DEFAULT_POLICY_ID.findall(c.section)}
    policy_sections_missing = [pid for pid in expected_ids if pid not in sections_with_ids]
    arabic_samples = [q for _, p in policies(data) for q in p["examples_ar"] if not re.search(r"[A-Za-z]", q)]
    arabic_found = sum(1 for q in arabic_samples if q in text)
    result = {
        "verified_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "extractor": "app.retrieval.document_extraction.extract_document (pypdf)",
        "pages": extracted.pages,
        "extracted_chars": len(text),
        "headings_detected": extracted.headings,
        "chunks": len(chunks),
        "chunk_chars_setting": s.chunk_chars,
        "policy_ids_expected": len(expected_ids),
        "policy_ids_missing_in_text": missing_ids,
        "categories_missing_in_text": missing_categories,
        "policies_without_own_section": policy_sections_missing,
        "pure_arabic_examples": len(arabic_samples),
        "pure_arabic_examples_extracted_verbatim": arabic_found,
        "synthetic_notice_present": data["synthetic_notice"] in text,
        "ok": not missing_ids
        and not missing_categories
        and not policy_sections_missing
        and data["synthetic_notice"] in text,
    }
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company", default=None, help="fictional company name (default from policies.json)")
    parser.add_argument("--font", default=None, help="TrueType font with Latin + Arabic glyphs")
    parser.add_argument("--font-bold", default=None)
    args = parser.parse_args()

    base = json.loads(SOURCE.read_text(encoding="utf-8"))
    company = args.company or base["document"]["default_company"]
    data = load(company)
    font, font_bold = args.font, args.font_bold
    if not font:
        for regular, bold in FONT_CANDIDATES:
            if Path(regular).exists():
                font, font_bold = regular, bold if Path(bold).exists() else regular
                break
    if not font:
        print("no font with Arabic glyphs found; pass --font", file=sys.stderr)
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path, txt_path = OUT / PDF_NAME, OUT / TXT_NAME
    txt_path.write_text(to_markdown(data), encoding="utf-8", newline="\n")
    ar_path = OUT / AR_NAME
    ar_text = AR_SOURCE.read_text(encoding="utf-8")
    ar_path.write_text(ar_text, encoding="utf-8", newline="\n")
    ar_ids = sorted(set(re.findall(r"POL-[A-Z]{2,6}-\d{2,4}", ar_text)))
    unknown_ar_ids = [pid for pid in ar_ids if pid not in {p["id"] for _, p in policies(data)}]
    pages = build_pdf(data, font, font_bold or font, pdf_path)
    check = verify(data, pdf_path)

    doc = data["document"]
    pdf_sha = sha256(pdf_path)
    manifest = {
        "synthetic": True,
        "notice": data["synthetic_notice"],
        "document_id": doc["document_id"],
        "title": doc["title"],
        "company": company,
        "company_is_fictional": True,
        "language": doc["language"],
        "contains_arabic_examples": True,
        "version": doc["version"],
        "effective_date": doc["effective_date"],
        "categories": len(data["categories"]),
        "policies": len(policies(data)),
        "policy_ids": [p["id"] for _, p in policies(data)],
        "source_of_truth": "data/seed/policies/source/policies.json",
        "generator": "python -m scripts.generate_policy_pdf",
        "files": [
            {
                "file": PDF_NAME,
                "format": "application/pdf",
                "bytes": pdf_path.stat().st_size,
                "sha256": pdf_sha,
                "pages": pages,
                "upload_api": "POST /admin/kb/files (multipart: file, document_id, title, language, version)",
                "blob_path_written_by_upload_api": f"knowledge-documents/{doc['document_id']}/{pdf_sha[:12]}.pdf",
                "blob_archive_path": f"seed-data/policies/{doc['document_id']}/{doc['version']}/{PDF_NAME}",
            },
            {
                "file": TXT_NAME,
                "format": "text/markdown; charset=utf-8",
                "bytes": txt_path.stat().st_size,
                "sha256": sha256(txt_path),
                "upload_api": "POST /admin/kb/documents (JSON: document_id, title, text, language, version)",
                "blob_archive_path": f"seed-data/policies/{doc['document_id']}/{doc['version']}/{TXT_NAME}",
            },
            {
                "file": AR_NAME,
                "document_id": f"{doc['document_id']}-ar",
                "title": "ملخص سياسات خدمة العملاء (بيانات تجريبية)",
                "language": "ar",
                "format": "text/markdown; charset=utf-8",
                "bytes": ar_path.stat().st_size,
                "sha256": sha256(ar_path),
                "policy_ids": ar_ids,
                "policy_ids_not_in_english_document": unknown_ar_ids,
                "note": "Arabic summary of key policies (same ids and figures as the English document); used for "
                "English-question-against-Arabic-document retrieval tests. The company name is fixed in Arabic.",
                "upload_api": "POST /admin/kb/files (multipart, language=ar) or POST /admin/kb/documents",
                "blob_archive_path": f"seed-data/policies/{doc['document_id']}/{doc['version']}/{AR_NAME}",
            },
            {
                "file": "source/policies.json",
                "format": "application/json",
                "bytes": SOURCE.stat().st_size,
                "sha256": sha256(SOURCE),
                "blob_archive_path": f"seed-data/policies/{doc['document_id']}/{doc['version']}/policies.json",
            },
        ],
        "index_metadata": {
            "document_id": doc["document_id"],
            "language": doc["language"],
            "version": doc["version"],
            "note": "Use the same document_id for every re-upload: unchanged chunks are not re-embedded and "
            "removed chunks are deleted from the index.",
        },
        "verification": check,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: manifest[k] for k in ("document_id", "policies", "categories")} | {"verification": check},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if check["ok"] and not unknown_ar_ids else 1


if __name__ == "__main__":
    sys.exit(main())
