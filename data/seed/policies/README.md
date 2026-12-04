# Synthetic policy knowledge base (telecom + devices)

> **SYNTHETIC DEMO POLICY DATA — NOT REAL COMPANY POLICY.**
> "Orbita Connect" (أوربيتا كونكت) and "InstaSplit" are fictional. Every rule, price, time limit
> and identifier is invented for testing the RAG pipeline. Do not present it to real customers.

The fictional operator sells **home internet packages** (quota + speed), **postpaid mobile
lines** and **devices** (phones, laptops, tablets, routers, accessories).

| File | What it is |
|---|---|
| `synthetic_policy_kb.pdf` | 47-page PDF, 20 categories, **66 policies** (`POL-XXX-NNN`), English with Egyptian Arabic example questions |
| `synthetic_policy_kb.txt` | the same content as Markdown text (for `POST /admin/kb/documents`) |
| `synthetic_policy_summary_ar.txt` | Arabic summary of 15 key policies, same ids and figures – second document |
| `source/policies.json` | **source of truth**; edit this and regenerate |
| `source/policy_summary_ar.md` | source of the Arabic summary |
| `manifest.json` | ids, version, sha256, intended Blob paths, extraction verification |

Categories: general service · packages, lines, devices, coverage · fee table, add-ons, invoices,
late payment / suspension, invoice disputes · payment methods, failures, auto-pay, installments ·
refunds and account credit · device returns · cancellation, contract and early termination
fee, cooling-off, router return · device delivery · delayed/missing orders · warranty and
routers · complaints · SIM, ownership transfer, moving · identity verification · quota renewal
and package changes · installation and technician appointments · escalation · outages,
compensation, troubleshooting, slow speed, visit fees · privacy · special cases · FAQ and "not
answered" topics.

## Key figures (single source; the tests check every other place uses the same values)

| Item | Value | Policy |
|---|---|---|
| Home 140 / 250 / 400 | 140 GB 30 Mbps EGP 260 · 250 GB 50 Mbps EGP 420 · 400 GB 70 Mbps EGP 610 | POL-PKG-001 |
| Speed after quota | 256 Kbps | POL-PKG-001 |
| Invoice | issued 1st, due 15th; late fee EGP 50 on the 16th; suspension on the 25th; reconnection fee EGP 50 within 24 h | POL-BIL-001/002 |
| Outage | ≥ 4 h continuous; credit 1 day of price per full 24 h; max 1 month; > 7 days → cancel without fee | POL-OUT-001/002 |
| Contract | 12 months; early termination EGP 50 × remaining months, max EGP 500 | POL-CAN-002 |
| Router | return within 14 days of cancellation, else EGP 900 | POL-RTR-002 |
| One-time fees | installation 150, move 150, customer-side visit 150, SIM 30, ownership 50, extra package change 25, late reschedule 50, no-show 100 | POL-PRC-002 |
| Refunds | card 7–10 business days, wallet 24 h, bank 5–7 business days | POL-REF-001 |
| Devices | return 14 days; opened 10 %, min EGP 150; warranty 12 months (6 for accessories) | POL-DEV-001/002, POL-WAR-001 |

## Regenerate

```bash
python -m scripts.generate_policy_pdf                       # default fictional name
python -m scripts.generate_policy_pdf --company "Demo Telecom"
```

The generator re-reads the PDF with the application's extractor and chunker and fails unless
every policy id and category is found and every policy has its own section. Logical
consistency (fee table vs. policies, FAQ vs. cited policies, Arabic summary vs. English) is
checked by `tests/unit/test_seed_datasets.py`.

## Make it searchable (index ingestion)

Uploading to Blob Storage alone does **not** index a document. Use the ingestion API (it also
stores the original in `knowledge-documents/<document_id>/`):

```bash
curl -X POST https://<host>/admin/kb/files -H "X-Admin-Key: $ADMIN_KEY" \
     -F file=@data/seed/policies/synthetic_policy_kb.pdf \
     -F document_id=synthetic-policy-kb -F language=en -F version=2.0.0

curl -X POST https://<host>/admin/kb/files -H "X-Admin-Key: $ADMIN_KEY" \
     -F file=@data/seed/policies/synthetic_policy_summary_ar.txt \
     -F document_id=synthetic-policy-kb-ar -F language=ar -F version=2.0.0 \
     -F "title=ملخص سياسات خدمة العملاء (بيانات تجريبية)"
```

Re-uploading with the same `document_id` re-embeds only changed chunks and deletes removed ones
(if the previous retail demo version was indexed, re-uploading replaces it).

## Archive the source files (optional)

```bash
python -m scripts.upload_seed_to_blob --only policies
# -> seed-data/policies/synthetic-policy-kb/2.0.0/{pdf, txt, ar txt, policies.json, manifest.json, README.md}
```

## Known extraction limits (measured)

88 of 95 pure-Arabic example questions are extracted verbatim. Lines mixing Arabic with Latin
words or digits can have their runs reordered by PDF visual order (words are kept). The TXT
versions do not have this issue.
