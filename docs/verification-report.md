# Implementation and verification report

Status legend: **Implemented and locally tested** · **Implemented and live Azure verified** ·
**Generated and locally validated** · **Implemented but not yet verified** · **Blocked by missing
Azure configuration** · **Not implemented**.

> No live Azure resource was reachable or configured in this environment (no `.env`, no Azure
> environment variables). **Nothing in this report is "live Azure verified".** Every Azure
> dependency is exercised only through in-memory fakes that record the exact requests the
> production code sends (labelled *fake*), or not at all. Local emulators: Redis 7.4 and Azurite.

---

## Part A — RAG, hybrid search, policy grounding, uploads and synthetic data (2026-11-06)

### 1. Initial implementation assessment (before this change, verified by reading code and tests)

| Area | Found | Gap |
|---|---|---|
| Embeddings | `EmbeddingService` with dimension probe, LRU+Redis cache, retries | API version, timeouts not configurable; Foundry Target URI / project endpoint not handled; no per-model dimension limits; "deployment not found" not distinguished |
| Index | `content` (standard analyzer), vector, title; semantic config optional | no Arabic/English analyzers, no sections/policy ids/version metadata, no in-place upgrade |
| Retrieval | one hybrid request, `top = SEARCH_TOP_K` (4), `knn` 20, semantic query when configured | candidate set = final set; semantic usage never verified from responses; no fallback if the tier rejects semantic; no exact-id handling; no source/conflict checks |
| Arabic | none in retrieval (only `lexicon.normalize_text` for intents) | no index/query normalization |
| `search_kb` | confidence gate, `found:false` + KB-miss counter, 3 passages | evidence not handed to any validator; escalation only *suggested* to the LLM; misses double-counted when the same question was searched twice |
| Grounding | system prompt rule only; `OutputValidator` checked ticket refs / transfer / ticket claims | **policy answers were not enforced** – the model could answer from general knowledge |
| Upload API | JSON text only | no PDF/DOCX/TXT |
| Tickets | `customers`, `calls`, `tickets` (statuses open/in_progress/resolved/closed; priorities normal/high), lookup by HMAC phone hash, `for_customer` = open + 5 recent resolved, `match_ticket` lexical + optional semantic | ticket notes not shown to the LLM; no seed data |
| Tests | 110 passing, but **1 failing in the full run**: a unit test mutated the shared `create_ticket` SPEC (`timeout_s=0.05`) and leaked it into later e2e tests | fixed (§18) |

### 2. Files and components changed

* **New:** `app/retrieval/text_normalization.py`, `app/retrieval/document_extraction.py`,
  `app/llm/grounding.py`, `app/database/seed_import.py`, `scripts/generate_policy_pdf.py`,
  `scripts/generate_ticket_dataset.py`, `scripts/seed_historical_tickets.py`,
  `scripts/upload_seed_to_blob.py`, `scripts/evaluate_retrieval.py`, `data/seed/**`, tests
  (`tests/unit/test_rag_grounding.py`, `test_document_extraction.py`, `test_seed_datasets.py`,
  `tests/integration/test_kb_upload_api.py`, `test_seed_import.py`, `test_startup_validation.py`,
  `tests/e2e/test_policy_grounding.py`).
* **Changed:** `app/core/config.py` (new settings, defaults of existing ones kept except
  `SEARCH_KNN` 20→50), `app/core/lifecycle.py` (validated embedding build, index upgrade report,
  analyzer/semantic verification entries), `app/core/security.py` (wrapper-tag / role-marker
  neutralization, `find_injection_phrases`), `app/retrieval/embeddings.py`, `indexing.py`,
  `retriever.py`, `app/tools/search_kb.py`, `app/tools/context.py`, `app/llm/output_validator.py`,
  `app/llm/prompts.py`, `app/llm/context_manager.py`, `app/orchestrator/conversation_manager.py`,
  `turn_manager.py`, `engine.py`, `app/intelligence/escalation.py`,
  `app/database/repositories/tickets.py`, `app/storage/blob_client.py`,
  `app/api/routes/admin.py`, `health.py`, `requirements*.txt`, `infra/bicep/main.bicep`
  (`seed-data` container), docs, `.env.example`.
* Existing APIs are unchanged; responses only gained fields. `TicketView` gained optional
  `priority` / `notes` (positional construction still works).

### 3. Embedding model and deployment configuration — *Implemented and locally tested; live: Blocked*

Configurable via `AZURE_OPENAI_EMBEDDING_{ENDPOINT,DEPLOYMENT,API_VERSION,MODEL,DIMENSIONS,
API_KEY,TIMEOUT_S,QUERY_TIMEOUT_S,MAX_ATTEMPTS}` (`docs/environment.md`). Supports
`text-embedding-3-large` (≤3072) and `text-embedding-3-small` (≤1536) – and `ada-002` (fixed
1536). The deployment name is never derived from the model name. The endpoint may be the
resource URL or the Foundry **Target URI**; a Target URI is reduced to its base and its
deployment segment must equal `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`; a Foundry *project* endpoint
is rejected. One `EmbeddingService` (same deployment, same dimensions) embeds documents and
queries; every chunk carries `embedding_model = "<model>:<dims>"` and queries filter on it.
Failures: per-attempt timeouts (10 s ingestion / 1.5 s live), bounded retries honouring
`Retry-After`, circuit breaker, live-call fallback to keyword search. Unchanged chunks are not
re-embedded (hash of model tag + title + section + content); schema upgrades refresh metadata
without embedding calls (tested). **Your Foundry deployment name, endpoint and dimensions were
not available and are not configured anywhere.**

### 4. Embedding dimensions and validation results

* Static validation (no network): 11 parametrized cases (large/small limits, ada fixed size,
  Target URI mismatch, project endpoint, http, missing variables) – *locally tested*.
* Startup through the real `build_container`: invalid configurations produce
  `verification.embeddings = "FAILED: ..."` and readiness 503 without any Azure call – 3
  integration tests.
* Live probe (`verify()`): dimension mismatch, deployment-not-found (404) and auth/RBAC failures
  give distinct messages – tested with fakes. **Live probe: Blocked by missing Azure configuration.**

### 5. Azure AI Search index schema — *Implemented and locally tested (fake index client); live: Blocked*

`id, document_id, chunk_index, title, content (standard), content_ar (ar.microsoft, hidden),
content_en (en.microsoft, hidden), section, policy_ids (Collection, filterable), language,
source, version, content_hash, embedding_model, schema_version, updated_at, content_vector
(HNSW cosine, dims from the probe)`; semantic configuration: title=`title`,
content=`content`, keywords=`section`,`policy_ids`. `ensure_index` creates the index or
**adds** missing fields / the semantic configuration to an existing index (never modifies
existing fields), fails on vector-dimension mismatch, and reports an analyzer conflict on an
existing field (requires a new index name). Verified with a fake index client; the schema was
**not** submitted to a real service.

### 6. Arabic and English analyzer configuration

* `ar.microsoft` / `en.microsoft` exist in `azure-search-documents` 12.0.0
  (`LexicalAnalyzerName.AR_MICROSOFT`, `EN_MICROSOFT`) – *verified in the installed SDK*.
* Service support is checked at startup with the **Analyze API** for both analyzers
  (`verification.analyzers`; failure fails readiness) – logic tested with a fake that rejects
  `ar.microsoft`. **Whether your service accepts them: Blocked** (no service). Microsoft's
  analyzer documentation could not be re-read in this session; support was not assumed – it is
  verified by the Analyze call at startup.
* Normalization (`normalize_for_search`): diacritics/tatweel removed, أ إ آ ٱ → ا, ى → ي,
  Arabic-Indic digits → ASCII, NFKC (folds PDF presentation forms). Taa marbuta and hamza on
  waw/yaa are **not** folded (meaning-changing). Applied identically to `content_ar` at
  indexing and to the BM25 query text; the original text stays in `content`; the semantic
  ranker and embedding receive the original query. English is untouched except NFKC; mixed
  queries search all fields.

### 7. Hybrid search architecture and retrieval settings — *Implemented and locally tested (fake); live: Blocked*

One request: BM25 over `title, section, content, content_ar, content_en, policy_ids` +
`VectorizedQuery(k=SEARCH_KNN=50)`; Azure AI Search performs RRF (no custom fusion);
`top=SEARCH_CANDIDATES=50`; optional semantic reranking; confidence gate; drop passages without
an identifiable source; exact policy-id preference (a named id puts its defining section first);
conflict detection (same policy id, different documents and versions); final
`SEARCH_TOP_K=4` passages with title, section, document id, chunk index, version and a reference
`document#chunk (section)`. Modes `keyword | vector | hybrid | hybrid_semantic` share the code path
(used by the evaluation). **Tuning:** `top_k` 4 and chunk size 1200 were kept; `knn`/candidates
were raised to 50 to match the semantic ranker's input window – these are *not yet tuned on live
results* (see §11).

### 8. Semantic ranker configuration and verification status

Requests set `query_type=semantic`, `semantic_configuration_name`, `semantic_query=<original
question>`, `semantic_error_mode=partial`, `semantic_max_wait_in_milliseconds=700`. Applied is
**observed, not assumed**: only responses carrying `@search.reranker_score` count
(`/admin/sessions → verification.semantic_ranker = "applied in n/m responses"`). A partial
response is labelled `hybrid`; a service rejection (HTTP 400 mentioning semantic, e.g. Free tier)
disables semantic for the process, records the reason and retries without it. *Locally tested with
fakes.* **Live availability on your tier: Blocked** (`SEARCH_SEMANTIC_CONFIGURATION` unset, no service).

### 9. PDF, DOCX and TXT upload — *Implemented and locally tested*

`POST /admin/kb/files` (multipart) → `extract_document` → the existing `KnowledgeIndexer.ingest`
(same chunking, embedding, idempotency, stale-chunk deletion; no second pipeline). PDF (pypdf):
headings from font size, wrapped headings merged, running headers/footers removed (only
top/bottom lines; numbers ignored only for page-numbering patterns), wrapped lines re-joined,
RTL punctuation repaired, NFKC. DOCX (python-docx): Heading/Title styles, list items, tables.
TXT: UTF-8 / UTF-8-BOM / UTF-16. Errors with stable codes and HTTP statuses: empty (400),
too large (413), unsupported/mismatched type incl. legacy .doc and images (415), password-
protected PDF / encrypted Office, corrupted, no text e.g. scanned PDF (422). Empty extracted text
never reaches the index (the indexer also refuses empty documents, which previously would have
deleted all chunks of that document). Original file + extracted text are stored in
`knowledge-documents/<document_id>/` (verified against **Azurite**). Logs carry ids, sizes and
counts, never content. The JSON endpoint is unchanged (now also accepts `version`).
Dependencies `pypdf 6.21.4`, `python-docx 1.2.0`, `python-multipart 0.0.33`: pip-audit clean;
the Docker (Linux) image builds and extracts the seed PDF identically (47 pages, 106 chunks, 65
policies).

### 10. Grounding enforcement and policy-safety behaviour — *Implemented and locally tested*

* **Mandatory lookup:** `grounding.is_policy_question` (Egyptian Arabic, MSA, English, mixed;
  Arabic punctuation-safe) → the orchestrator executes `search_kb` *before* the first LLM round
  and records it as a tool call + result (valid Chat Completions history). Event
  `policy_lookup_enforced`.
* **Evidence validation in `search_kb`:** confidence gate, identifiable source, conflicting
  versions → treated as no evidence; passages neutralized; confident passages registered with
  the call's `GroundingGuard`.
* **TTS-path validation:** `OutputValidator.check` (called in `ConversationManager._emit`
  immediately before the TTS queue) runs `GroundingGuard.check`: a policy claim is blocked when
  there is no evidence in the call, when it states a number not present in evidence / ticket data
  / tool results / the caller's words, or when it cites an unknown policy id. A blocked
  sentence never reaches TTS; the caller hears once: "this part cannot be confirmed … I can
  transfer you" – after any confirmed sentences (partial answers).
* **Escalation:** KB misses counted once per caller question; the second unanswered policy
  question requests a transfer (`knowledge_gap`) deterministically; "transferred" is only said
  after ACS confirms (existing guard; e2e: failed transfer → caller told it failed).
* **Prompt injection:** documents cannot close `<kb>` or inject role sections; flagged at
  ingestion (`flagged_chunks`).
* **Preserved:** language detection, context, ticket creation/matching, existing escalation
  rules, speculation (discarded speculative lookups cannot leave a pending knowledge-gap transfer).
* **Limitations:** claims *without* figures/ids (e.g. "opened items can be returned") pass when
  confident evidence exists – there is no entailment model on the live path; number words are
  recognised for common EN/AR forms only (the prompt asks for digits); a figure that appears in
  *any* retrieved passage of the call is accepted even if it belongs to another policy.

### 11. Retrieval evaluation methodology and actual metrics

78 labelled queries (`data/seed/evaluation/retrieval_eval.jsonl`), graded relevance, metrics
Recall@5 / MRR / nDCG@5 / failures / cross-language subset; harness
`scripts/evaluate_retrieval.py --backend azure` runs the production retriever in all four modes.

**Azure (BM25-only vs vector-only vs hybrid RRF vs hybrid + semantic): NOT executed – Blocked by
missing Azure configuration. No Azure metric exists and none is reported.**

Executed: **offline lexical proxy** (local Okapi BM25 over the same extracted + chunked seed
documents; not Azure, no vector/semantic, no Azure analyzers), on the **telecom** knowledge base
(policies v2.0.0), run 2026-11-06T10:19:03Z, `results/latest_offline.json`, 75 scored queries:

| Variant | Recall@5 | MRR | nDCG@5 | Failures | Cross-language R@5 | Orthographic variants R@5 | en→ar R@5 |
|---|---|---|---|---|---|---|---|
| BM25 raw text | 0.802 | 0.769 | 0.730 | 11 | 0.789 | 0.750 | 0.20 |
| BM25 + `normalize_for_search` | **0.809** | **0.792** | **0.746** | **10** | **0.800** | **0.833** | 0.20 |

Findings: normalization fixes the diacritized query (q75) and improves orthographic variants;
English questions against the Arabic document (q57–q61) and paraphrases (q16 "the box that gives
me wifi", q17 "phone chip", q18, q45, q46) fail lexically – these need the vector leg (to be
confirmed live). Chunk size (offline comparison): 800 → R@5 0.794 / MRR 0.762; **1200 → 0.809 /
0.792 (kept: best MRR)**; 1600 → 0.822 / 0.787 – differences are small and lexical-only, so the
choice must be re-checked with the Azure evaluation. Caveat: several Egyptian-Arabic queries
resemble the example questions printed in the policies, so that group's lexical score (0.97) is
optimistic.

### 12. Automated test and regression results (executed)

| Check | Result |
|---|---|
| `ruff check` + `ruff format --check` (app, tests, scripts, functions) | clean (130 files) |
| `mypy --strict app` | no issues (92 files) |
| `pytest tests/unit tests/integration tests/e2e --cov=app` | **229 passed, 0 failed** (110 before + 119 new); coverage 74 % at the 223-test run (was 68 %) |
| `pytest -m performance` (isolated) | 2 passed; first audible response p50 512 ms / p95 791 ms (was 514 / 787), barge-in p50 302 ms, playback cancel p50 1.6 ms (simulated services) |
| `alembic upgrade head` + `alembic check` (SQLite) | OK, no schema drift (no model changes) |
| `pip-audit -r requirements.txt` | no known vulnerabilities |
| Docker build + import + seed-PDF extraction in the Linux image | OK |

New tests cover: text uploads, PDF/DOCX/TXT uploads and all error codes, updates and
idempotency, the generated PDF's extraction + indexing, embedding config/validation/timeouts,
BM25/vector/hybrid/semantic request construction, normalization, semantic fallback, mandatory
lookup, TTS-path grounding (unsupported claim, partial answer), low-confidence/missing policy,
repeated-miss escalation, dataset schema/integrity, import idempotency, customer lookup and
historical ticket matching, and startup validation. Existing barge-in, interruption, transfer
success/failure and lifecycle tests all still pass. One existing e2e test was adjusted (§18).

### 13. Generated policy PDF — *Generated and locally validated*

Business scope (v2.0.0): fictional telecom operator **"Orbita Connect"** – home internet packages,
postpaid lines and devices. `data/seed/policies/synthetic_policy_kb.pdf`: 47 pages, **20
categories, 66 policies**, labelled *SYNTHETIC DEMO POLICY DATA — NOT REAL COMPANY POLICY* on the
cover, in the PDF metadata and in every page footer. Each policy: id, title, version, effective
date, scope, eligibility, required information, steps, time limits, fees, exceptions, documents,
escalation, related policies, EN + Egyptian Arabic questions. All one-time fees are defined once
in the fee table POL-PRC-002. Generator verification with the app's extractor: all 66 ids and 20
categories found, every policy in its own section, 106 chunks, 88/95 pure-Arabic examples
verbatim. Plus `synthetic_policy_kb.txt`, `synthetic_policy_summary_ar.txt` (Arabic, 15
policies), `source/policies.json`, `manifest.json`.

**Consistency tests (executed, passing):** every cross-reference resolves; every fee in a policy
that refers to the fee table is in the fee table; every FAQ answer uses the figures of the policy
it cites; every figure in the Arabic summary exists in the English policy it summarizes. These
tests found and fixed one real inconsistency (an Arabic line citing the invoice issue day under
the wrong policy).

### 14. Historical ticket dataset — *Generated and locally validated*

60 customers (8 without tickets, 14 with one, 38 with several), 158 calls, **145 tickets** in
Arabic (open 22, in_progress 27, resolved 74, closed 22; reopened 13; follow-up 28; recently
resolved 8; old resolved 52; all 7 categories) across 26 telecom/device scenarios, each at least
once (outages 15, slow speed 14, router 16, late payment/suspension 15, duplicate charges 9, ...).
Deterministic (seed 20261101, anchor 2026-11-01). `validate()` passes; 8 negative tests.

**No logic errors (tests, passing):** every ticket cites existing policies; every figure in a
ticket comes from the cited policies or the ticket's recorded `facts`; derived values follow the
rules (outage credit = full 24 h × price/30 and none below 24 h; early termination fee = EGP 50 ×
remaining months, max 500; cooling-off < 14 days and refund rule by usage ≤ 5 GB; early defects <
14 days; late refunds > 13 business days; installation delays > 7 business days; upgrades to a
more expensive package; slow speed < 50 %; warranty < 12 months; package price/speed consistent).
These tests found and fixed: package upgrades/downgrades keeping the old package's price, and a
grounding bug – "في المية" (percent) was read as the number 100, which would have blocked correct
answers such as "10 في المية".

**Arabic matching:** `match_ticket` uses `issue_similarity` (max of Jaccard and 0.8 × containment
of the caller's keywords) over keywords with Arabic article/preposition stripping, Arabic
punctuation removal, Egyptian filler words removed and telecom synonyms unified (نت/إنترنت/
internet, قاطع/انقطاع, بطيء/بطء, راوتر/router, اتخصم/خصم, ...). Measured: "النت عندي قاطع خالص من
امبارح" → outage ticket 1.0 (high), "انقطاع خدمة الإنترنت المنزلي" → 0.8 (high), "النت بطيء جدا"
→ slow-speed ticket 1.0, "اتخصم مني مرتين على الفاتورة" → duplicate-charge ticket 1.0; unrelated
tickets 0–0.2 (none) and near issues 0.6 (grey → the agent asks). `create_ticket` de-duplication
keeps the stricter Jaccard similarity.

### 15. Ticket metadata schema and customer matching fields

Written to the existing columns (`ticket_ref, customer_id, call_id, last_call_id,
issue_fingerprint, category, summary, status, priority, created_at, updated_at, resolved_at,
notes`); extra metadata (subject, subcategory, request, order id, policy ids, channel, language,
team, escalation status, reopened count, tags, last activity) stays in the files – no parallel
schema. `issue_fingerprint` uses the app's function. Customer matching uses the existing
`customers.phone_hash = HMAC-SHA256(SECURITY_PHONE_HASH_PEPPER, digits)`: **no hashes are
shipped**; the importer computes them with the configured pepper from `+999` test numbers, or
from a tester's real number via `--bind-test-phone` (hashed only). The live agent now also sees
each ticket's priority and last agent action (`describe_tickets`, PII-redacted).

### 16. Blob Storage upload instructions and intended paths — *Implemented and tested against Azurite; Azure: Blocked*

* Policy documents (index + archive in one step): `POST /admin/kb/files` →
  `knowledge-documents/<document_id>/<sha12>.pdf` and `.extracted.txt`.
* Seed archive: `python -m scripts.upload_seed_to_blob` → container `seed-data`:
  `policies/synthetic-policy-kb/1.0.0/*`, `historical-tickets/1.0.0/*` (paths in each
  manifest). Executed against Azurite: 10 blobs uploaded with size + MD5 verification.
* Archiving does not activate anything: documents need ingestion, tickets need the SQL import.

### 17. Database seed/import instructions

`python -m scripts.seed_historical_tickets [--validate-only] [--shift-dates-to today]
[--bind-test-phone SYN-CUST-NNNN=+E164] [--allow-production] [--purge]` with `SQL_URL`
(+ `SQL_USE_MANAGED_IDENTITY`) and the app's `SECURITY_PHONE_HASH_PEPPER`. Executed against a
SQLite file: first run inserted 60/155/145, second run 0 inserted / 0 updated / 360 unchanged.
Tests: idempotency, real lookup path (phone hash → customer → `for_customer` → `match_ticket`
returns the seeded ticket), customers without tickets, wrong pepper does not match, existing
non-synthetic customers never modified, production guard, purge keeps non-synthetic rows and
FK-referenced calls. **Azure SQL import: Blocked** (dialect verified only through SQLAlchemy models).

### 18. Failures encountered and fixes applied

* Pre-existing: unit test mutated the shared `create_ticket` SPEC → 1 e2e failure in full runs;
  fixed in the test by registering a modified *copy* (assertion unchanged).
* `lexicon.normalize_text` keeps Arabic punctuation → "refund،"/"الإجراءات؟" not detected as
  policy questions; grounding now strips Arabic punctuation first.
* Regex patterns had been passed through a punctuation-stripping normalizer (broke syntax) –
  rebuilt from normalized phrase lists.
* Retriever labelled a semantic-rejected fallback as `hybrid_semantic` – fixed.
* PDF extraction: wrapped headings lost the policy id; field labels removed as "page furniture";
  numbered headings at page tops removed; RTL period at line start; wrapped bullets not joined;
  BOM text skipped heading count – all fixed and covered by tests.
* Upload API crashed (500) on every rejected file: `filename` is a reserved `LogRecord`
  attribute – renamed.
* `discount`/`interest` vocabulary missing in the policy detector – added.
* Purge could violate the calls FK on Azure SQL when a live ticket references a synthetic call –
  such calls are now kept.
* Invisible characters written into a regex source line – rebuilt from code points.
* Existing e2e test `test_two_consecutive_turns_before_answer_are_merged`: the second turn asks
  for a price, so the mandatory lookup now appends a tool result after the user message; the
  test located the user turn as `messages[-1]` and now uses the last *user* message. Its merge
  assertions are unchanged.

### 19. Remaining limitations and unverified Azure dependencies

* Blocked: embedding deployment probe and dimensions; index creation/upgrade on a real
  service; `ar.microsoft`/`en.microsoft` acceptance; semantic ranker availability and actual
  reranking; live ingestion of the PDF/DOCX/TXT files; Azure retrieval evaluation (all four
  modes) and threshold tuning (`SEARCH_MIN_*`, `top_k`, `knn`); Blob upload to Azure Storage;
  ticket import into Azure SQL; latency of the mandatory lookup on policy turns (adds one
  retrieval, ~embedding + search, before the LLM; not measured live).
* Design limits: no NLI check for figure-free claims; number-word coverage partial; English
  policy text with Arabic questions relies on the vector leg for paraphrases; PDF bidi order in
  mixed-script lines; scanned PDFs need OCR before upload.
* Previous open risks (Part B §"Not verified") remain.

### 20. Exact steps to complete live Azure verification

1. Set `AZURE_OPENAI_EMBEDDING_*` for your Foundry deployment (`docs/environment.md`), `SEARCH_*`
   (and `SEARCH_SEMANTIC_CONFIGURATION=kb-semantic` on Basic tier or above), `SQL_*`, `BLOB_*`,
   `SECURITY_PHONE_HASH_PEPPER`.
2. `python -m scripts.validate_environment --live` → expect the deployment, model and
   **probed** dimensions, and the index comparison.
3. Start the app; `GET /health/ready` must show `embeddings: ok … (probed)`,
   `analyzers: ok: ar.microsoft …, en.microsoft …`, `search_index: …`.
4. Ingest: `POST /admin/kb/files` for `synthetic_policy_kb.pdf` and
   `synthetic_policy_summary_ar.txt` (commands in `data/seed/policies/README.md`); re-upload once
   and confirm `embedded: 0`.
5. `python -m scripts.evaluate_retrieval --backend azure` → compare the four modes; check
   `semantic_applied_rate` > 0 and `/admin/sessions → verification.semantic_ranker`; tune
   `SEARCH_MIN_RERANKER_SCORE` / `SEARCH_MIN_HYBRID_SCORE` so `out_of_domain_confident_rate` = 0
   while answerable questions stay confident; adjust `SEARCH_TOP_K` (3–5) from Recall@k.
6. `python -m scripts.upload_seed_to_blob` and check the blobs in `seed-data`.
7. `alembic upgrade head` on Azure SQL, then `python -m scripts.seed_historical_tickets
   --shift-dates-to today --bind-test-phone SYN-CUST-0003=<your phone> --allow-production`
   (staging database).
8. Call the ACS number from that phone: the agent should know the customer's open ticket; ask
   "إيه شروط استرجاع الفلوس؟" (grounded answer), "فوايد التقسيط كام؟" (cannot confirm), and a
   second unanswered policy question (transfer). Check `/admin/sessions` events
   (`policy_lookup_enforced`, `output_blocked`, `transfer_requested`).

---

## Part B — baseline report (initial delivery, unchanged findings)

Date: 2026-11-06 · Python 3.13 (target ≥ 3.12) · Windows host + Docker (Linux image)

### Starting point

The referenced paths `/mnt/agents/output/call-center-agent/` and
`/home/workdir/artifacts/call-center-agent/` do not exist in this environment; the working
directory contained only the architecture PDF. The system was built from scratch following that
PDF and the stated requirements. No Azure configuration was available, so **no live Azure
service was called**.

### Implemented and tested (real code paths, real local dependencies)

* Redis session store against **real Redis 7.4**: Lua generation compare-and-set, pipelines,
  ordered transcript appends, exclusive `claim_once` under 25 concurrent claims, pub/sub, outbox,
  cross-replica transfer-result routing, dispatcher fallback to outbox + reconciler.
* Blob storage against the **Azurite emulator**: idempotent write-once with conflict detection,
  date/call layout, Unicode, concurrent append-blob event log, 6 MiB streamed block upload with
  size + MD5 verification, non-blocking background writer with failure callbacks.
* SQL repositories on the production models (SQLite engine): concurrent `create_ticket` retries
  → exactly one ticket, customer get-or-create race, idempotent transcript rows, exactly-once
  processed-event ledger.
* FastAPI API with real Redis: Event Grid validation + key auth + CloudEvents handshake,
  IncomingCall answered exactly once on redelivery, HMAC callback auth, admin auth, media
  WebSocket end to end, readiness reporting.
* Real-time pipeline (e2e): basic turn; barge-in (StopAudio within 0.7 s, no stale audio, history
  holds only the heard part); repeated interruptions; short acknowledgments; pause mid-sentence;
  background noise; VAD false positive; two consecutive turns merged; silence after an
  incomplete sentence; network jitter; disconnect mid-response; 5 concurrent sessions;
  interruption during a side-effect tool; speculative generation.
* Post-call processor with real Redis + SQL (idempotent, retries, deterministic fallback).

### Implemented, verified against the installed SDK, but not integration-tested (needs Azure)

ACS Call Automation (`azure-communication-callautomation` 1.6.1), Azure Speech STT/TTS
(1.53), Azure OpenAI streaming + embeddings (`openai` 3.46), Azure AI Search
(`azure-search-documents` 12.0.0), Event Grid, Service Bus, Functions, Key Vault, Managed
Identity for SQL, Entra ID for Redis, ACS JWT validation.

### Mock-tested only

LLM, STT and TTS behaviour inside conversations; live latency (re-measure against Azure via
`/admin/metrics`, App Insights).

### Not verified / open risks

1. Outbound media JSON casing (PascalCase default; `ACS_OUTBOUND_JSON_CASING=camel`).
2. ACS telephony scope notice (Teams-interop-only statement; date/PSTN impact not retrieved).
3. Callback payload field names – confirm with a live call.
4. Azure SQL dialect – run `alembic upgrade head` against Azure SQL in the first deployment.
5. VAD/endpointing thresholds tuned on synthetic audio – tune with real recordings.

### Blocked by missing Azure resources or credentials

Every live integration: ACS, Speech, Azure OpenAI chat, embedding deployment, AI Search, Azure
SQL, Blob, Event Grid, Service Bus, Key Vault, Application Insights, transfer target.
