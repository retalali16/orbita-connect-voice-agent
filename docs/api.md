# API

| Method | Path | Caller | Auth |
|---|---|---|---|
| OPTIONS | `/api/events/incoming-call` | Event Grid (CloudEvents handshake) | `?key=` |
| POST | `/api/events/incoming-call` | Event Grid: `SubscriptionValidationEvent`, `Microsoft.Communication.IncomingCall` | `?key=` |
| POST | `/api/callbacks/{call_id}` | ACS Call Automation mid-call events (CloudEvents array) | `?token=` HMAC + ACS JWT |
| WS | `/ws/media/{call_id}` | ACS bidirectional media streaming | `?token=` HMAC + ACS JWT |
| GET | `/health/live` | probes | none |
| GET | `/health/ready` | probes (503 with reasons when not ready) | none |
| GET | `/admin/metrics` | operators: p50/p95/p99 per SLO metric | `X-Admin-Key` |
| GET | `/admin/sessions` | operators: live calls, writer stats, missing config, verification | `X-Admin-Key` |
| POST | `/admin/kb/documents` | knowledge ingestion `{document_id,title,text,language,source,version?}` (text may use `#` headings) | `X-Admin-Key` |
| POST | `/admin/kb/files` | knowledge ingestion of a **PDF / DOCX / TXT** file (multipart: `file`, `document_id`, `title?`, `language`, `source?`, `version?`) | `X-Admin-Key` |
| DELETE | `/admin/kb/documents/{id}` | remove a document's chunks | `X-Admin-Key` |
| GET | `/admin/calls/{call_id}/transcript-link?date=YYYY/MM/DD` | 15-minute user-delegation SAS | `X-Admin-Key` |
| GET | `/docs` | OpenAPI UI | none (disable at the ingress if undesired) |

## Status codes

* Incoming call: `200` handled (or duplicate), `503` answer failed with a retryable error (Event
  Grid retries; the dedupe claim is released), `401` bad key.
* Callbacks: `200` processed (duplicates are acknowledged), `401` bad token/JWT, `400` malformed,
  `503` retryable processing error (ACS retries).
* WebSocket close codes: `1008` auth failure, `1013` replica at capacity (ACS reconnects elsewhere),
  `1011` session could not start.

* Knowledge ingestion (`/admin/kb/documents`, `/admin/kb/files`): `200` with
  `{document_id, chunks, embedded, unchanged, deleted, refreshed, sections, flagged_chunks, source}`
  (+ `format, pages, headings` for files); `400 empty_file`; `413 too_large`;
  `415 unsupported_type` (wrong extension/content, legacy `.doc`, images); `422 encrypted`,
  `corrupted`, `no_text` (e.g. scanned PDF without OCR) or an empty document; `401` bad admin key;
  `503` indexing not configured (body names the missing variables); `502` Azure call failed.
  Re-uploading the same `document_id` re-embeds only changed chunks and deletes removed ones.
  The original file and the extracted text are stored in `knowledge-documents/<document_id>/`.

## Callback events handled

`CallConnected`, `CallDisconnected`, `CallTransferAccepted`, `CallTransferFailed`,
`MediaStreamingFailed`, `AnswerFailed`, `CreateCallFailed`, `RecordingStateChanged`. Others are
acknowledged and logged at debug level.

## Readiness body

```json
{"status": "not_ready",
 "problems": ["speech not configured (SPEECH_REGION or SPEECH_ENDPOINT, ...)"],
 "dependencies": {"redis": "ok", "sql": "ok", "blob": "ok"},
 "active_calls": 0,
 "verification": {"embeddings": "ok: deployment=... model=... dimensions=3072 (probed) index=kb-chunks",
                  "search_index": "index=kb-chunks existing fields added: section,content_ar,...",
                  "analyzers": "ok: ar.microsoft (5 tokens, e.g. ...), en.microsoft (...)",
                  "semantic_ranker": "configured, not yet observed in a response"}}
```
