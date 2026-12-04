# Troubleshooting

## First checks

```bash
curl https://<host>/health/ready                     # lists every problem with the variable names
curl -H "X-Admin-Key: $KEY" https://<host>/admin/sessions   # live calls, missing config, verification
python -m scripts.validate_environment --live       # probes each configured Azure service
```

Logs are JSON with `call_id` and `correlation_id` on every line of a call (PII is redacted).

## Symptoms

| Symptom | Likely cause | Where to look |
|---|---|---|
| Phone rings, never answered | IncomingCall subscription missing/unvalidated, wrong `?key=`, replica not ready | Event Grid subscription metrics; logs `incoming call not answered`; `/health/ready` |
| Answered, silence, then hang-up | Media WebSocket rejected (`1008` token/JWT, `1013` capacity) or `MediaStreamingFailed` | logs `rejected media websocket`, `media streaming failed`; check `ACS_CALLBACK_BASE_URL` is the public https host |
| Caller hears nothing but agent "speaks" | Outbound JSON casing not accepted | set `ACS_OUTBOUND_JSON_CASING=camel` and retest (see verification report) |
| Agent cuts the caller off mid-sentence | endpoint too aggressive for this audience | raise `AUDIO_ENDPOINT_BASE_SILENCE_MS`; check `end_of_turn_ms` metric |
| Agent waits too long after the caller stops | STT finals slow / text ends with continuation words | `stt_final_latency_ms`; lower `SPEECH_SEGMENTATION_SILENCE_MS` |
| Agent stops talking on "آه"/"ok" | backchannel not in lexicon or echo | add to `BACKCHANNELS` in `app/intelligence/lexicon.py`; raise `AUDIO_BARGE_IN_MIN_SPEECH_MS` |
| Agent does not stop when interrupted | `StopAudio` not effective, lead too large | `barge_in_ms`, `playback_cancel_ms`; lower `AUDIO_PLAYBACK_LEAD_MS` |
| "not ready: embeddings FAILED ... dimensions" | index created with another model/dimensions | new `SEARCH_INDEX_NAME`, re-ingest |
| "embeddings FAILED ... was not found ... deployment name, not the model name" | `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` holds the model name, or the endpoint is another resource | copy the deployment name / Target URI from the Foundry deployment page |
| "embeddings FAILED ... project endpoint" | a Foundry project URL was used | use `https://<resource>.openai.azure.com` or the deployment Target URI |
| "analyzers: FAILED ... ar.microsoft rejected" | analyzer not accepted by the service, or an existing field has another analyzer | check `SEARCH_ARABIC_ANALYZER`; for an existing field use a new `SEARCH_INDEX_NAME` and re-ingest |
| `verification.semantic_ranker = "unavailable: ..."` | tier without semantic ranker or semantic search disabled | enable it on the service (Basic+) or unset `SEARCH_SEMANTIC_CONFIGURATION`; retrieval continues as hybrid RRF |
| Agent says "this part cannot be confirmed" for a documented policy | no confident passage (threshold) or the figure is not in the retrieved passage | `/admin/sessions` events `output_blocked` (reasons) and the `search_kb` result; tune `SEARCH_MIN_*` with `scripts/evaluate_retrieval.py --backend azure` |
| Upload returns 422 `no_text` | scanned PDF without a text layer | OCR the PDF first |
| Seeded customer not recognised on a test call | different `SECURITY_PHONE_HASH_PEPPER` at import, or the phone was not bound | re-run the import with the app's pepper and `--bind-test-phone` |
| Post-call data missing | Event Grid -> Service Bus delivery or Function errors | Service Bus DLQ (alert), `dead_letters` table, Function logs; Redis `outbox:events` length |
| Duplicate tickets | different issue wording across calls (by design per call) | `tickets.issue_fingerprint`; same-call duplicates are prevented by the unique key |

## KQL (Application Insights / Log Analytics)

```kusto
// Latency SLOs (p95) per 5 minutes
customMetrics
| where name in ("first_audible_response_ms", "barge_in_ms", "end_of_turn_ms", "llm_first_token_ms", "tts_first_audio_ms")
| summarize p95 = percentile(value, 95) by name, bin(timestamp, 5m)

// One call, end to end
traces | where customDimensions.call_id == "<call id>" | order by timestamp asc

// Calls ended by task failures (should be zero)
traces | where message == "call ending" and tostring(customDimensions.reason) startswith "task_failed"
```

## Replaying dead-lettered post-call events

Dead-lettered messages are stored in SQL `dead_letters` (body + reason). After fixing the cause,
resend the body to the `post-call` queue (same `message_id`); processing is idempotent.
