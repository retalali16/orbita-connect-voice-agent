# Architecture

## End-to-end flow

```
 Caller (PSTN / Teams)                                         Human agent (PSTN / Direct Routing PBX queue / Teams)
        |                                                                   ^
        v                                                                   | transfer_call_to_participant (confirmed by
 Azure Communication Services --IncomingCall--> Event Grid --webhook-->     |  CallTransferAccepted / CallTransferFailed)
        |                                          /api/events/incoming-call |
        | answer_call(media_streaming: bidirectional, PCM16 16k mono)        |
        |<-------------------------------------------------------------------+
        |  callbacks (CloudEvents)  ----> /api/callbacks/{call_id}  (HMAC URL token + ACS JWT)
        |  media WebSocket (JSON)   <---> /ws/media/{call_id}       (HMAC URL token + ACS JWT)
        v
+-----------------------------------------------------------------------------------------------+
| Orchestrator replica (FastAPI, one asyncio loop)                     Azure Container Apps     |
|                                                                                               |
|  CallSession (one per call whose WebSocket this replica owns)                                 |
|   media-reader --> inbound q --> audio-pipeline --+--> STT push (Azure Speech, continuous)     |
|     (parse ACS JSON, caller filter,               |      stt-events: partial/final ----+      |
|      gap fill from timestamps)                    +--> AdaptiveVad --> Endpointing <---+      |
|                                                                     |   (adaptive EOT,       |
|                       BARGE_IN (synchronous) <---------------------+    barge-in, spec.)    |
|                         InterruptionManager: invalidate gen, flush, StopAudio, reconcile     |
|                       turn events --> turn-loop --> ConversationManager                       |
|                                         LLM stream (Azure OpenAI, tools) -> SentenceChunker   |
|                                         -> OutputValidator -> TTS worker (Azure Speech)       |
|                                         -> PlaybackController (paced, gen-checked) -> ACS     |
|   persistence task --> Redis (state mirror, transcript, facts)                                |
|   SessionManager: registry, capacity, Redis pub/sub command routing between replicas          |
+-----------------------------------------------------------------------------------------------+
        |              |                 |                 |                     |
        v              v                 v                 v                     v
      Redis       Azure SQL        Blob Storage      Azure AI Search     Event Grid topic
   (shared live  (calls, tickets,  (transcripts,    (hybrid KB: BM25 +   CallCenter.Call.Completed
    state)        transfers, ...)   recordings,...)  vectors, semantic)          |
                                                                                 v
                                     ACS RecordingFileStatusUpdated --> Service Bus "post-call" (dup detection, DLQ)
                                                                                 |
                                                                                 v
                                                      Azure Functions: post_call_processor (+ dead-letter consumer)
                                                      transcript finalize -> LLM analysis -> tickets -> memory -> blobs
```

## Where state lives

| State | Location | Why |
|---|---|---|
| Call state, generation id, ownership, status | Redis `call:{id}:session` (Lua compare-and-set on generation) | Any replica / worker can read it; survives process restarts |
| Transcript (redacted), facts, caller context | Redis `call:{id}:transcript/facts/context` | Read by handoff screen-pop and the post-call worker |
| Cross-replica commands (hang-up, transfer results) | Redis pub/sub `call:{id}:commands` | Callbacks and media may land on different replicas |
| Long-term customer memory | Redis `customer:{id}:memory` (90-day TTL) | Fast lookup at call start |
| Calls, tickets, transfers, tool audit, analyses | Azure SQL | Durable business records with unique constraints |
| Transcripts, segments, summaries, metadata, recordings, event log | Blob Storage | Long-term artifacts with lifecycle/retention |
| WebSocket, asyncio tasks/queues, VAD state, raw-PII vault | Process memory of the owning replica | Not serializable; scoped to one call and cleared at call end |

The process keeps no global dictionaries of shared state: `SessionManager._sessions` holds only
live handles for the calls whose media this replica serves.

## Concurrency model

Each call runs these supervised tasks (`TaskSupervisor`):

| Task | Role | Failure policy |
|---|---|---|
| media-reader | ACS JSON -> PCM frames, caller filter, gap fill | critical (ends call gracefully) |
| audio-pipeline | reframe, STT push, VAD, endpointing, synchronous barge-in | critical |
| stt-events | partial/final -> endpointing | critical |
| turn-loop | turn events -> conversation manager | critical |
| playback | paced send, stale-frame rejection | critical |
| clock-watchdog | keeps timers running if frames stall | non-critical |
| persistence | coalesced Redis state mirror + ordered transcript writes | non-critical (call continues if Redis blips) |
| bootstrap | greeting (immediate) and caller context (parallel) | non-critical |
| gen-N / spec-N | one response generation (LLM + TTS worker) | cancelled on barge-in |
| tool-* (durable) | side-effect tools (ticket, transfer) | shielded from barge-in, awaited at shutdown |

All queues are bounded: inbound audio (drop-oldest on overflow), turn events, sentences,
playback frames (back-pressure on TTS), STT events (partials coalesced), persistence writes,
background blob writer.

## Interruption correctness (no stale audio)

1. Every response is a `Generation` with a monotonically increasing id and a cancel event.
2. Each stage checks `turns.is_current(gen.id)` before acting: LLM token loop, TTS worker,
   every frame at playback dequeue, SDK callbacks (TTS chunks after `cancel()` are dropped).
3. `InterruptionManager.trigger` runs synchronously: invalidate generation, flush playback
   queue, transition to INTERRUPTED. No coroutine can interleave between detection and invalidation.
4. Then: `StopAudio` to ACS (drops ACS-side buffered audio), TTS service stop, cancel the
   generation task, rewrite history to *what the caller actually heard* (sentences whose last
   frame was sent; pacing bounds the error to `AUDIO_PLAYBACK_LEAD_MS`), add placeholder
   results for interrupted tool calls (keeps the Chat Completions history valid).
5. Side-effect tools run as durable tasks; if they finish after the interruption, their real
   result is added as a note so the next answer is accurate.

## Failure handling

* Errors are classified (`app/core/exceptions.py`) into retryable / permanent / configuration.
* Retries: bounded exponential backoff with full jitter, honouring `Retry-After`; only for
  operations safe to repeat (LLM requests before the first token, idempotent writes).
* Circuit breakers on LLM, embeddings, search, blob.
* Graceful degradation: embeddings down -> keyword search; LLM down -> apology + handoff after
  repeated failures; STT down -> handoff; TTS down -> handoff; Redis down -> live call
  continues (writes logged, transcript persisted from memory at call end); Event Grid down
  -> Service Bus direct -> Redis outbox with a reconciler.
* The caller is never left in dead air: media-stream failure or unsupported audio hangs up via
  ACS; transfer failures return the caller to the agent with an explanation.

## Security and privacy

* Managed Identity for every Azure dependency that supports it (Speech, OpenAI, Search, Blob,
  SQL, Service Bus, Event Grid, Redis, Key Vault); secrets only via Key Vault.
* ACS callbacks and media WebSocket: HMAC-signed, expiring, call-bound URL token **and** ACS JWT
  validation (issuer `https://acscallautomation.communication.azure.com`, audience = ACS resource id).
* Event Grid webhook: secret key in the subscription URL + validation handshake.
* PII: every transcript segment is redacted (cards with Luhn check, Egyptian national IDs,
  phones, emails, IBANs, account numbers; Arabic-Indic digits normalized) before Redis, SQL,
  Blob, logs or the LLM. Raw values needed during the call live only in the per-call
  `SecureVault` and are cleared at call end. Caller numbers and ACS raw ids (which embed the
  number) are stored only as salted HMACs plus a masked display form.
* Prompt injection: KB passages and tickets are wrapped as data; instruction-like phrases,
  wrapper tags (`</kb>`, `<system>`) and role markers inside uploaded documents are neutralized
  (and counted as `flagged_chunks` at ingestion); the system prompt declares tagged content
  non-authoritative; and the output guard below does not depend on the model obeying anything.
* Output grounding: ticket numbers not returned by a tool, and claims of completed transfers or
  ticket creation that the orchestrator has not confirmed, are blocked before TTS.

## Knowledge retrieval and policy grounding

```
caller turn ──► is_policy_question? ──yes──► search_kb executed by the orchestrator (before the LLM)
                                               │  hybrid query: BM25 (normalized text, ar/en analyzers)
                                               │  + vector (Foundry embedding) → Azure RRF
                                               │  → semantic reranker (when enabled, verified per response)
                                               │  → confidence gate, source check, conflict check → 3-5 passages
                                               ▼
                                     evidence registered with GroundingGuard (numbers, policy ids, sources)
LLM tokens ─► sentence ─► OutputValidator.check ─► GroundingGuard.check ─► TTS
                                   │ policy claim without evidence / unsupported number / unknown policy id
                                   └─► sentence dropped; caller hears once "this part cannot be confirmed,
                                       I can transfer you"; second unanswered policy question → transfer
```

* `app/llm/grounding.py` detects policy questions (Egyptian Arabic, MSA, English, mixed) and
  policy *claims* in output sentences (policy vocabulary + a figure or a permission/obligation).
* A claim passes only if every number and policy identifier in it appears in evidence retrieved
  in this call (or in figures grounded elsewhere: ticket data, tool results, the caller's words).
  Claims without figures pass when confident evidence exists (no entailment model on the live
  path – documented limitation).
* KB misses are counted once per caller question; the second unanswered policy question requests
  a transfer (`knowledge_gap`); the caller is told "transferred" only after ACS confirms.
