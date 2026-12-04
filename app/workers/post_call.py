"""Post-call processing (runs in Azure Functions, triggered from the Service Bus queue).

Handles two event types:

* ``CallCenter.Call.Completed`` (from the orchestrator via Event Grid -> Service Bus):
  finalize transcript -> generate summary/analysis -> extract issues -> update/create tickets
  -> store artifacts -> update customer interaction memory -> analytics.
* ``Microsoft.Communication.RecordingFileStatusUpdated`` (ACS system event via Event Grid ->
  Service Bus): stream each recording chunk from ACS into Blob Storage.

Idempotency: the ``processed_events`` ledger makes a completed event a no-op on redelivery, and
every step is itself idempotent (put_latest blobs, analysis upsert, fingerprint-keyed tickets,
seq-keyed transcript rows), so a crash half-way through is safely retried by Service Bus.
Transient failures raise -> the message is abandoned and redelivered with Service Bus
back-off; after ``maxDeliveryCount`` it moves to the dead-letter queue (handled separately).
On the final delivery attempt the LLM analysis degrades to a deterministic fallback so a long
LLM outage cannot dead-letter otherwise-processable calls.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from app.core.exceptions import AppError, Component, NotFound, PermanentError, TransientError
from app.core.security import redact_pii
from app.core.telemetry import Metric, metrics
from app.database.repositories.tickets import TICKET_CATEGORIES
from app.llm import prompts
from app.workers.analytics import compute_call_analytics

if TYPE_CHECKING:
    from app.cache.session_store import SessionStore
    from app.database.repositories.calls import CallRepository, CustomerRepository
    from app.database.repositories.post_call import PostCallRepository
    from app.database.repositories.tickets import TicketRepository
    from app.storage.storage_service import CallArtifactStorage
    from app.telephony.call_automation import AcsCallAutomation

logger = logging.getLogger(__name__)

CONSUMER = "post-call-v1"
CALL_COMPLETED = "CallCenter.Call.Completed"
RECORDING_READY = "Microsoft.Communication.RecordingFileStatusUpdated"


class Issue(BaseModel):
    category: str
    description: str = Field(..., max_length=600)
    resolved: bool = False


class CallAnalysis(BaseModel):
    summary: str = Field(..., max_length=3000)
    issues: list[Issue] = Field(default_factory=list)
    resolution: Literal["resolved", "unresolved", "transferred", "abandoned"] = "unresolved"
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"
    follow_up_required: bool = False
    follow_up_reason: str | None = None
    customer_facts: list[str] = Field(default_factory=list)


def normalize_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept CloudEvents (``type``) and Event Grid schema (``eventType``) bodies."""
    return {
        "id": str(raw.get("id") or ""),
        "type": str(raw.get("type") or raw.get("eventType") or ""),
        "subject": str(raw.get("subject") or ""),
        "data": raw.get("data") or {},
    }


class PostCallProcessor:
    def __init__(
        self,
        store: SessionStore | None,
        calls: CallRepository,
        customers: CustomerRepository | None,
        tickets: TicketRepository,
        ledger: PostCallRepository,
        artifacts: CallArtifactStorage | None,
        llm_client: Any | None,
        summary_deployment: str | None,
        acs: AcsCallAutomation | None = None,
    ) -> None:
        self._store = store
        self._calls = calls
        self._customers = customers
        self._tickets = tickets
        self._ledger = ledger
        self._artifacts = artifacts
        self._llm = llm_client
        self._deployment = summary_deployment
        self._acs = acs

    async def process(self, raw_event: dict[str, Any], final_attempt: bool = False) -> str:
        event = normalize_event(raw_event)
        if not event["id"]:
            raise PermanentError("event without id", component=Component.SERVICEBUS)
        if await self._ledger.already_processed(CONSUMER, event["id"]):
            return "duplicate"
        started = time.perf_counter()
        if event["type"] == CALL_COMPLETED:
            await self._call_completed(event["data"], final_attempt)
        elif event["type"] == RECORDING_READY:
            await self._recording_ready(event)
        else:
            logger.info("ignoring event type", extra={"event_type": event["type"]})
        await self._ledger.mark_processed(CONSUMER, event["id"])
        metrics.observe(Metric.POST_CALL, (time.perf_counter() - started) * 1000.0)
        return "processed"

    # ------------------------------------------------------------------ call completed

    async def _load_transcript(self, call_id: str) -> list[dict[str, Any]]:
        if self._store is not None:
            try:
                segments = await self._store.get_transcript(call_id)
                if segments:
                    return segments
            except Exception as exc:  # noqa: BLE001 - fall back to durable copies
                logger.warning("redis transcript unavailable", extra={"error": repr(exc)})
        return []

    async def _call_completed(self, data: dict[str, Any], final_attempt: bool) -> None:
        call_id = str(data.get("call_id") or "")
        call = await self._calls.get(call_id)
        if call is None:
            raise NotFound(f"call {call_id} not found")
        started_at = call.started_at if call.started_at.tzinfo else call.started_at.replace(tzinfo=UTC)
        segments = await self._load_transcript(call_id)
        if segments:
            await self._calls.save_messages(
                call_id,
                [
                    {
                        "seq": s["seq"],
                        "role": s["role"],
                        "text": redact_pii(str(s["text"])),
                        "language": s.get("language"),
                        "offset_ms": s.get("t_ms"),
                        "interrupted": s.get("interrupted", False),
                    }
                    for s in segments
                ],
            )
        transcript_text = "\n".join(
            f"{s['role']}: {s['text']}" for s in segments if s.get("role") in ("user", "assistant")
        )
        transferred = bool(data.get("transferred")) or call.status == "transferred"

        analysis = (
            await self._analyze(transcript_text, transferred, final_attempt)
            if segments
            else CallAnalysis(summary="Call ended before any conversation took place.", resolution="abandoned")
        )
        analytics = compute_call_analytics(segments, {"end_reason": data.get("end_reason")})

        summary_doc = {
            "call_id": call_id,
            **analysis.model_dump(),
            "analytics": analytics,
            "generated_at": datetime.now(UTC).isoformat(),
        }
        fields: dict[str, Any] = {}
        if self._artifacts is not None:
            fields["summary_blob"] = await self._artifacts.save_summary(call_id, started_at, summary_doc)
            if segments:
                fields["transcript_blob"] = await self._artifacts.save_transcript(
                    call_id, started_at, {"call_id": call_id, "segments": segments, "finalized": True}
                )
        await self._ledger.upsert_analysis(
            call_id,
            summary=analysis.summary,
            issues=[i.model_dump() for i in analysis.issues],
            resolution=analysis.resolution,
            sentiment=analysis.sentiment,
            follow_up_required=analysis.follow_up_required,
            follow_up_reason=analysis.follow_up_reason,
            analytics=analytics,
            model=self._deployment,
        )
        await self._sync_tickets(call_id, call.customer_id, analysis)
        await self._update_memory(call.customer_id, analysis, call.language)
        if call.ended_at is None:
            await self._calls.mark_ended(
                call_id, str(data.get("end_reason") or "ended"), "transferred" if transferred else "ended"
            )
        if fields:
            await self._calls.update(call_id, **fields)

    async def _analyze(self, transcript: str, transferred: bool, final_attempt: bool) -> CallAnalysis:
        if self._llm is not None and self._deployment:
            from app.llm.streaming import complete_text

            try:
                raw = await complete_text(
                    self._llm,
                    self._deployment,
                    [
                        {"role": "system", "content": prompts.POST_CALL_ANALYSIS},
                        {"role": "user", "content": transcript[-24000:]},
                    ],
                    max_tokens=800,
                    response_format={"type": "json_object"},
                )
                analysis = CallAnalysis.model_validate(json.loads(raw))
                if transferred:
                    analysis.resolution = "transferred"
                analysis.issues = [
                    i.model_copy(update={"category": i.category if i.category in TICKET_CATEGORIES else "other"})
                    for i in analysis.issues
                ]
                analysis.customer_facts = [redact_pii(f)[:200] for f in analysis.customer_facts[:10]]
                return analysis
            except (json.JSONDecodeError, ValidationError) as exc:
                logger.warning("malformed analysis from LLM", extra={"error": repr(exc)})
                if not final_attempt:
                    raise TransientError("malformed analysis", component=Component.LLM) from exc
            except Exception as exc:
                if not final_attempt:
                    raise TransientError(
                        f"analysis unavailable: {type(exc).__name__}", component=Component.LLM
                    ) from exc
                logger.error("LLM analysis failed on final attempt; using fallback", extra={"error": repr(exc)})
        return self._fallback_analysis(transcript, transferred)

    @staticmethod
    def _fallback_analysis(transcript: str, transferred: bool) -> CallAnalysis:
        user_lines = [line[6:] for line in transcript.splitlines() if line.startswith("user: ")]
        summary = "Automatic summary unavailable. Caller said: " + " | ".join(user_lines[:3])[:600]
        return CallAnalysis(
            summary=summary,
            resolution="transferred" if transferred else "unresolved",
            follow_up_required=not transferred,
            follow_up_reason=None if transferred else "summary generated without LLM; review call",
        )

    async def _sync_tickets(self, call_id: str, customer_id: str | None, analysis: CallAnalysis) -> None:
        existing = await self._tickets.for_call(call_id)
        from app.database.repositories.tickets import keyword_similarity

        for issue in analysis.issues:
            match = next(
                (
                    t
                    for t in existing
                    if t.category == issue.category and keyword_similarity(issue.description, t.summary) >= 0.3
                ),
                None,
            )
            if match is not None:
                # A ticket is resolved only when the caller confirmed it during the call
                # (resolve_ticket). The post-call model's opinion is recorded for staff, never applied.
                verdict = " (analysis: looks resolved - not confirmed by the caller)" if issue.resolved else ""
                await self._tickets.touch(
                    match.ticket_ref, call_id, note=f"Post-call: {issue.description[:300]}{verdict}"
                )
            elif not issue.resolved:
                await self._tickets.create_idempotent(
                    call_id=call_id,
                    customer_id=customer_id,
                    category=issue.category,
                    summary=redact_pii(issue.description),
                )

    async def _update_memory(self, customer_id: str | None, analysis: CallAnalysis, language: str | None) -> None:
        if not customer_id or self._store is None:
            return
        memory = await self._store.get_customer_memory(customer_id) or {"facts": [], "calls": []}
        facts: list[str] = list(dict.fromkeys([*analysis.customer_facts, *memory.get("facts", [])]))[:20]
        calls = [
            {"at": datetime.now(UTC).isoformat(), "summary": analysis.summary[:400], "resolution": analysis.resolution},
            *memory.get("calls", []),
        ][:5]
        await self._store.set_customer_memory(customer_id, {"facts": facts, "calls": calls})
        if language and self._customers is not None:
            await self._customers.set_language(customer_id, language)

    # ------------------------------------------------------------------ recordings

    async def _recording_ready(self, event: dict[str, Any]) -> None:
        if self._acs is None or self._artifacts is None:
            raise PermanentError("recording event but ACS/Blob not configured", component=Component.ACS)
        server_call_id = _server_call_id_from_subject(event["subject"])
        call = await self._calls.find_by_server_call_id(server_call_id) if server_call_id else None
        if call is None:
            raise NotFound(f"no call for serverCallId in subject {event['subject']!r}")
        started_at = call.started_at if call.started_at.tzinfo else call.started_at.replace(tzinfo=UTC)
        chunks = (event["data"].get("recordingStorageInfo") or {}).get("recordingChunks") or []
        urls: list[str] = []
        for chunk in sorted(chunks, key=lambda ch: int(ch.get("index", 0))):
            location = chunk.get("contentLocation")
            if not location:
                continue
            try:
                url, size = await self._artifacts.save_recording(
                    call.id, started_at, int(chunk.get("index", 0)), self._acs.download_recording(location)
                )
            except AppError as exc:
                if exc.retryable:
                    raise
                raise PermanentError(f"recording download/upload failed: {exc}", component=Component.BLOB) from exc
            urls.append(url)
            logger.info("recording stored", extra={"bytes": size})
        if urls:
            await self._calls.update(call.id, recording_blob=urls[0])


def _server_call_id_from_subject(subject: str) -> str | None:
    """Subject format: /recording/call/{call-id}/serverCallId/{server-call-id}/recordingId/{id}."""
    parts = subject.strip("/").split("/")
    if "serverCallId" in parts:
        i = parts.index("serverCallId")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None
