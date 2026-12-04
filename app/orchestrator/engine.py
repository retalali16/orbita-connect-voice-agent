"""CallSession: the per-call real-time engine.

Tasks (all supervised, all cancelled when the call ends)::

    media-reader      ACS WebSocket -> parse -> participant filter / gap fill -> inbound queue
    audio-pipeline    inbound queue -> reframe -> STT push + VAD -> endpointing -> turn events
    stt-events        STT partial/final -> endpointing (text-aware endpointing, barge-in confirm)
    turn-loop         turn events -> ConversationManager (LLM / tools / TTS)
    playback          paced, generation-checked outbound audio
    clock-watchdog    keeps endpointing timers running if the media stream stalls
    persistence       coalesced state mirror + transcript appends to Redis
    bootstrap         greeting (immediately) || caller identification + tickets + memory

Barge-in is handled synchronously inside the audio/STT tasks the moment it is detected
(``_dispatch``): it does not wait behind other turn events in a queue.

Redis holds the shared, recoverable state (state, generation id, transcript, facts, context).
This object holds only live handles for the call whose media stream this replica owns.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from app.audio.audio_processor import GapDetector, Reframer
from app.audio.endpointing import EndpointConfig, EndpointingEngine, TurnEvent, TurnEventType
from app.audio.vad import AdaptiveVad, VadConfig, VadEvent
from app.core.config import Settings
from app.core.exceptions import AppError, AudioFormatError, Component, classify_exception
from app.core.logging import bind_call
from app.core.pii_crypto import pii_encryptor
from app.core.security import SecureVault, redact_pii
from app.core.telemetry import Metric, metrics
from app.intelligence.conversation_memory import ConversationMemory
from app.intelligence.escalation import EscalationPolicy
from app.intelligence.language_detector import LanguageTracker
from app.intelligence.sentiment import SentimentTracker
from app.intelligence.voice_tone import VoiceToneTracker
from app.llm.context_manager import ConversationContext
from app.llm.output_validator import OutputValidator
from app.llm.streaming import ChatStreamer, StreamDone
from app.orchestrator.conversation_manager import ConversationManager
from app.orchestrator.interruption_manager import InterruptionManager
from app.orchestrator.state_machine import CallState, CallStateMachine
from app.orchestrator.task_manager import TaskSupervisor
from app.orchestrator.turn_manager import TurnManager
from app.speech.speech_events import SttEngine, SttError, SttFinal, SttPartial, TtsEngine
from app.telephony.audio_protocol import AudioFrame, AudioMetadata, DtmfTone, validate_metadata
from app.telephony.call_transfer import TransferCoordinator, TransferOutcome
from app.telephony.media_handler import PlaybackController
from app.telephony.websocket_bridge import MediaBridge, MediaTransport
from app.tools.context import MAX_VERIFY_ATTEMPTS, ToolContext
from app.tools.registry import ToolRegistry, ToolResult

if TYPE_CHECKING:
    from app.cache.session_store import SessionStore
    from app.database.repositories.calls import CallRepository, CustomerRepository
    from app.database.repositories.tickets import TicketRepository
    from app.events.service_bus import PostCallDispatcher
    from app.retrieval.embeddings import EmbeddingService
    from app.retrieval.retriever import KnowledgeRetriever
    from app.storage.storage_service import BackgroundBlobWriter, CallArtifactStorage
    from app.telephony.call_automation import AcsCallAutomation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CallInfo:
    call_id: str
    call_connection_id: str | None
    correlation_id: str | None
    caller_id_hash: str | None  # HMAC of the caller's ACS participant raw id (unmixed-audio filter)
    caller_phone_hash: str | None  # salted HMAC of the number (lookup key); the raw number is not kept
    caller_phone_masked: str | None
    started_at: datetime
    caller_phone_enc: str | None = None  # AES-GCM ciphertext of the caller ID (registration contact number)


@dataclass
class SessionDeps:
    """Process-wide services injected into every session (optional ones may be None)."""

    settings: Settings
    store: SessionStore | None
    stt_factory: Callable[[], SttEngine]
    tts_factory: Callable[[], TtsEngine]
    llm: ChatStreamer | None
    tools: ToolRegistry
    transfer: TransferCoordinator
    retriever: KnowledgeRetriever | None = None
    embeddings: EmbeddingService | None = None
    tickets: TicketRepository | None = None
    calls: CallRepository | None = None
    customers: CustomerRepository | None = None
    artifacts: CallArtifactStorage | None = None
    blob_writer: BackgroundBlobWriter | None = None
    dispatcher: PostCallDispatcher | None = None
    acs: AcsCallAutomation | None = None
    greeting_audio: dict[str, bytes] = field(default_factory=dict)  # language -> PCM (pre-synthesized)
    replica: str = "local"


class CallSession:
    def __init__(self, info: CallInfo, deps: SessionDeps, transport: MediaTransport) -> None:
        cfg = deps.settings
        a = cfg.audio
        self.info = info
        self.deps = deps
        self.frame_ms = a.frame_ms
        self.frame_bytes = cfg.frame_bytes
        self.audio_ms = 0
        self.last_stt_language: str | None = None
        self.end_reason: str | None = None
        self.customer_id: str | None = None

        self.state = CallStateMachine()
        self.turns = TurnManager()
        self.bridge = MediaBridge(transport, cfg.acs.outbound_json_casing)
        self.vad = AdaptiveVad(
            VadConfig(
                sample_rate=a.sample_rate,
                frame_ms=a.frame_ms,
                threshold=a.vad_threshold,
                onset_frames=a.vad_onset_frames,
                offset_frames=a.vad_offset_frames,
                min_snr_db=a.vad_min_snr_db,
                absolute_floor_dbfs=a.vad_absolute_floor_dbfs,
            )
        )
        self.endpointing = EndpointingEngine(
            EndpointConfig(
                frame_ms=a.frame_ms,
                base_silence_ms=a.endpoint_base_silence_ms,
                min_silence_ms=a.endpoint_min_silence_ms,
                max_silence_ms=a.endpoint_max_silence_ms,
                short_ack_silence_ms=a.endpoint_short_ack_silence_ms,
                min_utterance_ms=a.min_utterance_ms,
                max_utterance_ms=a.max_utterance_ms,
                stt_final_grace_ms=a.stt_final_grace_ms,
                no_input_timeout_ms=a.no_input_timeout_ms,
                speculative_silence_ms=a.speculative_after_ms or None,
                barge_in_enabled=a.barge_in_enabled,
                barge_in_min_speech_ms=a.barge_in_min_speech_ms,
                barge_in_confirm_speech_ms=a.barge_in_confirm_speech_ms,
            )
        )
        self.stt = deps.stt_factory()
        self.tts = deps.tts_factory()
        self.supervisor = TaskSupervisor(f"call-{info.call_id[:8]}", self._on_critical_failure)

        self.context = ConversationContext(
            cfg.company_name, cfg.openai.context_token_budget, cfg.openai.keep_recent_turns
        )
        self.context.language = cfg.default_language
        self.language = LanguageTracker(cfg.default_language)
        self.validator = OutputValidator()
        self.vault = SecureVault()
        self.memory = ConversationMemory()
        self.sentiment = SentimentTracker()
        self.voice_tone = VoiceToneTracker()
        self.escalation = EscalationPolicy()

        self.conversation = ConversationManager(self)
        self.playback = PlaybackController(
            self.bridge,
            self.turns,
            a.frame_ms,
            a.playback_lead_ms,
            a.playback_queue_frames,
            on_first_audio=self.conversation.on_first_audio,
            on_sentence_played=self.conversation.on_sentence_played,
            on_generation_done=self.conversation.on_generation_done,
        )
        self.interruptions = InterruptionManager(
            self.state,
            self.turns,
            self.playback,
            self.bridge,
            self.tts,
            cancel_generation_task=self.conversation.cancel_generation_task,
            reconcile_history=self.conversation.reconcile_after_interruption,
            spawn=self.supervisor.spawn,  # type: ignore[arg-type]
        )
        self.tool_ctx = ToolContext(
            call_id=info.call_id,
            customer_id=None,
            language=cfg.default_language,
            vault=self.vault,
            validator=self.validator,
            escalation=self.escalation,
            retriever=deps.retriever,
            tickets=deps.tickets,
            embeddings=deps.embeddings,
            request_handoff=self.conversation.request_handoff,
            identity_required=deps.customers is not None,
            caller_phone_hash=info.caller_phone_hash,
            caller_phone_masked=info.caller_phone_masked,
            caller_phone_enc=info.caller_phone_enc,
            customers=deps.customers,
            hash_phone=self._hash_spoken_phone,
            encrypt_pii=pii_encryptor(cfg.security.pii_encryption_key),
            on_identified=self._on_customer_identified,
        )
        self.context.identity = self.identity_status()
        self.state.add_listener(self._on_state_change)

        self._inbound: asyncio.Queue[bytes] = asyncio.Queue(maxsize=a.inbound_queue_frames)
        self._turn_events: asyncio.Queue[TurnEvent] = asyncio.Queue(maxsize=64)
        self._reframer = Reframer(self.frame_bytes)
        self._gaps = GapDetector(a.frame_ms)
        self._last_frame_wall = 0.0
        self._speech_onset_wall: float | None = None
        self._speech_end_wall: float | None = None
        self._first_partial_seen = False
        self._ended = asyncio.Event()
        self._finalized = False
        self._participant_match: dict[str, bool] = {}

        self.transcript: list[dict[str, Any]] = []  # redacted copy; Redis is the shared store
        self.events: list[dict[str, Any]] = []
        self.tool_records: list[dict[str, Any]] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
        self.frames_in = 0
        self.inbound_overflow = 0
        self._persist_q: asyncio.Queue[Callable[[], Awaitable[Any]]] = asyncio.Queue(maxsize=1000)
        self._mirror_pending: tuple[str, int] | None = None
        self._mirror_event = asyncio.Event()

    # ================================================================== lifecycle

    async def run(self) -> None:
        """Run until the call ends; always finalizes."""
        bind_call(self.info.call_id, self.info.correlation_id)
        loop = asyncio.get_running_loop()
        self._last_frame_wall = loop.time()
        try:
            await self.stt.start()
            sv = self.supervisor
            sv.spawn(self._read_media(), "media-reader", critical=True)
            sv.spawn(self._audio_pipeline(), "audio-pipeline", critical=True)
            sv.spawn(self._stt_loop(), "stt-events", critical=True)
            sv.spawn(self._turn_loop(), "turn-loop", critical=True)
            sv.spawn(self.playback.run(), "playback", critical=True)
            sv.spawn(self._clock_watchdog(), "clock-watchdog")
            sv.spawn(self._persistence(), "persistence")
            sv.spawn(self._bootstrap(), "bootstrap")
            await self._ended.wait()
        except AppError as exc:
            logger.error("session failed to start", extra={"error": str(exc)})
            self.end_reason = self.end_reason or f"start_failed:{exc.component}"
        finally:
            await self._finalize()

    def end(self, reason: str) -> None:
        if not self._ended.is_set():
            self.end_reason = self.end_reason or reason
            logger.info("call ending", extra={"reason": reason})
            self._ended.set()

    def _on_critical_failure(self, task_name: str, exc: BaseException) -> None:
        self.end(f"task_failed:{task_name.rsplit(':', maxsplit=1)[-1]}")

    async def hang_up(self, reason: str) -> None:
        if self.deps.acs is not None and self.info.call_connection_id:
            try:
                await self.deps.acs.hang_up(self.info.call_connection_id)
            except AppError as exc:
                logger.error("hang up failed", extra={"error": str(exc)})
        self.end(reason)

    def handle_command(self, command: dict[str, Any]) -> None:
        """Session-level commands routed from webhooks (possibly received on another replica).
        Transfer results are resolved by the SessionManager's process-wide waiter registry."""
        kind = command.get("type")
        if kind == "call_disconnected":
            self.end(str(command.get("reason", "caller_hung_up")))
        elif kind == "media_failed":
            self.end("media_streaming_failed")
        else:
            logger.debug("ignoring unknown session command", extra={"command_type": kind})

    # ================================================================== media ingestion

    def _is_caller(self, participant_raw_id: str | None) -> bool:
        """Unmixed audio: keep only the caller's channel. Raw ids embed phone numbers, so they are
        compared by HMAC (computed once per distinct participant)."""
        if self.deps.settings.acs.audio_channel != "unmixed" or not self.info.caller_id_hash or not participant_raw_id:
            return True
        known = self._participant_match.get(participant_raw_id)
        if known is None:
            from app.database.repositories.calls import hash_identifier

            pepper = self.deps.settings.security.phone_hash_pepper
            digest = hash_identifier(participant_raw_id, pepper.get_secret_value().encode() if pepper else b"")
            known = self._participant_match[participant_raw_id] = digest == self.info.caller_id_hash
        return known

    async def _read_media(self) -> None:
        try:
            async for msg in self.bridge.messages():
                if isinstance(msg, AudioFrame):
                    if not self._is_caller(msg.participant_raw_id):
                        continue
                    for _ in range(self._gaps.missing_frames(msg.timestamp)):
                        self._enqueue_inbound(b"\x00" * self.frame_bytes)
                    # ACS may mark frames silent; an empty payload still advances the audio clock.
                    self._enqueue_inbound(msg.pcm or b"\x00" * self.frame_bytes)
                elif isinstance(msg, AudioMetadata):
                    validate_metadata(msg, self.deps.settings.audio.sample_rate)
                    logger.info("media stream metadata", extra={"sample_rate": msg.sample_rate, "frame": msg.length})
                elif isinstance(msg, DtmfTone):
                    await self._on_dtmf(msg.tone)
        except AudioFormatError as exc:
            logger.error("unsupported media stream", extra={"error": str(exc)})
            await self.hang_up("audio_format_error")
            return
        self.end("media_disconnected")

    def _enqueue_inbound(self, pcm: bytes) -> None:
        try:
            self._inbound.put_nowait(pcm)
        except asyncio.QueueFull:
            # The pipeline fell > inbound_queue_frames behind real time: drop the oldest frame so
            # latency stays bounded (better a 20 ms glitch than seconds of lag).
            self.inbound_overflow += 1
            self._inbound.get_nowait()
            self._inbound.put_nowait(pcm)

    async def _on_dtmf(self, tone: str) -> None:
        self.record_event("dtmf", {"tone": tone})
        if tone == "0":
            await self.conversation.request_handoff("caller_request", "Caller pressed 0 for an agent.", notify=True)

    async def _audio_pipeline(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pcm = await self._inbound.get()
            self._last_frame_wall = loop.time()
            for frame in self._reframer.push(pcm):
                self.frames_in += 1
                self.audio_ms += self.frame_ms
                self.stt.push_audio(frame)
                t0 = time.perf_counter()
                result = self.vad.process(frame)
                self.voice_tone.observe_frame(self.audio_ms, result.energy_db, result.voiced)
                if result.event is VadEvent.SPEECH_START:
                    proc_ms = (time.perf_counter() - t0) * 1000.0
                    metrics.observe(Metric.VAD_SPEECH_ONSET, result.event_offset_frames * self.frame_ms + proc_ms)
                    self._speech_onset_wall = loop.time() - result.event_offset_frames * self.frame_ms / 1000.0
                    self._first_partial_seen = False
                elif result.event is VadEvent.SPEECH_END:
                    self._speech_end_wall = loop.time() - result.event_offset_frames * self.frame_ms / 1000.0
                self._dispatch(self.endpointing.on_frame(result, self.audio_ms))

    async def _clock_watchdog(self) -> None:
        """If frames stop arriving, keep the audio clock moving so timers still fire."""
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(0.1)
            stalled = loop.time() - self._last_frame_wall
            if stalled > 0.25:
                self.audio_ms += int(stalled * 1000)
                self._last_frame_wall = loop.time()
                self._dispatch(self.endpointing.tick(self.audio_ms))

    # ================================================================== STT

    async def _stt_loop(self) -> None:
        async for ev in self.stt.events():
            if isinstance(ev, SttPartial):
                if not self._first_partial_seen and self._speech_onset_wall is not None:
                    self._first_partial_seen = True
                    metrics.observe(Metric.STT_PARTIAL, (ev.received_at - self._speech_onset_wall) * 1000.0)
                self.last_stt_language = ev.language or self.last_stt_language
                self._dispatch(self.endpointing.on_partial(ev.text, self.audio_ms))
            elif isinstance(ev, SttFinal):
                if ev.text and self._speech_end_wall is not None:
                    metrics.observe(Metric.STT_FINAL, max(0.0, (ev.received_at - self._speech_end_wall) * 1000.0))
                self.last_stt_language = ev.language or self.last_stt_language
                self._dispatch(self.endpointing.on_final(ev.text, self.audio_ms))
            elif isinstance(ev, SttError):
                self.record_event("stt_error", {"message": ev.message, "retryable": ev.retryable})
                if not ev.retryable:
                    logger.error("speech recognition unavailable; handing off", extra={"error": ev.message})
                    await self.conversation.request_handoff(
                        "stt_unavailable", "Speech recognition failed.", notify=True
                    )

    # ================================================================== turn events

    def _dispatch(self, events: list[TurnEvent]) -> None:
        for ev in events:
            if ev.type is TurnEventType.BARGE_IN:
                detection_ms = float(max(0, ev.at_ms - ev.speech_start_ms))
                if self.interruptions.trigger(ev.reason, detection_ms):
                    self.sentiment.observe_interruption()
                    self.record_event("barge_in", {"reason": ev.reason, "detection_ms": detection_ms})
                continue
            try:
                self._turn_events.put_nowait(ev)
            except asyncio.QueueFull:
                logger.error("turn event queue full; dropping event", extra={"type": ev.type.value})

    async def _turn_loop(self) -> None:
        while True:
            ev = await self._turn_events.get()
            try:
                await self.conversation.handle_turn_event(ev)
            except AppError as exc:
                logger.error("turn handling failed", extra={"error": str(exc), "event": ev.type.value})

    def _on_state_change(self, old: CallState, new: CallState, reason: str) -> None:
        holds_floor = new in (CallState.THINKING, CallState.SPEAKING, CallState.TRANSFERRING)
        self.endpointing.agent_has_floor = holds_floor
        self.vad.threshold_boost = (
            self.deps.settings.audio.barge_in_threshold_boost if new is CallState.SPEAKING else 0.0
        )
        if new is not CallState.LISTENING:
            self.endpointing.disarm_no_input()
        gen = self.turns.current
        self._mirror_pending = (new.value, gen.id if gen else 0)
        self._mirror_event.set()

    # ================================================================== bootstrap

    async def _bootstrap(self) -> None:
        cfg = self.deps.settings
        lang_short = "ar" if cfg.default_language.startswith("ar") else "en"
        greeting = cfg.greeting_ar if lang_short == "ar" else cfg.greeting_en
        cached = self.deps.greeting_audio.get(lang_short)
        if cached:
            # The cached greeting needs no synthesis, so without this the Speech connection would
            # first open on the agent's first answer and that answer would wait for it.
            self.supervisor.spawn(self._warm_tts(), "tts-warmup")
            await self._play_cached(greeting, cached)
        else:
            await self.conversation.speak_text(greeting, kind="greeting")
        try:
            async with asyncio.timeout(3.0):
                await self._load_caller_context()
        except TimeoutError:
            logger.warning("caller context load timed out; continuing without it")
        except AppError as exc:
            logger.warning("caller context unavailable", extra={"error": str(exc)})

    async def _warm_tts(self) -> None:
        try:
            async with asyncio.timeout(5.0):
                await self.tts.warm_up()
        except Exception as exc:  # noqa: BLE001 - optional optimisation; synthesis opens it later anyway
            logger.warning("tts warm-up failed; first answer will open the connection", extra={"error": str(exc)})

    async def _play_cached(self, text: str, pcm: bytes) -> None:
        gen = self.turns.begin_generation("greeting")
        gen.sentences.append(text)
        frames = Reframer(self.frame_bytes)
        chunks = frames.push(pcm)
        tail = frames.flush(pad=True)
        if tail:
            chunks.append(tail)
        for i, chunk in enumerate(chunks):
            if not await self.playback.enqueue(gen, chunk, 0, i == len(chunks) - 1):
                return
        gen.history_message = self.context.add_assistant_message(text)
        self.append_transcript("assistant", text, self.context.language, extra={"kind": "greeting"})
        await self.playback.end_generation(gen)

    def _hash_spoken_phone(self, phone: str) -> str:
        from app.database.repositories.calls import hash_phone

        pepper = self.deps.settings.security.phone_hash_pepper
        return hash_phone(phone, pepper.get_secret_value().encode() if pepper else b"")

    def identity_status(self) -> str:
        """Identity line of the LLM context block (the rules themselves are in the system prompt)."""
        t = self.tool_ctx
        if not t.identity_required:
            return "not checked (customer records unavailable)"
        if t.identity_verified:
            name = self.context.customer_name
            return f"VERIFIED ({t.identity_method}){f', name: {name}' if name else ''}"
        if t.verify_attempts >= MAX_VERIFY_ATTEMPTS:
            return (
                "LOCKED - identification failed 3 times: do not ask for any account or phone number again in "
                "this call (not even for another account); offer a colleague or a call-back ticket"
            )
        if t.account_number_tried:
            return "NOT VERIFIED - an account number was given and did not match (existing customer: never register)"
        if t.caller_record is not None:
            return "NOT VERIFIED - the caller ID matches a customer record (verify with the last 4 account digits)"
        if not t.caller_phone_hash:
            return (
                "NOT VERIFIED - no caller ID (web call): ask for the account number or registered mobile; a new "
                "customer must say a contact mobile (never offer 'the number you are calling from')"
            )
        return "NOT VERIFIED - the caller ID is not registered (ask for the account number or registered mobile)"

    async def _load_caller_context(self) -> None:
        """Caller ID lookup at call start. A match is only a hint: tickets and memory are loaded
        after the caller is verified (``_on_customer_identified``), never on caller ID alone."""
        deps = self.deps
        if not self.info.caller_phone_hash or deps.customers is None:
            return
        customer = await deps.customers.find_by_phone_hash(self.info.caller_phone_hash)
        if customer is None:
            return
        self.tool_ctx.caller_record = customer
        if customer.preferred_language:
            self.language.current = customer.preferred_language
            self.context.language = customer.preferred_language
        self.context.identity = self.identity_status()

    async def _on_customer_identified(self, customer: Any, method: str) -> list[Any]:
        """verify_customer / register_customer succeeded: bind the call to the customer and load
        their tickets and memory into the context. Returns the tickets."""
        from app.database.repositories.calls import spoken_name

        deps = self.deps
        self.customer_id = customer.id
        self.tool_ctx.customer_id = customer.id
        self.context.identified = True
        self.context.customer_name = spoken_name(customer.display_name)
        self.context.identity = self.identity_status()
        self.record_event("caller_verified", {"method": method})
        if deps.calls is not None:
            try:
                await deps.calls.update(self.info.call_id, customer_id=customer.id)
            except (LookupError, AppError) as exc:
                logger.warning("could not link call to customer", extra={"error": str(exc)})
        from app.database.repositories.tickets import describe_tickets

        tickets = await deps.tickets.for_customer(customer.id) if deps.tickets else []
        self.tool_ctx.known_tickets = tickets
        self.context.tickets_text = describe_tickets(tickets)
        self.validator.grounding.register_context(self.context.tickets_text)
        memory = await deps.store.get_customer_memory(customer.id) if deps.store else None
        if memory:
            self.context.memory_text = "; ".join(str(f) for f in memory.get("facts", [])[:10])
        if deps.store is not None:
            await deps.store.set_context(
                self.info.call_id,
                {
                    "customer_id": customer.id,
                    "tickets": [t.ticket_ref for t in tickets],
                    "memory_facts": len(memory.get("facts", [])) if memory else 0,
                },
            )
            await deps.store.update_session(self.info.call_id, {"customer_id": customer.id})
        if deps.embeddings is not None and tickets:
            self.supervisor.spawn(self._embed_tickets(tickets), "embed-tickets")
        return tickets

    async def _embed_tickets(self, tickets: list[Any]) -> None:
        assert self.deps.embeddings is not None
        try:
            vectors = await self.deps.embeddings.embed_documents([t.summary for t in tickets])
        except AppError as exc:
            logger.warning("ticket embedding failed; lexical matching only", extra={"error": str(exc)})
            return
        self.tool_ctx.ticket_vectors = {t.ticket_ref: v for t, v in zip(tickets, vectors, strict=True)}

    # ================================================================== transfer

    async def transfer_to_human(self, reason: str, summary: str) -> TransferOutcome:
        deps = self.deps
        op_ctx = deps.transfer.new_operation_context(self.info.call_id)
        handoff = {
            "call_id": self.info.call_id,
            "reason": reason,
            "summary": summary,
            "facts": self.memory.to_dict(),
            "sentiment": self.sentiment.label,
            "language": self.context.language,
            "customer_id": self.customer_id,
            "recent_transcript": self.transcript[-12:],
            "requested_at": datetime.now(UTC).isoformat(),
        }
        if deps.store is not None:
            try:
                await deps.store.update_session(self.info.call_id, {"handoff_reason": reason, "transfer_op": op_ctx})
                await deps.store.set_context(self.info.call_id, {"handoff": handoff})
            except Exception as exc:  # noqa: BLE001 - screen-pop context is best effort; transfer proceeds
                logger.warning("could not store handoff context", extra={"error": repr(exc)})
        if deps.calls is not None:
            from app.database.models import CallTransfer

            target = deps.settings.acs.transfer_target or ""
            row = CallTransfer(
                call_id=self.info.call_id,
                operation_context=op_ctx,
                target_masked=f"{deps.settings.acs.transfer_target_type}:***{target[-4:]}",
                reason=reason,
                summary=summary,
            )
            try:
                await deps.calls.create_transfer(row)
            except Exception as exc:  # noqa: BLE001 - audit row is best effort; transfer proceeds
                logger.warning("could not persist transfer request", extra={"error": repr(exc)})
        self.record_event("transfer_requested", {"reason": reason, "operation_context": op_ctx})
        outcome = await deps.transfer.execute(
            self.info.call_id, self.info.call_connection_id or "", op_ctx, {"CallId": self.info.call_id}
        )
        self.record_event(
            "transfer_result",
            {"status": outcome.status.value, "code": outcome.result_code, "sub_code": outcome.sub_code},
        )
        if deps.calls is not None:
            try:
                await deps.calls.complete_transfer(
                    op_ctx, outcome.status.value, outcome.result_code, outcome.sub_code, outcome.message[:900]
                )
            except Exception as exc:  # noqa: BLE001 - outcome is also in Redis/Blob; never fail the call
                logger.warning("could not persist transfer outcome", extra={"error": repr(exc)})
        if deps.artifacts is not None and deps.blob_writer is not None:
            artifacts, started = deps.artifacts, self.info.started_at
            record = {**handoff, "operation_context": op_ctx, "outcome": outcome.status.value}
            deps.blob_writer.offer("transfer", lambda: artifacts.save_transfer(self.info.call_id, started, record))
        return outcome

    # ================================================================== recording helpers

    def append_transcript(
        self, role: str, text: str, language: str, t_ms: int | None = None, extra: dict[str, Any] | None = None
    ) -> None:
        segment = {
            "seq": len(self.transcript) + 1,
            "role": role,
            "text": redact_pii(text),
            "language": language,
            "t_ms": t_ms if t_ms is not None else self.audio_ms,
            "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            **(extra or {}),
        }
        self.transcript.append(segment)
        store = self.deps.store
        if store is not None:
            self._persist(lambda: store.append_transcript(self.info.call_id, segment))

    def record_event(self, kind: str, data: dict[str, Any]) -> None:
        event = {
            "type": kind,
            "t_ms": self.audio_ms,
            "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            **data,
        }
        self.events.append(event)
        if len(self.events) > 2000:
            del self.events[:500]

    def record_tool(self, result: ToolResult) -> None:
        result_text = redact_pii(result.content())[:2000]
        record: dict[str, Any] = {
            "tool_call_id": result.call_id,
            "tool": result.name,
            "status": result.status,
            "ok": result.ok,
            "latency_ms": round(result.latency_ms, 1),
            "arguments": result.arguments_redacted,
            "result": result_text,
            "at": datetime.now(UTC).isoformat(),
        }
        self.tool_records.append(record)
        calls = self.deps.calls
        if calls is not None:
            from app.database.models import ToolExecution

            row = ToolExecution(
                call_id=self.info.call_id,
                tool_call_id=result.call_id,
                tool_name=result.name,
                arguments=result.arguments_redacted,
                status=result.status,
                result_summary=result_text[:1000],
                latency_ms=result.latency_ms,
            )
            self._persist(lambda: calls.record_tool_execution(row))

    def record_usage(self, done: StreamDone) -> None:
        self.usage["prompt_tokens"] += done.prompt_tokens
        self.usage["completion_tokens"] += done.completion_tokens
        self.usage["llm_calls"] += 1

    def persist_facts(self) -> None:
        store = self.deps.store
        if store is not None:
            facts = self.memory.to_dict()
            self._persist(lambda: store.set_facts(self.info.call_id, facts))

    def _persist(self, job: Callable[[], Awaitable[Any]]) -> None:
        try:
            self._persist_q.put_nowait(job)
        except asyncio.QueueFull:
            logger.error("persistence queue full; dropping write (data remains in memory for finalization)")

    async def _persistence(self) -> None:
        """Single writer: coalesced state mirror + ordered transcript/fact writes."""
        store = self.deps.store
        while True:
            get_job = asyncio.create_task(self._persist_q.get())
            mirror = asyncio.create_task(self._mirror_event.wait())
            try:
                done, _ = await asyncio.wait({get_job, mirror}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in (get_job, mirror):
                    if not t.done():
                        t.cancel()
            if mirror in done and self._mirror_pending is not None and store is not None:
                self._mirror_event.clear()
                state, gen_id = self._mirror_pending
                self._mirror_pending = None
                await self._safe_write(functools.partial(store.mirror_state, self.info.call_id, state, gen_id))
            elif mirror in done:
                self._mirror_event.clear()
            if get_job in done and not get_job.cancelled():
                await self._safe_write(get_job.result())

    async def _safe_write(self, job: Callable[[], Awaitable[Any]]) -> None:
        try:
            async with asyncio.timeout(2.0):
                await job()
        except Exception as exc:  # noqa: BLE001 - Redis/SQL hiccup must never break the live call
            logger.warning(
                "session persistence write failed", extra={"error": repr(classify_exception(exc, Component.REDIS))}
            )

    # ================================================================== finalization

    async def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        self.state.try_transition(CallState.ENDED, self.end_reason or "ended")
        reason = self.end_reason or "ended"
        await self.supervisor.shutdown()
        for closer in (self.stt.stop, self.tts.close, self.bridge.close):
            try:
                async with asyncio.timeout(3.0):
                    await closer()
            except Exception as exc:  # noqa: BLE001 - each resource is closed independently
                logger.warning(
                    "resource close failed",
                    extra={"resource": getattr(closer, "__qualname__", "?"), "error": repr(exc)},
                )
        self.vault.clear()
        ended_at = datetime.now(UTC)
        stats = {
            "frames_in": self.frames_in,
            "frames_out": self.bridge.frames_sent,
            "stop_audio_sent": self.bridge.stop_audio_sent,
            "barge_ins": len(self.interruptions.records),
            "turns": self.turns.turn_id,
            "inbound_overflow": self.inbound_overflow,
            "stale_frames_dropped": self.playback.stale_dropped,
            "usage": self.usage,
            "task_failures": self.supervisor.failures,
        }
        await self._persist_final(reason, ended_at, stats)
        logger.info("call finalized", extra={"reason": reason, **{k: v for k, v in stats.items() if k != "usage"}})

    async def _persist_final(self, reason: str, ended_at: datetime, stats: dict[str, Any]) -> None:
        deps, call_id, started = self.deps, self.info.call_id, self.info.started_at
        status = "transferred" if reason == "transferred" else "ended"
        store = deps.store
        if store is not None:
            await self._safe_write(
                lambda: store.update_session(
                    call_id,
                    {
                        "state": "ended",
                        "status": status,
                        "end_reason": reason,
                        "ended_at": ended_at.isoformat(),
                    },
                )
            )
            # Make sure the Redis transcript is complete for the post-call worker even if some
            # live appends were dropped while Redis was degraded.
            pending = self._persist_q.qsize()
            while not self._persist_q.empty():
                await self._safe_write(self._persist_q.get_nowait())
            if pending:
                logger.info("flushed pending session writes", extra={"count": pending})
        if deps.calls is not None:
            calls = deps.calls
            from app.database.models import CallSession as CallSessionRow

            try:
                async with asyncio.timeout(10.0):
                    await calls.mark_ended(call_id, reason, status)
                    await calls.save_messages(
                        call_id,
                        [
                            {
                                "seq": s["seq"],
                                "role": s["role"],
                                "text": s["text"],
                                "language": s.get("language"),
                                "offset_ms": s.get("t_ms"),
                                "interrupted": s.get("interrupted", False),
                            }
                            for s in self.transcript
                        ],
                    )
                    await calls.record_session(
                        CallSessionRow(
                            call_id=call_id,
                            replica=deps.replica,
                            ended_at=ended_at,
                            end_reason=reason,
                            frames_in=self.frames_in,
                            frames_out=self.bridge.frames_sent,
                            barge_ins=len(self.interruptions.records),
                            turns=self.turns.turn_id,
                            latency=metrics.summary(),
                        )
                    )
            except Exception as exc:  # noqa: BLE001 - post-call worker reconciles from Redis
                logger.error(
                    "sql finalization failed (post-call worker will reconcile from Redis)",
                    extra={"error": repr(classify_exception(exc, Component.SQL))},
                )
        if deps.artifacts is not None and deps.blob_writer is not None:
            artifacts, transcript, tools, events = (
                deps.artifacts,
                list(self.transcript),
                list(self.tool_records),
                list(self.events),
            )
            metadata = {
                "call_id": call_id,
                "correlation_id": self.info.correlation_id,
                "started_at": started.isoformat(),
                "ended_at": ended_at.isoformat(),
                "end_reason": reason,
                "customer_id": self.customer_id,
                "language": self.context.language,
                "stats": stats,
                "replica": deps.replica,
            }
            doc = {"call_id": call_id, "language": self.context.language, "segments": transcript}
            writer = deps.blob_writer
            await writer.submit("transcript", lambda: artifacts.save_transcript(call_id, started, doc))
            await writer.submit("segments", lambda: artifacts.save_segments(call_id, started, transcript))
            await writer.submit("metadata", lambda: artifacts.save_metadata(call_id, started, metadata))
            if tools:
                await writer.submit("tools", lambda: artifacts.save_tool_log(call_id, started, tools))
            if events:
                writer.offer("events", lambda: artifacts.append_events(call_id, started, events))
        await self._dispatch_post_call(reason, ended_at)

    async def _dispatch_post_call(self, reason: str, ended_at: datetime) -> None:
        deps = self.deps
        if deps.dispatcher is None:
            return
        from app.events.event_grid import call_completed_event

        if deps.store is not None:
            try:
                if not await deps.store.claim_once("call_completed", self.info.call_id):
                    return  # another path (callback handler) already dispatched it
            except Exception as exc:  # noqa: BLE001 - dedupe is an optimisation; consumer is idempotent
                logger.warning(
                    "dedupe claim failed; dispatching anyway (consumer is idempotent)", extra={"error": repr(exc)}
                )
        event = call_completed_event(
            deps.settings.messaging.event_source,
            self.info.call_id,
            {
                "call_connection_id": self.info.call_connection_id,
                "started_at": self.info.started_at.isoformat(),
                "ended_at": ended_at.isoformat(),
                "end_reason": reason,
                "customer_id": self.customer_id,
                "language": self.context.language,
                "transferred": reason == "transferred",
            },
        )
        try:
            path = await deps.dispatcher.dispatch(event)
            logger.info("post-call event dispatched", extra={"path": path})
        except Exception as exc:  # noqa: BLE001 - dispatcher already falls back to the outbox
            logger.error("post-call dispatch failed", extra={"error": repr(exc)})
