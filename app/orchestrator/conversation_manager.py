"""Conversation orchestration: turns -> LLM (streaming, tools) -> validated sentences -> TTS -> playback.

Pipeline per agent response (one :class:`Generation`)::

    LLM token stream --> SentenceChunker --> OutputValidator --> sentence queue (bounded)
                                                                     |
                               TTS worker: synthesize sentence, reframe PCM to 20 ms frames
                                                                     |
                                     PlaybackController (paced, generation-checked) --> ACS

The LLM keeps generating while earlier sentences are already being spoken. Every stage checks
``turns.is_current(gen.id)`` so a barge-in invalidates all in-flight output at once.

Deterministic control stays here, not in the LLM: escalation policy, no-input reprompts,
incomplete-sentence prompting, transfer execution, and grounding validation of each sentence.

Policy questions (``grounding.is_policy_question``) get a ``search_kb`` lookup executed by the
orchestrator *before* the first LLM round, so the model always answers with the retrieval
result (evidence, or an explicit "no evidence") in its context; the output validator then
blocks any policy claim not supported by that evidence before it reaches TTS.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from typing import TYPE_CHECKING, Any

from app.audio.audio_processor import Reframer
from app.audio.endpointing import TurnEvent
from app.core.exceptions import AppError
from app.core.security import normalize_digits, redact_pii
from app.core.telemetry import Metric, metrics
from app.intelligence import lexicon
from app.intelligence.entity_extractor import extract_entities
from app.intelligence.intent_detector import Intent, detect_intents
from app.intelligence.spoken_numbers import digits_from_speech
from app.llm import grounding, prompts
from app.llm.response_chunker import SentenceChunker
from app.llm.streaming import StreamDone, TextDelta, ToolCallRequest
from app.orchestrator.state_machine import CallState
from app.orchestrator.turn_manager import Generation
from app.speech.spoken_text import speakable
from app.telephony.call_transfer import TransferOutcome
from app.tools.context import MAX_VERIFY_ATTEMPTS
from app.tools.identity import ACCOUNT_NUMBER_DIGITS
from app.tools.resolve_ticket import caller_confirms_solved

if TYPE_CHECKING:
    from app.orchestrator.engine import CallSession

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 4
# Speech-recognition finals arrive up to ~1.1 s after the speech (measured live): wait this long for
# a late transcript before asking the caller to repeat.
LATE_TRANSCRIPT_WAIT_S = 1.0
_FILLERS = {"ar": "لحظة واحدة يا فندم.", "en": "One moment, please."}
_HANDOFF_NOTICE = {
    "ar": "تمام، هحوّل حضرتك لزميل من خدمة العملاء دلوقتي.",
    "en": "Alright, I'm connecting you to a colleague now.",
}
_REPEAT_REQUEST = {
    "ar": "معلش، الصوت مكانش واضح. ممكن حضرتك تعيد تاني؟",
    "en": "Sorry, I couldn't catch that. Could you say it again?",
}
# After the caller interrupted the agent but their words were not recognised: the agent has
# stopped talking, so silence here would leave both sides waiting (observed live).
_AFTER_INTERRUPTION = {
    "ar": "اتفضل يا فندم، سامع حضرتك.",
    "en": "Go ahead, I'm listening.",
}
_GOODBYE_END = re.compile(r"(مع السلامه|سلام|bye|goodbye)$")


def is_closing(raw: str) -> bool:
    """A goodbye that ends the call: a short one ("شكرا مع السلامة"), or a goodbye that ENDS a short
    sentence. Live 2026-11-09: "لأ، شكر ا. مع السلامة." (STT split "شكراً") was 5 words and the call
    stayed open. "مع السلامة بس عندي سؤال" still does not end it."""
    words = lexicon.words(raw)
    return len(words) <= 4 or (len(words) <= 7 and bool(_GOODBYE_END.search(" ".join(words))))


class ConversationManager:
    def __init__(self, session: CallSession) -> None:
        self.s = session
        self._gen_task: asyncio.Task[None] | None = None
        self._pending_handoff: tuple[str, str] | None = None
        self._handoff_started = False
        self._hangup_after_speech = False
        self._no_input_count = 0
        self._noise_turns = 0
        self._after_barge_in = False  # agent was cut off and the caller has not been understood yet
        self._spec: Generation | None = None
        self._spec_text = ""
        self._spec_user_msg = ""
        self.speculation = {"started": 0, "promoted": 0, "discarded": 0}
        self._escalation_noted: set[str] = set()  # policy escalations already explained to the model
        self._number_pieces = ""  # digits of a number dictated across turns, joined so far
        self._number_open = False  # the last caller turn was an unfinished piece of a number

    # ================================================================== turn events

    async def handle_turn_event(self, ev: TurnEvent) -> None:
        from app.audio.endpointing import TurnEventType as T

        state = self.s.state.state
        if state in (CallState.ENDED, CallState.TRANSFERRING):
            return
        if ev.type is T.END_OF_TURN:
            await self._on_end_of_turn(ev)
        elif ev.type is T.PROVISIONAL_END:
            self._start_speculation(ev)
        elif ev.type is T.SPEECH_RESUMED:
            self._discard_speculation("caller_continued")
        elif ev.type is T.NO_INPUT:
            await self._on_no_input()
        elif ev.type is T.NOISE_DISCARDED:
            self._discard_speculation("noise")
            await self._on_noise(ev)
        elif ev.type is T.BACKCHANNEL:
            self._discard_speculation("backchannel")
            self.s.record_event("backchannel", {"text": redact_pii(ev.text), "voiced_ms": ev.voiced_ms})
        elif ev.type is T.SPEECH_STARTED:
            self._no_input_count = 0

    # ================================================================== speculative generation

    def _start_speculation(self, ev: TurnEvent) -> None:
        """Start generating before the end of turn is certain; audio is held until promotion."""
        s = self.s
        if (
            s.deps.llm is None
            or self._spec is not None
            or s.state.state is not CallState.LISTENING
            or s.turns.current is not None
            or s.context.last_user_unanswered() is not None
        ):
            return
        redacted = self._for_llm(ev.text, commit=False)
        if not redacted:
            return
        s.context.add_user(redacted)
        gen = s.turns.begin_generation("response")
        gen.speculative = True
        self._spec, self._spec_text, self._spec_user_msg = gen, lexicon.normalize_text(ev.text), redacted
        self._gen_task = s.supervisor.spawn(self._respond(gen), f"spec-{gen.id}")
        self.speculation["started"] += 1

    def _for_llm(self, raw: str, commit: bool = True) -> str:
        """The caller's words as the model sees them: PII redacted, and a dictated number converted to
        digits by code ("تسعة مليون وتمانية" -> "(digits heard: 9000008)") - not left to the model.

        Pieces said in consecutive turns ("تسعة" ... "صفر صفر" ...) are joined. ``commit`` is False for a
        speculative pass over the same words (the final pass stores the number once).
        """
        text = raw.strip()
        s = self.s
        asked = s.endpointing.expecting_digits or lexicon.asks_for_number(text)
        digits = digits_from_speech(text) if asked else None
        if not digits:
            if commit and asked and not lexicon.is_backchannel(text):
                self._number_open = False
            return redact_pii(text)
        piece = lexicon.is_digit_fragment(text)
        heard = self._number_pieces + digits if piece and self._number_open else digits
        if commit:
            self._number_pieces = heard
            self._number_open = piece and len(heard) < ACCOUNT_NUMBER_DIGITS
            s.tool_ctx.heard_number = heard
            # A mobile said as words ("صفر واحد صفر ...") has no digits in the raw text: the tools
            # read the raw value from the vault, so it must hold the converted one.
            s.vault.capture(heard)
        if heard != re.sub(r"\D", "", normalize_digits(text)):
            text = f"{text} (digits heard: {heard})"
        return redact_pii(text)

    def _discard_speculation(self, reason: str) -> None:
        gen, self._spec = self._spec, None
        if gen is None:
            return
        s = self.s
        if s.turns.current is gen:
            s.turns.invalidate()
        if self._gen_task is not None and not self._gen_task.done():
            self._gen_task.cancel()
        self._gen_task = None
        s.context.remove_last_user(self._spec_user_msg)
        if gen.sentences:
            s.supervisor.spawn(s.tts.cancel(), f"spec-tts-cancel-{gen.id}")
        if (
            self._pending_handoff is not None
            and self._pending_handoff[0] == "knowledge_gap"
            and not self._handoff_started
        ):
            self._pending_handoff = None  # requested by a lookup of the discarded speculative turn
        self.speculation["discarded"] += 1
        s.record_event("speculation_discarded", {"reason": reason})

    async def _on_end_of_turn(self, ev: TurnEvent) -> None:
        s = self.s
        loop = asyncio.get_running_loop()
        turn_ended_at = loop.time()
        metrics.observe(Metric.END_OF_TURN, float(ev.at_ms - ev.speech_end_ms) if ev.speech_end_ms else 0.0)
        raw = ev.text.strip()
        spec, self._spec = self._spec, None
        # Near-identical final (a letter or a comma apart, same digits) keeps the early answer: live
        # calls discarded most speculations on such differences and lost ~1.2 s of LLM time each.
        promote = spec is not None and lexicon.same_utterance(raw, self._spec_text) and s.turns.is_current(spec.id)
        if spec is not None and not promote:
            self._spec = spec
            self._discard_speculation("final_text_differs")
        if not raw:
            return
        self._noise_turns = 0
        self._after_barge_in = False
        s.escalation.reset_unintelligible()

        # --- understanding (raw text stays in this process; only redacted text moves on)
        s.vault.capture(raw)
        if s.memory.remember(extract_entities(raw)):
            s.context.facts_text = s.memory.describe()
            s.persist_facts()
        language = s.language.observe(raw, s.last_stt_language)
        s.context.language = language
        intents = detect_intents(raw)
        s.sentiment.observe_utterance(raw)
        voice_cue = s.voice_tone.describe_turn(ev.speech_start_ms, ev.speech_end_ms)
        s.context.mood_text = f"{s.sentiment.describe()}; acoustic cue: {voice_cue}"  # cues are uncertain, not emotion labels
        redacted = self._for_llm(raw)
        s.turns.new_turn()
        s.validator.ticket_created_this_turn = False
        # The caller's own figures may be repeated back, but what they claim is not a record fact.
        s.validator.grounding.register_context(redacted, kind="caller")
        s.append_transcript(
            "user",
            redact_pii(raw),  # what the caller said; the "(digits heard: ...)" hint is for the model only
            language,
            t_ms=ev.speech_start_ms,
            extra={"from_partial": ev.from_partial, "incomplete": ev.incomplete},
        )

        if promote and spec is not None:
            decision = s.escalation.observe_turn(intents, s.sentiment)
            if decision.escalate:
                self._spec = spec
                self._discard_speculation("escalation")
                s.context.add_user(redacted)
                await self._policy_escalation(decision.reason, turn_ended_at)
                return
            if intents.has(Intent.GOODBYE) and is_closing(raw):
                self._hangup_after_speech = True
            # The response is already being generated: release its audio now.
            s.context.correct_last_user(self._spec_user_msg, redacted)  # history keeps the final text
            spec.turn_id = s.turns.turn_id
            spec.turn_ended_at = turn_ended_at
            s.state.try_transition(CallState.THINKING, "speculation_promoted")
            spec.released.set()
            self.speculation["promoted"] += 1
            return

        pending = s.context.last_user_unanswered()
        if pending is not None:
            # The caller spoke again before we answered (two consecutive turns): merge.
            s.context.replace_last_user(f"{pending} {redacted}")
        else:
            s.context.add_user(redacted)

        if ev.incomplete and len(lexicon.words(raw)) <= 3 and pending is None:
            # Caller trailed off after a few words ("I want to..."): invite them to continue,
            # keep their words pending so the next turn is merged into one request.
            await self.speak_text(prompts.CONTINUE_PROMPT[s.language.short], kind="prompt", record=False)
            return

        decision = s.escalation.observe_turn(intents, s.sentiment)
        if decision.escalate:
            await self._policy_escalation(decision.reason, turn_ended_at)
            return
        if intents.has(Intent.GOODBYE) and is_closing(raw):
            self._hangup_after_speech = True
        if s.state.state in (CallState.THINKING, CallState.SPEAKING):
            # A new complete turn while a response is active: same handling as a barge-in.
            s.interruptions.trigger("new_turn", 0.0)
        self.start_response(turn_ended_at)

    async def _on_no_input(self) -> None:
        s = self.s
        if s.state.state is not CallState.LISTENING:
            return
        self._no_input_count += 1
        if self._no_input_count > s.deps.settings.audio.no_input_max_reprompts:
            self._hangup_after_speech = True
            await self.speak_text(prompts.NO_INPUT_GOODBYE[s.language.short], kind="prompt")
        else:
            await self.speak_text(prompts.REPROMPT[s.language.short], kind="prompt")

    async def _on_noise(self, ev: TurnEvent) -> None:
        s = self.s
        s.record_event("noise_discarded", {"reason": ev.reason, "voiced_ms": ev.voiced_ms})
        if (
            ev.reason == "no_transcript"
            and self._after_barge_in
            and s.state.state in (CallState.LISTENING, CallState.INTERRUPTED)
        ):
            # The caller cut the agent off, then nothing was recognised: hand the floor back once.
            self._after_barge_in = False
            self._prompt_unless_words_arrive(_AFTER_INTERRUPTION[s.language.short])
            return
        # Substantial speech that produced no transcript: the caller said something we could
        # not recognise (noise, poor line). Ask once; escalate if it keeps happening.
        if ev.reason == "no_transcript" and ev.voiced_ms >= 700 and s.state.state is CallState.LISTENING:
            self._noise_turns += 1
            decision = s.escalation.observe_unintelligible()
            if decision.escalate:
                await self.request_handoff(decision.reason, "Caller audio repeatedly unintelligible.", notify=True)
            elif self._noise_turns == 1:
                self._prompt_unless_words_arrive(_REPEAT_REQUEST[s.language.short])

    def _prompt_unless_words_arrive(self, text: str) -> None:
        """Say a "please repeat" style prompt a moment later, unless the caller's words arrive first.

        Live 2026-11-09: the agent started "معلش، الصوت مكانش واضح" and the transcript of what the
        caller had said arrived ~0.5 s later (speech recognition finals take up to ~1.1 s), so the agent
        cut itself off. A late transcript becomes a normal turn; then this prompt is not needed.
        """
        s = self.s
        turn_before = s.turns.turn_id

        async def later() -> None:
            await asyncio.sleep(LATE_TRANSCRIPT_WAIT_S)
            if s.turns.turn_id == turn_before and s.state.state is CallState.LISTENING and s.turns.current is None:
                await self.speak_text(text, kind="prompt")

        s.supervisor.spawn(later(), "noise-prompt")

    # ================================================================== generation lifecycle

    def cancel_generation_task(self) -> None:
        task, self._gen_task = self._gen_task, None
        if task is not None and not task.done():
            task.cancel()
        if self._pending_handoff is not None and not self._handoff_started:
            # Caller interrupted the "I'm transferring you" sentence: do not transfer blindly.
            self._pending_handoff = None
            self.s.context.add_note("The transfer to a human was NOT started because the caller interrupted.")
        self._hangup_after_speech = False

    def reconcile_after_interruption(self, gen: Generation) -> None:
        """Make the history reflect what the caller actually heard."""
        self._after_barge_in = True
        ctx = self.s.context
        for call_id, name in list(gen.pending_tools.items()):
            ctx.add_tool_result(
                call_id,
                '{"status": "interrupted", "note": "caller interrupted; '
                f'any {name} outcome will be reported separately"}}',
            )
        gen.pending_tools.clear()
        if not gen.record_history:
            # An unrecorded prompt (e.g. "كمّل" after "أنا عايز ...") must not become an answer to the
            # pending turn, or the caller's continuation would no longer be merged with it.
            return
        # Includes the words of a sentence cut off mid-way: a caller who says "اه" over the end
        # of "shall I log a request for you?" has answered it, and the model must see that.
        audio = self.s.deps.settings.audio
        heard = gen.heard_text(audio.frame_ms, audio.playback_lead_ms)
        if gen.history_message is not None:
            gen.history_message["content"] = f"{heard} [interrupted by caller]" if heard else "[interrupted by caller]"
        elif heard:
            gen.history_message = ctx.add_assistant_message(f"{heard} [interrupted by caller]")
        if heard:
            self.s.append_transcript("assistant", heard, self.s.context.language, extra={"interrupted": True})

    def start_response(self, turn_ended_at: float | None) -> Generation:
        s = self.s
        gen = s.turns.begin_generation("response")
        gen.turn_ended_at = turn_ended_at
        s.state.try_transition(CallState.THINKING, "turn_complete")
        self._gen_task = s.supervisor.spawn(self._respond(gen), f"gen-{gen.id}")
        return gen

    async def speak_text(self, text: str, kind: str = "prompt", record: bool = True) -> Generation:
        """Speak fixed text (greeting, reprompt, notices) through the same interruptible pipeline."""
        s = self.s
        gen = s.turns.begin_generation(kind)
        if s.state.state is CallState.INTERRUPTED:
            s.state.try_transition(CallState.THINKING, kind)
        gen.record_history = record
        self._gen_task = s.supervisor.spawn(self._speak_fixed(gen, text, record), f"say-{gen.id}")
        return gen

    async def _speak_fixed(self, gen: Generation, text: str, record: bool) -> None:
        s = self.s
        sentences: asyncio.Queue[str | None] = asyncio.Queue(maxsize=16)
        worker = asyncio.create_task(self._tts_worker(gen, sentences))
        try:
            chunker = SentenceChunker(first_min_chars=10_000)  # split only at sentence ends
            for sentence in [*chunker.push(text), *chunker.flush()]:
                await sentences.put(sentence)
            await sentences.put(None)
            await worker
            if record and s.turns.is_current(gen.id):
                gen.history_message = s.context.add_assistant_message(text)
                s.append_transcript("assistant", text, s.context.language, extra={"kind": gen.kind})
            await s.playback.end_generation(gen)
        finally:
            if not worker.done():
                worker.cancel()

    async def _respond(self, gen: Generation) -> None:
        s = self.s
        if s.deps.llm is None:
            await self._speak_inline(gen, prompts.TECHNICAL_APOLOGY[s.language.short])
            return
        sentences: asyncio.Queue[str | None] = asyncio.Queue(maxsize=16)
        worker = asyncio.create_task(self._tts_worker(gen, sentences))
        try:
            await self._generate(gen, sentences)
            if s.turns.is_current(gen.id):
                await sentences.put(None)
                await worker
                await s.playback.end_generation(gen)
        finally:
            if not worker.done():
                worker.cancel()

    async def _generate(self, gen: Generation, sentences: asyncio.Queue[str | None]) -> None:
        """LLM rounds (text + tool calls) for one response; returns early if invalidated."""
        s = self.s
        assert s.deps.llm is not None
        spoken_any = False
        try:
            if gen.kind == "response":
                spoken_any |= await self._ground_policy_question(gen, sentences)
                if not s.turns.is_current(gen.id):
                    return
                await self._enforce_resolution(gen)
                if not s.turns.is_current(gen.id):
                    return
            for _ in range(MAX_TOOL_ROUNDS):
                round_text: list[str] = []
                tool_calls: list[ToolCallRequest] = []
                chunker = SentenceChunker()
                requested_at = asyncio.get_running_loop().time()
                first_event = True
                stream = s.deps.llm.stream_chat(s.context.build_messages(), s.deps.tools.schemas())
                async with contextlib.aclosing(stream):  # closes the HTTP stream on early exit
                    async for event in stream:
                        if not s.turns.is_current(gen.id):
                            return
                        if first_event and isinstance(event, (TextDelta, ToolCallRequest)):
                            first_event = False
                            elapsed_ms = (asyncio.get_running_loop().time() - requested_at) * 1000.0
                            metrics.observe(Metric.LLM_FIRST_TOKEN, elapsed_ms)
                        if isinstance(event, TextDelta):
                            if gen.first_token_at is None:
                                gen.first_token_at = asyncio.get_running_loop().time()
                            for sentence in chunker.push(event.text):
                                spoken_any |= await self._emit(gen, sentence, sentences, round_text)
                        elif isinstance(event, ToolCallRequest):
                            tool_calls.append(event)
                        elif isinstance(event, StreamDone):
                            s.record_usage(event)
                for sentence in chunker.flush():
                    spoken_any |= await self._emit(gen, sentence, sentences, round_text)

                if not tool_calls:
                    text = " ".join(round_text)
                    if text:
                        gen.history_message = s.context.add_assistant_message(text)
                        s.append_transcript("assistant", text, s.context.language)
                    break

                s.context.add_assistant_message(
                    " ".join(round_text),
                    tool_calls=[
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw_arguments}}
                        for c in tool_calls
                    ],
                )
                if round_text:
                    s.append_transcript("assistant", " ".join(round_text), s.context.language)
                for call in tool_calls:
                    gen.pending_tools[call.id] = call.name
                if not round_text and any(c.name in ("search_kb", "create_ticket", "match_ticket") for c in tool_calls):
                    spoken_any |= await self._emit(gen, _FILLERS[s.language.short], sentences, [])
                for call in tool_calls:
                    await self._run_tool(call, gen)
                    if not s.turns.is_current(gen.id):
                        return
                if self._pending_handoff is not None:
                    if not round_text:
                        await self._emit(gen, _HANDOFF_NOTICE[s.language.short], sentences, [])
                    break
            else:
                logger.warning("tool round limit reached")
                await self._emit(gen, prompts.TECHNICAL_APOLOGY[s.language.short], sentences, [])
        except AppError as exc:
            logger.error("response generation failed", extra={"error": str(exc), "spoken_any": spoken_any})
            if s.turns.is_current(gen.id):
                await self._emit(gen, prompts.TECHNICAL_APOLOGY[s.language.short], sentences, [])
                if s.escalation.observe_tool_failure().escalate:
                    self._pending_handoff = ("llm_unavailable", "The assistant could not generate responses.")

    async def _speak_inline(self, gen: Generation, text: str) -> None:
        sentences: asyncio.Queue[str | None] = asyncio.Queue(maxsize=4)
        worker = asyncio.create_task(self._tts_worker(gen, sentences))
        try:
            await sentences.put(text)
            await sentences.put(None)
            await worker
            await self.s.playback.end_generation(gen)
        finally:
            if not worker.done():
                worker.cancel()

    async def _enforce_resolution(self, gen: Generation) -> None:
        """Close the ticket when the caller confirms it is solved - not left to the model.

        Live 2026-11-09: the agent asked "يعني النت رجع يشتغل تمام؟", the caller said "آه، إتحلت"
        and the agent answered "هسجل إن المشكلة اتحلت" without calling resolve_ticket again, so the
        ticket stayed open. Only when the previous turn asked about exactly this ticket
        (resolve_ticket returned confirm_with_caller) and the caller's answer is a confirmation, the
        real tool runs here with confirmed=true (same registry, gate and audit note as a model call).
        """
        s = self.s
        ref = s.tool_ctx.pending_resolution
        if not ref:
            return
        asked = any(
            "confirm_with_caller" in r and ref in r for r in s.context.previous_turn_tool_results("resolve_ticket")
        )
        if not asked or not caller_confirms_solved(s.context.last_user_text()):
            return
        arguments = {"ticket_ref": ref, "confirmed": True}
        call = ToolCallRequest(
            id=f"resolve_auto_{gen.id}",
            name="resolve_ticket",
            arguments=arguments,
            raw_arguments=json.dumps(arguments, ensure_ascii=False),
        )
        function = {"name": call.name, "arguments": call.raw_arguments}
        s.context.add_assistant_message("", tool_calls=[{"id": call.id, "type": "function", "function": function}])
        gen.pending_tools[call.id] = call.name
        s.record_event("ticket_resolution_enforced", {"generation": gen.id, "ticket_ref": ref})
        await self._run_tool(call, gen)

    async def _ground_policy_question(self, gen: Generation, sentences: asyncio.Queue[str | None]) -> bool:
        """Mandatory knowledge-base lookup for policy / pricing / procedure questions.

        Runs the real ``search_kb`` tool (same registry, timeout and auditing as a model-issued
        call) and records it in the history as an assistant tool call + tool result, which is a
        valid Chat Completions sequence. The model then answers with that evidence - or with the
        explicit "no evidence" instruction - already in its context.

        The short hold phrase is queued first, so the caller hears it while the lookup and the
        model's first token run (measured live: ~2.5 s search + ~1.3 s first token of silence
        otherwise). Returns True when something was queued for speech.
        """
        s = self.s
        question = s.context.last_user_text()
        s.tool_ctx.current_question = question
        if not question or not grounding.is_policy_question(question):
            return False
        spoken = await self._emit(gen, _FILLERS[s.language.short], sentences, [])
        arguments = {"query": question[:500], "language": s.language.short}
        call = ToolCallRequest(
            id=f"kb_auto_{gen.id}",
            name="search_kb",
            arguments=arguments,
            raw_arguments=json.dumps(arguments, ensure_ascii=False),
        )
        function = {"name": call.name, "arguments": call.raw_arguments}
        s.context.add_assistant_message("", tool_calls=[{"id": call.id, "type": "function", "function": function}])
        gen.pending_tools[call.id] = call.name
        s.record_event("policy_lookup_enforced", {"generation": gen.id})
        await self._run_tool(call, gen)
        return spoken

    async def _emit(self, gen: Generation, sentence: str, queue: asyncio.Queue[str | None], acc: list[str]) -> bool:
        result = self.s.validator.check(sentence)
        if result.blocked:
            logger.warning("blocked unsafe sentence", extra={"reasons": result.reasons})
            self.s.record_event("output_blocked", {"reasons": result.reasons})
            if result.policy_blocked and not gen.policy_notice_sent:
                # Unsupported policy content never reaches TTS; the caller hears instead that this
                # part cannot be confirmed (said once per response, after any confirmed sentences).
                gen.policy_notice_sent = True
                # Without this the model believes the caller heard the blocked sentence and answers
                # the follow-up ("why?") with the same blocked content again.
                self.s.context.add_note(
                    "Your sentence was NOT spoken (company policy stated without a search_kb result): "
                    f'"{sentence[:200]}". The caller only heard that you cannot confirm it. For fees, rules '
                    "or how to restore a service call search_kb; facts from the caller's own tickets may be "
                    "stated as they are written there."
                )
                notice = prompts.POLICY_UNCONFIRMED[self.s.language.short]
                acc.append(notice)
                await queue.put(notice)
                return True
            return False
        if not result.text:
            return False
        acc.append(result.text)
        await queue.put(result.text)
        return True

    # ================================================================== TTS

    async def _tts_worker(self, gen: Generation, sentences: asyncio.Queue[str | None]) -> None:
        s = self.s
        loop = asyncio.get_running_loop()
        reframer = Reframer(s.frame_bytes)
        silence = b"\x00" * s.frame_bytes
        while True:
            sentence = await sentences.get()
            if sentence is None:
                if gen.speculative and s.turns.is_current(gen.id):
                    await gen.released.wait()  # held until the end of turn is confirmed
                    await self._flush_held(gen)
                return
            if not s.turns.is_current(gen.id):
                return
            index = len(gen.sentences)
            gen.sentences.append(sentence)
            submitted = loop.time()
            first_chunk = True
            produced = 0  # frames of this sentence handed to playback
            for attempt in (1, 2):
                try:
                    async for chunk in s.tts.synthesize(speakable(sentence, s.context.language), s.context.language):
                        if not s.turns.is_current(gen.id):
                            return
                        if first_chunk:
                            first_chunk = False
                            metrics.observe(Metric.TTS_FIRST_AUDIO, (loop.time() - submitted) * 1000.0)
                            if index == 0 and gen.first_token_at is not None:
                                metrics.observe(Metric.LLM_TOKEN_TO_AUDIO, (loop.time() - gen.first_token_at) * 1000.0)
                        for frame in reframer.push(chunk):
                            if not await self._deliver(gen, frame, index, False):
                                return
                            produced += 1
                    break
                except AppError as exc:
                    if attempt == 2 or not first_chunk:
                        logger.error("tts failed for sentence", extra={"error": str(exc)})
                        s.record_event("tts_failure", {"error": str(exc)})
                        if s.escalation.observe_tool_failure().escalate:
                            self._pending_handoff = ("tts_unavailable", "Speech synthesis is failing.")
                        break
                    reframer.clear()
                    produced = 0
            tail = reframer.flush(pad=True)
            if tail is not None:
                if not await self._deliver(gen, tail, index, False):
                    return
                produced += 1
            # A 20 ms silence frame closes the sentence: marks it "heard" and adds a natural gap.
            gen.frames_total[index] = produced + 1
            if not await self._deliver(gen, silence, index, True):
                return

    async def _deliver(self, gen: Generation, pcm: bytes, index: int, sentence_end: bool) -> bool:
        if gen.speculative and not gen.released.is_set():
            if not self.s.turns.is_current(gen.id):
                return False
            gen.held_frames.append((pcm, index, sentence_end))
            return True
        if gen.held_frames and not await self._flush_held(gen):
            return False
        return await self.s.playback.enqueue(gen, pcm, index, sentence_end)

    async def _flush_held(self, gen: Generation) -> bool:
        held, gen.held_frames = gen.held_frames, []
        for pcm, index, sentence_end in held:
            if not await self.s.playback.enqueue(gen, pcm, index, sentence_end):
                return False
        return True

    # ================================================================== playback callbacks

    def on_first_audio(self, gen: Generation, at: float) -> None:
        s = self.s
        if gen.turn_ended_at is not None:
            metrics.observe(Metric.FIRST_AUDIBLE_RESPONSE, (at - gen.turn_ended_at) * 1000.0)
        if s.state.state is CallState.INTERRUPTED:
            s.state.try_transition(CallState.THINKING, "resume")
        s.state.try_transition(CallState.SPEAKING, gen.kind)

    def on_sentence_played(self, gen: Generation, index: int) -> None:
        gen.spoken_count = max(gen.spoken_count, index + 1)

    async def on_generation_done(self, gen: Generation) -> None:
        s = self.s
        s.turns.finish(gen)
        if self._gen_task is not None and self._gen_task.done():
            self._gen_task = None
        if self._pending_handoff is not None and not self._handoff_started:
            reason, summary = self._pending_handoff
            s.supervisor.spawn_durable(self._execute_handoff(reason, summary), "handoff")
            return
        if self._hangup_after_speech:
            s.supervisor.spawn(s.hang_up("agent_goodbye"), "hangup")
            return
        if gen.sentences:
            # A number is dictated in pieces after "ممكن رقم الحساب؟": wait for all of it.
            s.endpointing.expecting_digits = lexicon.asks_for_number(" ".join(gen.sentences))
        if s.state.state in (CallState.SPEAKING, CallState.THINKING):
            s.state.try_transition(CallState.LISTENING, "playback_complete")
            s.endpointing.arm_no_input(s.audio_ms)

    # ================================================================== tools

    async def _run_tool(self, call: ToolCallRequest, gen: Generation) -> None:
        s = self.s
        spec = s.deps.tools.get(call.name)
        if spec is not None and spec.side_effect:
            if gen.speculative:
                await gen.released.wait()  # never create tickets / transfer on a speculation
                if not s.turns.is_current(gen.id):
                    return
            task = s.supervisor.spawn_durable(self._execute_tool(call, gen), f"tool-{call.name}")
            await asyncio.shield(task)
        else:
            await self._execute_tool(call, gen)

    async def _execute_tool(self, call: ToolCallRequest, gen: Generation) -> None:
        s = self.s
        s.tool_ctx.language = s.context.language
        s.tool_ctx.last_caller_text = s.context.last_user_text()  # resolve_ticket checks the caller's own words
        result = await s.deps.tools.execute(call, s.tool_ctx)
        s.record_tool(result)
        if call.name in ("verify_customer", "register_customer"):
            s.context.identity = s.identity_status()  # attempts / lock state shown on the next round
        if call.name != "search_kb" and result.ok:
            # Ticket refs, statuses and dates returned by business systems are grounded facts.
            s.validator.grounding.register_context(result.content())
        if not result.ok and s.escalation.observe_tool_failure().escalate and self._pending_handoff is None:
            self._pending_handoff = ("repeated_tool_failures", "Business systems failed repeatedly.")
        if call.id in gen.pending_tools:
            del gen.pending_tools[call.id]
            s.context.add_tool_result(call.id, result.content())
        else:
            # The caller interrupted while this durable tool was running; a placeholder result
            # was recorded then. Report the real outcome so the next response is accurate.
            s.context.add_note(f"Result of {call.name} that completed after the interruption: {result.content()}")

    # ================================================================== handoff

    async def _policy_escalation(self, reason: str, turn_ended_at: float | None) -> None:
        """Escalation decided by policy (very upset caller, second request for a human).

        Live 2026-11-09 (angry-caller test): with no human reachable, ``request_handoff`` returned
        "unavailable" and nothing was said - the angry caller's turn got silence. Now the agent
        answers the turn itself, told why and what to offer.
        """
        s = self.s
        if reason in self._escalation_noted:
            # Already found that no human is reachable for this reason. Live 2026-11-09: escalating again on
            # the caller's "أيوة، سجل" made the agent repeat the call-back offer instead of logging it.
            if s.state.state in (CallState.THINKING, CallState.SPEAKING):
                s.interruptions.trigger("new_turn", 0.0)
            self.start_response(turn_ended_at)
            return
        result = await self.request_handoff(reason, f"Escalated by policy ({reason}).", notify=True)
        if result.get("status") != "unavailable":
            return  # transfer started (notice spoken) or already in progress
        s.record_event("escalation_unavailable", {"reason": reason})
        self._escalation_noted.add(reason)
        s.context.add_note(
            f"The caller needs a human ({reason}) but no colleague is reachable right now. Answer this turn "
            "yourself: one short sincere acknowledgment, say no colleague is free at the moment, and offer a "
            "call-back request (verify the caller first if not verified). If they accept, call request_callback. "
            "Keep helping with what you can do."
        )
        if s.state.state in (CallState.THINKING, CallState.SPEAKING):
            s.interruptions.trigger("new_turn", 0.0)
        self.start_response(turn_ended_at)

    async def request_handoff(self, reason: str, summary: str, notify: bool = False) -> dict[str, Any]:
        """Called by the handoff tool (notify=False: the LLM says the notice) or by policy."""
        if self._handoff_started or self._pending_handoff is not None:
            return {"status": "transfer_already_in_progress"}
        if not self.s.deps.settings.acs.transfer_target:
            t = self.s.tool_ctx
            if t.identity_verified:
                offer = "offer a call-back request; if they already accepted it, call request_callback now."
            elif t.verify_attempts >= MAX_VERIFY_ATTEMPTS:
                offer = "a call-back cannot be logged (identification failed): suggest calling again later."
            else:
                offer = "offer a call-back, which needs their account number first (verify_customer)."
            return {
                "status": "unavailable",
                "instruction": "No human agents are reachable. Apologize briefly; " + offer,
            }
        self._pending_handoff = (reason, summary)
        if notify:
            await self.speak_text(_HANDOFF_NOTICE[self.s.language.short], kind="handoff_notice")
        return {
            "status": "transfer_initiated",
            "instruction": "In one short sentence, tell the caller you are connecting them to a colleague now. "
            "Do not say the transfer is complete.",
        }

    async def _execute_handoff(self, reason: str, summary: str) -> None:
        s = self.s
        self._handoff_started = True
        s.state.try_transition(CallState.TRANSFERRING, reason)
        s.endpointing.agent_has_floor = True  # ignore caller speech during the transfer
        outcome: TransferOutcome = await s.transfer_to_human(reason, summary)
        if outcome.succeeded:
            s.end_reason = "transferred"
            return  # ACS removes our leg; CallDisconnected / socket close ends the session
        self._handoff_started = False
        self._pending_handoff = None
        s.context.add_note(f"Transfer to a human FAILED ({outcome.status}). Do not claim the caller was transferred.")
        s.state.try_transition(CallState.LISTENING, "transfer_failed")
        await self.speak_text(prompts.TRANSFER_FAILED[s.language.short], kind="prompt")
