"""Adaptive end-of-turn detection and barge-in qualification.

This module is deliberately separate from VAD:

* **VAD** answers "is there speech in this 20 ms frame?".
* **Endpointing** answers "has the caller finished their *turn*?" by combining VAD silence
  duration with what was said (partial / final STT text), how long they spoke, and what the
  agent is expecting (a yes/no answer after a confirmation question ends sooner).
* **LLM stop tokens** only end text generation and play no role here.

Time is measured on the *audio timeline* (frames received x frame duration). ACS streams
frames continuously, including silence, so the audio clock advances in real time while being
immune to event-loop scheduling jitter, and tests are fully deterministic.

Decisions for the scenarios that matter on real calls:

=================================  =========================================================
Mid-sentence pause ("I want...")   Text ends with a continuation word -> wait up to
                                   ``max_silence_ms`` before ending the turn.
Finished sentence / question       Ends the turn after ``min_silence_ms``..``base_silence_ms``.
Short acknowledgment ("تمام")       Listening: a valid short turn (fast endpoint).
                                   Agent speaking: BACKCHANNEL, the agent keeps talking.
                                   Said over the end of the agent's question (the agent
                                   finished meanwhile): the caller's answer, a normal turn.
Cough / click / door               Shorter than ``min_utterance_ms`` with no transcript ->
                                   NOISE_DISCARDED.
Background noise                   Rejected by VAD; if VAD fires but STT produces no text
                                   within the grace period -> NOISE_DISCARDED.
Caller talks over the agent        Words that are not a backchannel (partial or final) ->
                                   BARGE_IN at once; backchannels and coughs never interrupt;
                                   unrecognised speech interrupts after
                                   ``barge_in_confirm_speech_ms`` of voice.
Silence after an incomplete        Long timeout, then END_OF_TURN with ``incomplete=True`` so
sentence                           the conversation layer can ask the caller to continue.
Long silence after agent spoke     NO_INPUT after ``no_input_timeout_ms`` (reprompt).
=================================  =========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.audio.vad import VadEvent, VadResult
from app.intelligence import lexicon


class TurnEventType(StrEnum):
    SPEECH_STARTED = "speech_started"
    BARGE_IN = "barge_in"
    BACKCHANNEL = "backchannel"
    END_OF_TURN = "end_of_turn"
    NOISE_DISCARDED = "noise_discarded"
    NO_INPUT = "no_input"
    # Speculative turn-taking: the caller *probably* finished (complete-looking text, short
    # silence) – the orchestrator may start generating but must hold audio until END_OF_TURN.
    PROVISIONAL_END = "provisional_end"
    SPEECH_RESUMED = "speech_resumed"  # caller continued after a PROVISIONAL_END


@dataclass(frozen=True, slots=True)
class TurnEvent:
    type: TurnEventType
    at_ms: int
    text: str = ""
    speech_start_ms: int = 0
    speech_end_ms: int = 0
    voiced_ms: int = 0
    from_partial: bool = False  # END_OF_TURN text includes an unconfirmed partial
    incomplete: bool = False  # caller stopped mid-sentence
    reason: str = ""


@dataclass
class EndpointConfig:
    frame_ms: int = 20
    base_silence_ms: int = 550
    min_silence_ms: int = 300
    max_silence_ms: int = 1400
    short_ack_silence_ms: int = 350
    min_utterance_ms: int = 160
    max_utterance_ms: int = 30000
    stt_final_grace_ms: int = 350
    no_input_timeout_ms: int = 8000
    barge_in_enabled: bool = True
    barge_in_min_speech_ms: int = 320
    # Voiced speech without recognised words that interrupts anyway (a backchannel is shorter).
    barge_in_confirm_speech_ms: int = 700
    speculative_silence_ms: int | None = 250  # None disables speculative generation
    speculative_stable_ms: int = 150  # transcript unchanged this long before speculating
    # Caller dictating a number in pieces ("تسعة ... صفر ... صفر"): the pause between digits is
    # not the end of the turn (live 2026-11-09: one reply per digit, the number never completed).
    digits_silence_ms: int = 1800


class _State(StrEnum):
    IDLE = "idle"
    IN_SPEECH = "in_speech"
    IN_PAUSE = "in_pause"
    PENDING_FINAL = "pending_final"


@dataclass
class _Turn:
    start_ms: int = 0
    silence_start_ms: int = 0
    last_voice_ms: int = 0
    voiced_ms: int = 0
    finals: list[str] = field(default_factory=list)
    partial: str = ""
    barge_candidate: bool = False
    barge_confirmed: bool = False
    pending_since_ms: int = 0
    provisional_sent: bool = False
    text_changed_ms: int = 0  # audio time of the last transcript change

    def text(self) -> str:
        parts = [*self.finals, self.partial] if self.partial else list(self.finals)
        return " ".join(p.strip() for p in parts if p.strip())


class EndpointingEngine:
    def __init__(self, config: EndpointConfig) -> None:
        self.cfg = config
        self._state = _State.IDLE
        self._turn = _Turn()
        # True while the agent is thinking or speaking: caller speech must qualify as a real
        # interruption (not a backchannel or cough) before it takes the floor back.
        self.agent_has_floor = False
        self.expecting_short_answer = False
        self.expecting_digits = False  # the agent just asked for an account / phone number
        self._no_input_armed_at: int | None = None
        self._late_final_window_until = -1

    # ------------------------------------------------------------------ public API

    @property
    def in_turn(self) -> bool:
        return self._state is not _State.IDLE

    def arm_no_input(self, now_ms: int) -> None:
        """Called when the agent finishes speaking and waits for the caller."""
        self._no_input_armed_at = now_ms

    def disarm_no_input(self) -> None:
        self._no_input_armed_at = None

    def on_frame(self, vad: VadResult, now_ms: int) -> list[TurnEvent]:
        events: list[TurnEvent] = []
        frame = self.cfg.frame_ms

        if vad.event is VadEvent.SPEECH_START:
            onset_ms = now_ms - vad.event_offset_frames * frame
            if self._state is _State.IDLE:
                self._turn = _Turn(start_ms=onset_ms, last_voice_ms=now_ms)
                self._turn.barge_candidate = self.agent_has_floor and self.cfg.barge_in_enabled
                self._no_input_armed_at = None
                events.append(TurnEvent(TurnEventType.SPEECH_STARTED, now_ms, speech_start_ms=onset_ms))
            elif self._turn.provisional_sent:
                self._turn.provisional_sent = False
                events.append(TurnEvent(TurnEventType.SPEECH_RESUMED, now_ms, text=self._turn.text()))
            self._state = _State.IN_SPEECH
            self._turn.voiced_ms += vad.event_offset_frames * frame

        if vad.is_speech:
            t = self._turn
            # Count only frames that are themselves voiced: hangover frames (silence still inside
            # the VAD hysteresis window) must not inflate the duration used for barge-in.
            if vad.voiced:
                t.voiced_ms += frame
                t.last_voice_ms = now_ms
            if t.barge_candidate and not t.barge_confirmed and t.voiced_ms >= self.cfg.barge_in_min_speech_ms:
                # Like a person on the phone: keep talking through "آه" / "تمام" / a cough; stop for
                # real words at once, or for speech that goes on too long to be a backchannel.
                text = t.text()
                feedback = lexicon.may_be_backchannel(text, partial=bool(t.partial))
                if text and not feedback:
                    events.append(self._confirm_barge_in(now_ms, "speech_with_words"))
                elif t.voiced_ms >= self.cfg.barge_in_confirm_speech_ms and not feedback:
                    events.append(self._confirm_barge_in(now_ms, "sustained_speech"))
            if now_ms - t.start_ms >= self.cfg.max_utterance_ms and t.text():
                events.append(self._end_turn(now_ms, reason="max_duration"))
                return events

        if vad.event is VadEvent.SPEECH_END and self._state is _State.IN_SPEECH:
            self._state = _State.IN_PAUSE
            self._turn.silence_start_ms = now_ms - vad.event_offset_frames * frame

        events.extend(self._evaluate(now_ms))
        return events

    def on_partial(self, text: str, now_ms: int) -> list[TurnEvent]:
        text = text.strip()
        if not text:
            return []
        if self._state is _State.IDLE:
            # Partial for a segment we discarded; its final (if any) is handled as a late
            # recognition by ``on_final``.
            return []
        t = self._turn
        if text != t.partial:
            t.text_changed_ms = now_ms
        t.partial = text
        if t.barge_candidate and not t.barge_confirmed and not lexicon.may_be_backchannel(t.text(), partial=True):
            return [self._confirm_barge_in(now_ms, "partial_transcript")]
        return []

    def on_final(self, text: str, now_ms: int) -> list[TurnEvent]:
        text = text.strip()
        if self._state is _State.IDLE:
            if text and now_ms <= self._late_final_window_until:
                return []  # late final for a turn we already ended from a partial
            if text and not self.agent_has_floor:
                # Recognition arrived after we discarded the segment as noise: it was speech.
                self._turn = _Turn(start_ms=now_ms, last_voice_ms=now_ms, finals=[text])
                return [self._end_turn(now_ms, reason="late_recognition")]
            return []
        t = self._turn
        t.partial = ""
        if text:
            t.finals.append(text)
            t.text_changed_ms = now_ms
        events: list[TurnEvent] = []
        if t.barge_candidate and not t.barge_confirmed and text and not lexicon.is_backchannel(t.text()):
            events.append(self._confirm_barge_in(now_ms, "final_transcript"))
        if self._state is _State.PENDING_FINAL:
            if t.text():
                events.append(self._end_turn(now_ms, reason="stt_final"))
            else:
                events.append(self._discard(now_ms, "empty_transcript"))
        return events

    def tick(self, now_ms: int) -> list[TurnEvent]:
        """Timer evaluation without a new frame (used if the media stream stalls)."""
        return self._evaluate(now_ms)

    # ------------------------------------------------------------------ internals

    def required_silence_ms(self) -> int:
        t = self._turn
        text = t.text()
        cfg = self.cfg
        if not text:
            return cfg.base_silence_ms + 150
        if self.expecting_short_answer and (lexicon.is_affirmation(text) or lexicon.is_negation(text)):
            return cfg.min_silence_ms
        if self.expecting_digits and lexicon.is_digit_fragment(text):
            return cfg.digits_silence_ms
        if lexicon.is_backchannel(text):
            return cfg.short_ack_silence_ms
        if lexicon.ends_with_continuation(text):
            return cfg.max_silence_ms
        stripped = text.rstrip()
        if stripped.endswith(("?", "؟")):
            return cfg.min_silence_ms
        if stripped.endswith((".", "!")) and len(lexicon.words(text)) >= 4 and not t.partial:
            return max(cfg.min_silence_ms, cfg.base_silence_ms - 100)
        return cfg.base_silence_ms

    def _evaluate(self, now_ms: int) -> list[TurnEvent]:
        t = self._turn
        if self._state is _State.IDLE:
            if (
                self._no_input_armed_at is not None
                and not self.agent_has_floor
                and now_ms - self._no_input_armed_at >= self.cfg.no_input_timeout_ms
            ):
                self._no_input_armed_at = now_ms
                return [TurnEvent(TurnEventType.NO_INPUT, now_ms, reason="no_input_timeout")]
            return []

        if self._state is _State.IN_PAUSE:
            silence = now_ms - t.silence_start_ms
            required = self.required_silence_ms()
            if silence < required:
                spec = self.cfg.speculative_silence_ms
                text = t.text()
                # Only speculate on a transcript that has stopped changing: a hypothesis that is
                # still growing would make the final text differ and waste the LLM request.
                stable = now_ms - t.text_changed_ms >= self.cfg.speculative_stable_ms
                if (
                    spec is not None
                    and not t.provisional_sent
                    and silence >= spec
                    and text
                    and stable
                    and not t.barge_candidate
                    and not lexicon.ends_with_continuation(text)
                    and not (self.expecting_digits and lexicon.is_digit_fragment(text))
                ):
                    t.provisional_sent = True
                    return [
                        TurnEvent(
                            TurnEventType.PROVISIONAL_END,
                            now_ms,
                            text=text,
                            speech_start_ms=t.start_ms,
                            speech_end_ms=t.silence_start_ms,
                            voiced_ms=t.voiced_ms,
                            from_partial=bool(t.partial),
                            reason="speculative",
                        )
                    ]
                return []
            if t.barge_candidate and not t.barge_confirmed:
                if self.agent_has_floor:
                    # Short speech while the agent talks that never qualified as an interruption.
                    return [self._backchannel(now_ms)]
                # The agent finished meanwhile: "آه" said over the end of its question is the
                # caller's answer, not feedback - treat it as a normal turn (below).
                t.barge_candidate = False
            if t.voiced_ms < self.cfg.min_utterance_ms and not t.text():
                return [self._discard(now_ms, "too_short")]
            if t.text() and not t.partial:
                return [self._end_turn(now_ms, reason="silence")]
            self._state = _State.PENDING_FINAL
            t.pending_since_ms = now_ms
            return []

        if self._state is _State.PENDING_FINAL and now_ms - t.pending_since_ms >= self.cfg.stt_final_grace_ms:
            if t.text():
                return [self._end_turn(now_ms, reason="final_grace_expired")]
            return [self._discard(now_ms, "no_transcript")]
        return []

    def _confirm_barge_in(self, now_ms: int, reason: str) -> TurnEvent:
        t = self._turn
        t.barge_confirmed = True
        return TurnEvent(
            TurnEventType.BARGE_IN,
            now_ms,
            text=t.text(),
            speech_start_ms=t.start_ms,
            voiced_ms=t.voiced_ms,
            reason=reason,
        )

    def _end_turn(self, now_ms: int, reason: str) -> TurnEvent:
        t = self._turn
        text = t.text()
        from_partial = bool(t.partial)
        event = TurnEvent(
            TurnEventType.END_OF_TURN,
            now_ms,
            text=text,
            speech_start_ms=t.start_ms,
            speech_end_ms=t.silence_start_ms or t.last_voice_ms,
            voiced_ms=t.voiced_ms,
            from_partial=from_partial,
            incomplete=lexicon.ends_with_continuation(text),
            reason=reason,
        )
        if from_partial:
            self._late_final_window_until = now_ms + 2000
        self._reset()
        return event

    def _backchannel(self, now_ms: int) -> TurnEvent:
        t = self._turn
        event = TurnEvent(
            TurnEventType.BACKCHANNEL,
            now_ms,
            text=t.text(),
            speech_start_ms=t.start_ms,
            speech_end_ms=t.silence_start_ms,
            voiced_ms=t.voiced_ms,
            reason="short_speech_during_agent",
        )
        if t.partial:
            self._late_final_window_until = now_ms + 2000
        self._reset()
        return event

    def _discard(self, now_ms: int, reason: str) -> TurnEvent:
        t = self._turn
        event = TurnEvent(
            TurnEventType.NOISE_DISCARDED,
            now_ms,
            speech_start_ms=t.start_ms,
            speech_end_ms=t.silence_start_ms,
            voiced_ms=t.voiced_ms,
            reason=reason,
        )
        self._reset()
        return event

    def _reset(self) -> None:
        self._state = _State.IDLE
        self._turn = _Turn()
