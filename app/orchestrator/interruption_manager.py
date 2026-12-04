"""Barge-in handling.

``trigger`` runs its critical section *synchronously* (no awaits), so between detecting the
interruption and invalidating the generation no other coroutine can enqueue or send audio:

1. Invalidate the current generation (bumps the generation id, sets its cancel event).
   Every downstream checkpoint (TTS worker, playback dequeue, SDK callbacks) now rejects it.
2. Flush the local playback queue.
3. Transition to INTERRUPTED.

The asynchronous tail then sends ``StopAudio`` to ACS (dropping audio ACS has buffered),
stops the TTS service request, cancels the LLM/TTS task, reconciles the conversation history
with what the caller actually heard, and returns to LISTENING.

Idempotent: a second trigger for the same generation (repeated interruptions, or the partial
and sustained-speech signals both firing) finds no active generation and returns ``False``.
Durable side-effect tasks (ticket creation, transfer) are not cancelled; their results are
written into the history when they complete.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.core.telemetry import Metric, metrics
from app.orchestrator.state_machine import CallState, CallStateMachine
from app.orchestrator.turn_manager import Generation, TurnManager
from app.speech.speech_events import TtsEngine
from app.telephony.media_handler import PlaybackController
from app.telephony.websocket_bridge import MediaBridge

logger = logging.getLogger(__name__)


@dataclass
class InterruptionRecord:
    generation_id: int
    at: float
    spoken_sentences: int
    dropped_frames: int
    reason: str


class InterruptionManager:
    def __init__(
        self,
        state: CallStateMachine,
        turns: TurnManager,
        playback: PlaybackController,
        bridge: MediaBridge,
        tts: TtsEngine,
        cancel_generation_task: Callable[[], None],
        reconcile_history: Callable[[Generation], None],
        spawn: Callable[[Awaitable[None], str], object],
    ) -> None:
        self._state = state
        self._turns = turns
        self._playback = playback
        self._bridge = bridge
        self._tts = tts
        self._cancel_generation_task = cancel_generation_task
        self._reconcile_history = reconcile_history
        self._spawn = spawn
        self.records: list[InterruptionRecord] = []

    def trigger(self, reason: str, detection_delay_ms: float) -> bool:
        if self._state.state not in (CallState.THINKING, CallState.SPEAKING):
            return False
        gen = self._turns.invalidate()
        if gen is None:
            return False
        loop = asyncio.get_running_loop()
        started = loop.time()
        dropped = self._playback.flush()
        audio_was_sent = gen.first_audio_at is not None
        self._state.transition(CallState.INTERRUPTED, reason)
        self._cancel_generation_task()
        self._reconcile_history(gen)
        self.records.append(InterruptionRecord(gen.id, started, gen.spoken_count, dropped, reason))
        self._spawn(self._finish(gen, started, detection_delay_ms, audio_was_sent), f"interrupt-{gen.id}")
        logger.info(
            "barge-in",
            extra={
                "generation_id": gen.id,
                "reason": reason,
                "dropped_frames": dropped,
                "spoken_sentences": gen.spoken_count,
            },
        )
        return True

    async def _finish(self, gen: Generation, started: float, detection_delay_ms: float, audio_was_sent: bool) -> None:
        loop = asyncio.get_running_loop()
        if audio_was_sent:
            await self._bridge.stop_audio()
        stop_ms = (loop.time() - started) * 1000.0
        metrics.observe(Metric.PLAYBACK_CANCEL, stop_ms)
        metrics.observe(Metric.BARGE_IN, detection_delay_ms + stop_ms)
        await self._tts.cancel()
        # Return the floor to the caller unless something else (transfer, hang-up) took over.
        if self._state.state is CallState.INTERRUPTED and self._turns.current is None:
            self._state.transition(CallState.LISTENING, "interruption_handled")
