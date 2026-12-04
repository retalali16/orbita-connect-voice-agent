"""Outbound audio playback: bounded queue, real-time pacing, stale-frame rejection, flush.

Pacing: frames are sent no more than ``lead_ms`` ahead of real time. ACS therefore never holds
more than ``lead_ms`` of our audio, which bounds what can still be heard after a barge-in
even before ``StopAudio`` takes effect, and lets us estimate precisely which sentences the
caller actually heard (needed to keep the conversation history truthful after interruption).

Every queued frame is tagged with its generation id; frames from an invalidated generation
are dropped at dequeue time, so a TTS chunk that raced a barge-in can never be played.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.orchestrator.turn_manager import Generation, TurnManager
from app.telephony.websocket_bridge import MediaBridge

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Frame:
    gen: Generation
    pcm: bytes
    sentence_index: int
    sentence_end: bool


@dataclass(frozen=True, slots=True)
class _GenerationEnd:
    gen: Generation


_Item = _Frame | _GenerationEnd

FirstAudioCallback = Callable[[Generation, float], None]
SentenceCallback = Callable[[Generation, int], None]
DoneCallback = Callable[[Generation], Awaitable[None]]


class PlaybackController:
    def __init__(
        self,
        bridge: MediaBridge,
        turns: TurnManager,
        frame_ms: int,
        lead_ms: int,
        max_frames: int,
        on_first_audio: FirstAudioCallback,
        on_sentence_played: SentenceCallback,
        on_generation_done: DoneCallback,
    ) -> None:
        self._bridge = bridge
        self._turns = turns
        self._frame_s = frame_ms / 1000.0
        self._lead_s = lead_ms / 1000.0
        self._queue: asyncio.Queue[_Item] = asyncio.Queue(maxsize=max_frames)
        self._on_first_audio = on_first_audio
        self._on_sentence_played = on_sentence_played
        self._on_done = on_generation_done
        self._playout_end = 0.0  # loop time at which the audio already sent finishes playing
        self.stale_dropped = 0
        self.flushes = 0

    @property
    def queued_frames(self) -> int:
        return self._queue.qsize()

    def remaining_playout_s(self) -> float:
        return max(0.0, self._playout_end - asyncio.get_running_loop().time())

    async def enqueue(self, gen: Generation, pcm: bytes, sentence_index: int, sentence_end: bool) -> bool:
        """Back-pressures the TTS producer when the queue is full. False if gen is stale."""
        if not self._turns.is_current(gen.id):
            return False
        await self._queue.put(_Frame(gen, pcm, sentence_index, sentence_end))
        return True

    async def end_generation(self, gen: Generation) -> None:
        if self._turns.is_current(gen.id):
            await self._queue.put(_GenerationEnd(gen))

    def flush(self) -> int:
        """Drop everything queued (synchronous, so it is atomic with the invalidation)."""
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            dropped += 1
        self.flushes += 1
        self._playout_end = 0.0
        return dropped

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self._queue.get()
            gen = item.gen
            if not self._turns.is_current(gen.id):
                self.stale_dropped += 1
                continue
            if isinstance(item, _GenerationEnd):
                # Wait until ACS has played what we sent, unless interrupted meanwhile.
                remaining = self._playout_end - loop.time()
                if remaining > 0:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(gen.cancelled.wait(), timeout=remaining)
                if self._turns.is_current(gen.id):
                    await self._on_done(gen)
                continue

            now = loop.time()
            self._playout_end = max(self._playout_end, now)  # queue ran dry: restart the clock
            ahead = self._playout_end - now
            if ahead > self._lead_s:
                # Sleep until we are within the lead window, but wake early on cancellation.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(gen.cancelled.wait(), timeout=ahead - self._lead_s)
                if not self._turns.is_current(gen.id):
                    self.stale_dropped += 1
                    continue
            if gen.first_audio_at is None:
                gen.first_audio_at = loop.time()
                self._on_first_audio(gen, gen.first_audio_at)
            if not await self._bridge.send_audio(item.pcm):
                return  # socket closed; session teardown will follow
            self._playout_end = max(self._playout_end, loop.time()) + self._frame_s
            gen.frames_sent[item.sentence_index] = gen.frames_sent.get(item.sentence_index, 0) + 1
            if item.sentence_end:
                self._on_sentence_played(gen, item.sentence_index)
