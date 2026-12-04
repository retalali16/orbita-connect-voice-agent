"""Generation tracking: the mechanism that makes stale asynchronous output impossible to play.

Every agent response is produced under a :class:`Generation` with a monotonically increasing
id. Each stage (LLM tokens, TTS chunks, playback frames) carries the id of the generation that
produced it, and every consumer checks ``turns.is_current(gen_id)`` before acting. A barge-in
calls :meth:`TurnManager.invalidate`, which bumps the id and sets the old generation's
cancellation event – so even output that is already in flight (an SDK callback, a frame in a
queue) is rejected at the next checkpoint, independent of task cancellation timing.
"""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Generation:
    id: int
    turn_id: int
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)
    started_at: float = 0.0
    turn_ended_at: float | None = None  # loop time the caller's turn ended (latency origin)
    first_token_at: float | None = None
    first_audio_at: float | None = None
    sentences: list[str] = field(default_factory=list)  # handed to TTS, in order
    spoken_count: int = 0  # sentences whose last frame was sent to ACS
    # Audio frames per sentence index: sent to ACS so far / produced in total (set when the
    # sentence's synthesis finished). Used to tell how much of a cut-off sentence was heard.
    frames_sent: dict[int, int] = field(default_factory=dict)
    frames_total: dict[int, int] = field(default_factory=dict)
    # Conversation-history bookkeeping (see ConversationManager / InterruptionManager)
    history_message: dict[str, Any] | None = None  # assistant message committed for this generation
    pending_tools: dict[str, str] = field(default_factory=dict)  # tool_call_id -> tool name
    kind: str = "response"  # response | greeting | prompt | handoff_notice
    record_history: bool = True  # False for fixed prompts kept out of the history ("كمّل" keeps a turn open)
    # Speculative generation: produced before END_OF_TURN; audio is held until ``released``.
    speculative: bool = False
    released: asyncio.Event = field(default_factory=asyncio.Event)
    held_frames: list[tuple[bytes, int, bool]] = field(default_factory=list)
    # Policy grounding: a blocked (unsupported) policy sentence is replaced once per response.
    policy_notice_sent: bool = False

    @property
    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()

    @property
    def spoken_text(self) -> str:
        return " ".join(self.sentences[: self.spoken_count])

    def heard_text(self, frame_ms: int, lead_ms: int, chars_per_s: float = 13.0) -> str:
        """Complete sentences plus the words of the cut-off sentence that were already played.

        Frames are sent up to ``lead_ms`` ahead of playout, so those are not counted as heard. The
        share of the sentence is frames played / frames produced; while its synthesis is still
        streaming, it is estimated from a typical speaking rate. A partial sentence ends in "...".
        """
        heard = self.spoken_text
        idx = self.spoken_count
        if idx >= len(self.sentences):
            return heard
        played = self.frames_sent.get(idx, 0) - lead_ms // max(frame_ms, 1)
        if played <= 0:
            return heard
        sentence = self.sentences[idx]
        total = self.frames_total.get(idx)
        share = played / total if total else played * frame_ms / 1000.0 * chars_per_s / max(len(sentence), 1)
        words = sentence.split()
        keep = int(len(words) * min(share, 1.0))
        if keep == 0:
            return heard
        partial = " ".join(words[:keep]) + ("..." if keep < len(words) else "")
        return f"{heard} {partial}".strip()


class TurnManager:
    def __init__(self) -> None:
        self._gen_ids = itertools.count(1)
        self._turn_ids = itertools.count(1)
        self.turn_id = 0
        self._current: Generation | None = None

    @property
    def current(self) -> Generation | None:
        return self._current

    def new_turn(self) -> int:
        self.turn_id = next(self._turn_ids)
        return self.turn_id

    def begin_generation(self, kind: str = "response") -> Generation:
        """Start a new generation, invalidating any previous one."""
        self.invalidate()
        gen = Generation(
            id=next(self._gen_ids), turn_id=self.turn_id, started_at=asyncio.get_running_loop().time(), kind=kind
        )
        self._current = gen
        return gen

    def is_current(self, gen_id: int) -> bool:
        gen = self._current
        return gen is not None and gen.id == gen_id and not gen.is_cancelled

    def invalidate(self) -> Generation | None:
        """Cancel the current generation (idempotent). Returns it if it was active."""
        gen, self._current = self._current, None
        if gen is not None and not gen.is_cancelled:
            gen.cancelled.set()
            return gen
        return None

    def finish(self, gen: Generation) -> None:
        if self._current is gen:
            self._current = None
