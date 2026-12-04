"""Speech engine contracts shared by the Azure implementations and test doubles."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class SttPartial:
    text: str
    language: str | None
    received_at: float  # loop.time()


@dataclass(frozen=True, slots=True)
class SttFinal:
    text: str
    language: str | None
    received_at: float
    offset_ms: int = 0
    duration_ms: int = 0


@dataclass(frozen=True, slots=True)
class SttError:
    message: str
    retryable: bool
    received_at: float


SttEvent = SttPartial | SttFinal | SttError


class SttEngine(Protocol):
    async def start(self) -> None: ...

    def push_audio(self, pcm: bytes) -> None:
        """Non-blocking; called from the event loop for every inbound frame."""

    def events(self) -> AsyncIterator[SttEvent]: ...

    async def stop(self) -> None: ...


class TtsEngine(Protocol):
    def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        """Yield raw PCM16 chunks at the session sample rate as soon as they are produced."""

    async def cancel(self) -> None:
        """Stop the in-flight synthesis (idempotent)."""

    async def warm_up(self) -> None: ...

    async def close(self) -> None: ...
