"""Transport layer for the ACS media WebSocket.

``MediaTransport`` is the minimal interface we need (FastAPI's ``WebSocket`` satisfies it), so
the full session pipeline can run against an in-memory transport in tests.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Protocol

from app.core.exceptions import AudioFormatError
from app.telephony.audio_protocol import (
    Casing,
    InboundMessage,
    build_audio_message,
    build_stop_audio_message,
    parse_inbound,
)

logger = logging.getLogger(__name__)


class MediaTransport(Protocol):
    async def receive_text(self) -> str: ...

    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = 1000, reason: str | None = None) -> None: ...


class TransportClosed(Exception):
    """Raised when the peer closes the WebSocket."""


class MediaBridge:
    def __init__(self, transport: MediaTransport, casing: Casing = "pascal", max_bad_messages: int = 50) -> None:
        self._transport = transport
        self._casing = casing
        self._send_lock = asyncio.Lock()
        self._bad_messages = 0
        self._max_bad = max_bad_messages
        self.closed = False
        self.frames_sent = 0
        self.stop_audio_sent = 0

    async def messages(self) -> AsyncIterator[InboundMessage]:
        """Yield parsed inbound messages until the socket closes."""
        from starlette.websockets import WebSocketDisconnect

        while not self.closed:
            try:
                raw = await self._transport.receive_text()
            except (WebSocketDisconnect, TransportClosed, RuntimeError) as exc:
                # Starlette raises RuntimeError when receiving on a closed socket.
                logger.info("media websocket closed", extra={"reason": type(exc).__name__})
                self.closed = True
                return
            try:
                msg = parse_inbound(raw)
            except AudioFormatError as exc:
                self._bad_messages += 1
                logger.warning("malformed media message", extra={"error": str(exc), "count": self._bad_messages})
                if self._bad_messages > self._max_bad:
                    raise
                continue
            if msg is not None:
                yield msg

    async def _send(self, payload: str) -> bool:
        if self.closed:
            return False
        async with self._send_lock:
            try:
                await self._transport.send_text(payload)
            except (RuntimeError, ConnectionError, TransportClosed) as exc:
                logger.info("media send failed; socket closed", extra={"error": type(exc).__name__})
                self.closed = True
                return False
        return True

    async def send_audio(self, pcm: bytes) -> bool:
        ok = await self._send(build_audio_message(pcm, self._casing))
        if ok:
            self.frames_sent += 1
        return ok

    async def stop_audio(self) -> bool:
        """Tell ACS to discard audio it has buffered for playback."""
        ok = await self._send(build_stop_audio_message(self._casing))
        if ok:
            self.stop_audio_sent += 1
        return ok

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            await self._transport.close()
        except RuntimeError:
            logger.debug("transport already closed")
