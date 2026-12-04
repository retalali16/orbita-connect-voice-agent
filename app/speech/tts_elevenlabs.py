"""Streaming text-to-speech with ElevenLabs (optional alternative to Azure; ``SPEECH_TTS_PROVIDER``).

Same contract as :class:`app.speech.tts.AzureTtsEngine`: raw PCM16 mono chunks at the session
sample rate are yielded as they arrive, ``cancel()`` stops the in-flight request at once (barge-in)
and ``warm_up()`` opens the HTTPS connection before the first sentence.

Request: ``POST /v1/text-to-speech/{voice_id}/stream?output_format=pcm_16000`` with the agent's
sentence. Only that sentence is sent - the same text the caller hears (already PII-redacted; it can
contain the caller's first name). Using this provider in production needs the company's approval
because the text leaves Azure.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from app.core.config import ElevenLabsSettings
from app.core.exceptions import Component, DependencyUnavailable

logger = logging.getLogger(__name__)

_API = "https://api.elevenlabs.io"


class ElevenLabsTtsEngine:
    def __init__(
        self, settings: ElevenLabsSettings, sample_rate: int, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        if settings.api_key is None or not settings.voice_id:
            raise DependencyUnavailable(
                "ElevenLabs needs ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID", component=Component.SPEECH_TTS
            )
        self._s = settings
        self._transport = transport  # tests only (httpx.MockTransport)
        self._format = f"pcm_{sample_rate}"
        self._client: httpx.AsyncClient | None = None
        self._response: httpx.Response | None = None
        self._cancelled = False
        self._lock = asyncio.Lock()
        self._warm_lock = asyncio.Lock()

    def _headers(self) -> dict[str, str]:
        assert self._s.api_key is not None
        return {"xi-api-key": self._s.api_key.get_secret_value()}

    async def warm_up(self) -> None:
        """Open the connection (TLS) now so the first sentence does not pay for it."""
        async with self._warm_lock:  # concurrent callers (greeting warm-up, first answer) share one client
            if self._client is not None:
                return
            self._client = httpx.AsyncClient(
                base_url=_API,
                timeout=httpx.Timeout(self._s.timeout_s, read=self._s.timeout_s),
                limits=httpx.Limits(keepalive_expiry=120),
                transport=self._transport,
            )
            try:
                await self._client.get(f"/v1/voices/{self._s.voice_id}", headers=self._headers())
            except httpx.HTTPError as exc:
                logger.warning("elevenlabs warm-up failed", extra={"error": type(exc).__name__})

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        await self.warm_up()
        assert self._client is not None
        async with self._lock:
            self._cancelled = False
            body: dict[str, object] = {"text": text, "model_id": self._s.model_id}
            if self._s.force_language:
                body["language_code"] = "ar" if language.lower().startswith("ar") else "en"
            carry = b""
            try:
                async with self._client.stream(
                    "POST",
                    f"/v1/text-to-speech/{self._s.voice_id}/stream",
                    params={"output_format": self._format},
                    json=body,
                    headers=self._headers(),
                ) as response:
                    if response.status_code != 200:
                        detail = (await response.aread())[:300].decode("utf-8", "replace")
                        raise DependencyUnavailable(
                            f"elevenlabs tts failed: HTTP {response.status_code} {detail}",
                            component=Component.SPEECH_TTS,
                        )
                    self._response = response
                    async for chunk in response.aiter_bytes():
                        if self._cancelled:
                            break
                        data = carry + chunk
                        whole = len(data) - (len(data) % 2)  # never split a 16-bit sample
                        carry = data[whole:]
                        if whole:
                            yield data[:whole]
            except httpx.HTTPError as exc:
                if self._cancelled:
                    return
                raise DependencyUnavailable(
                    f"elevenlabs tts unavailable: {type(exc).__name__}", component=Component.SPEECH_TTS
                ) from exc
            finally:
                self._response = None

    async def cancel(self) -> None:
        self._cancelled = True
        response = self._response
        if response is not None:
            try:
                await response.aclose()
            except httpx.HTTPError:
                logger.debug("elevenlabs stream already closed")

    async def close(self) -> None:
        await self.cancel()
        if self._client is not None:
            await self._client.aclose()
            self._client = None


# HTTP statuses that will not fix themselves during a call (bad key, plan, unknown voice).
_PERMANENT = ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "HTTP 422")


class FallbackTtsEngine:
    """Primary TTS (e.g. ElevenLabs) with an automatic switch to a secondary (Azure).

    A sentence that fails *before its first audio chunk* is re-spoken by the secondary engine, so the
    caller never hears silence. A permanent error (key, plan, voice) switches the rest of the call
    to the secondary; a transient one retries the primary on the next sentence.
    """

    def __init__(self, primary: Any, secondary_factory: Callable[[], Any], name: str = "primary") -> None:
        self._primary = primary
        self._secondary_factory = secondary_factory
        self._secondary: Any = None
        self._use_secondary = False
        self._name = name

    def _fallback(self) -> Any:
        if self._secondary is None:
            self._secondary = self._secondary_factory()
        return self._secondary

    async def warm_up(self) -> None:
        if self._use_secondary:
            await self._fallback().warm_up()
        else:
            await self._primary.warm_up()

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        if not self._use_secondary:
            started = False
            try:
                async for chunk in self._primary.synthesize(text, language):
                    started = True
                    yield chunk
                return
            except DependencyUnavailable as exc:
                if started:
                    raise  # part of the sentence was heard; the normal TTS failure path handles it
                permanent = any(code in str(exc) for code in _PERMANENT)
                self._use_secondary = self._use_secondary or permanent
                logger.warning(
                    "tts provider failed; speaking this sentence with the fallback voice",
                    extra={"provider": self._name, "permanent": permanent, "error": str(exc)[:300]},
                )
        async for chunk in self._fallback().synthesize(text, language):
            yield chunk

    async def cancel(self) -> None:
        await self._primary.cancel()
        if self._secondary is not None:
            await self._secondary.cancel()

    async def close(self) -> None:
        await self._primary.close()
        if self._secondary is not None:
            await self._secondary.close()
