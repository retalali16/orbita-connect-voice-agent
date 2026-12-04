"""Streaming text-to-speech with Azure AI Speech.

One synthesizer per call session (connection pre-opened at call start to save the TLS + auth
handshake on the first sentence). Requests are serialized; audio chunks from the SDK's
``synthesizing`` event are bridged to an asyncio queue owned by the current request and
yielded immediately, so the first audio reaches the caller before the sentence is fully
synthesized.

Cancellation (barge-in): ``cancel()`` detaches the current request's queue first – any chunk
the SDK still emits afterwards is dropped on the floor – and then asks the service to stop.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core.config import SpeechSettings
from app.core.exceptions import Component, DependencyUnavailable
from app.speech.speech_config import build_speech_config, build_ssml

if TYPE_CHECKING:
    import azure.cognitiveservices.speech as speechsdk

logger = logging.getLogger(__name__)

_END = object()


@dataclass
class _Request:
    queue: asyncio.Queue[Any] = field(default_factory=lambda: asyncio.Queue(maxsize=512))
    error: str | None = None


class AzureTtsEngine:
    def __init__(
        self, settings: SpeechSettings, sample_rate: int, managed_identity_client_id: str | None = None
    ) -> None:
        self._settings = settings
        self._sample_rate = sample_rate
        self._mi_client_id = managed_identity_client_id
        self._synth: speechsdk.SpeechSynthesizer | None = None
        self._connection: speechsdk.Connection | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._current: _Request | None = None
        self._lock = asyncio.Lock()
        self._warm_lock = asyncio.Lock()

    def _voice_for(self, language: str) -> str:
        return self._settings.voice_ar if language.lower().startswith("ar") else self._settings.voice_en

    async def warm_up(self) -> None:
        """Open the synthesis connection (idempotent; concurrent callers share one connection)."""
        if self._synth is not None:
            return
        async with self._warm_lock:
            if self._synth is None:
                await self._open()

    async def _open(self) -> None:
        import azure.cognitiveservices.speech as speechsdk

        self._loop = asyncio.get_running_loop()
        cfg = build_speech_config(self._settings, self._mi_client_id)
        fmt = (
            speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
            if self._sample_rate == 24000
            else speechsdk.SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm
        )
        cfg.set_speech_synthesis_output_format(fmt)
        synth = speechsdk.SpeechSynthesizer(speech_config=cfg, audio_config=None)
        synth.synthesizing.connect(self._on_synthesizing)
        synth.synthesis_completed.connect(self._on_completed)
        synth.synthesis_canceled.connect(self._on_canceled)
        connection = speechsdk.Connection.from_speech_synthesizer(synth)
        await asyncio.to_thread(connection.open, True)
        self._synth, self._connection = synth, connection

    async def close(self) -> None:
        await self.cancel()
        if self._connection is not None:
            await asyncio.to_thread(self._connection.close)
        self._synth = None
        self._connection = None

    # SDK thread -> loop bridges. They target whichever request is current *at delivery time*;
    # after cancel() the current request is None and late chunks are discarded.
    def _deliver(self, item: Any) -> None:
        req = self._current
        if req is None:
            return
        if req.queue.full() and item is not _END:
            logger.warning("tts chunk queue full; consumer too slow")
            return
        req.queue.put_nowait(item)

    def _on_synthesizing(self, evt: Any) -> None:
        data = evt.result.audio_data
        if data and self._loop is not None:
            self._loop.call_soon_threadsafe(self._deliver, bytes(data))

    def _on_completed(self, evt: Any) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._deliver, _END)

    def _on_canceled(self, evt: Any) -> None:
        details = evt.result.cancellation_details
        message = f"{details.reason}: {details.error_details}"

        def _fail() -> None:
            if self._current is not None:
                self._current.error = message
                self._deliver(_END)

        if self._loop is not None:
            self._loop.call_soon_threadsafe(_fail)

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        if self._synth is None:
            await self.warm_up()
        assert self._synth is not None
        async with self._lock:
            req = _Request()
            self._current = req
            ssml = build_ssml(text, self._voice_for(language), language, self._settings.tts_rate)
            self._synth.speak_ssml_async(ssml)  # non-blocking; result arrives via events
            try:
                while True:
                    item = await req.queue.get()
                    if item is _END:
                        break
                    yield item
                if req.error and self._current is req:
                    raise DependencyUnavailable(f"tts failed: {req.error}", component=Component.SPEECH_TTS)
            finally:
                if self._current is req:
                    self._current = None

    async def cancel(self) -> None:
        req, self._current = self._current, None
        if req is None:
            return
        if not req.queue.full():
            req.queue.put_nowait(_END)  # wake the consumer; a full queue already has items to drain
        if self._synth is not None:
            synth = self._synth
            await asyncio.to_thread(lambda: synth.stop_speaking_async().get())
