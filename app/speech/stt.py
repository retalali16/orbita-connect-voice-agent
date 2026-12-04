"""Streaming speech-to-text with Azure AI Speech (continuous recognition + language ID).

Threading model: the Speech SDK invokes callbacks on its own native threads. Every callback
hops onto the session's event loop with ``loop.call_soon_threadsafe`` and lands in a bounded
asyncio queue. When that queue is full, partial results (which are superseded by the next
partial anyway) are dropped; final results evict the oldest queued item instead of being lost.

Resilience: on a recoverable cancellation (network error, service timeout) the recognizer is
rebuilt with exponential backoff and the last ``replay_ms`` of audio is replayed into the new
stream so words spoken during the reconnect are not lost.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from app.core.config import SpeechSettings
from app.core.resilience import RetryPolicy
from app.speech.speech_config import build_speech_config
from app.speech.speech_events import SttError, SttEvent, SttFinal, SttPartial

if TYPE_CHECKING:
    import azure.cognitiveservices.speech as speechsdk

logger = logging.getLogger(__name__)

_TICKS_PER_MS = 10_000  # SDK offsets/durations are in 100 ns units

# Phrase-list hints (account numbers dictated in Egyptian Arabic, product names).
_PHRASES = (
    "صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة",
    "أصفار", "تلات أصفار", "أربع أصفار", "خمس أصفار", "صفرين", "مليون", "تسعة مليون",
    "رقم الحساب", "Home 140", "Home 250", "Home 400", "راوتر", "أوربيتا كونكت",
)  # fmt: skip


class AzureSttEngine:
    def __init__(
        self,
        settings: SpeechSettings,
        sample_rate: int,
        frame_ms: int,
        managed_identity_client_id: str | None = None,
        replay_ms: int = 1000,
        max_restarts: int = 5,
    ) -> None:
        self._settings = settings
        self._sample_rate = sample_rate
        self._mi_client_id = managed_identity_client_id
        self._queue: asyncio.Queue[SttEvent] = asyncio.Queue(maxsize=settings.stt_queue_size)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._recognizer: speechsdk.SpeechRecognizer | None = None
        self._stream: speechsdk.audio.PushAudioInputStream | None = None
        self._replay: deque[bytes] = deque(maxlen=max(1, replay_ms // frame_ms))
        self._restart_policy = RetryPolicy(max_attempts=max_restarts, base_delay_s=0.2, max_delay_s=3.0)
        self._restarts = 0
        self._restart_task: asyncio.Task[None] | None = None
        self._stopped = False

    # ----------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self._open()

    async def _open(self) -> None:
        import azure.cognitiveservices.speech as speechsdk

        cfg = build_speech_config(self._settings, self._mi_client_id)
        cfg.set_property(
            speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, str(self._settings.segmentation_silence_ms)
        )
        cfg.set_property(
            speechsdk.PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs,
            str(self._settings.initial_silence_timeout_ms),
        )
        cfg.set_profanity(getattr(speechsdk.ProfanityOption, self._settings.profanity.capitalize()))
        cfg.output_format = speechsdk.OutputFormat.Detailed

        fmt = speechsdk.audio.AudioStreamFormat(samples_per_second=self._sample_rate, bits_per_sample=16, channels=1)
        stream = speechsdk.audio.PushAudioInputStream(stream_format=fmt)
        audio_config = speechsdk.audio.AudioConfig(stream=stream)

        languages = self._settings.languages
        if len(languages) > 1:
            cfg.set_property(speechsdk.PropertyId.SpeechServiceConnection_LanguageIdMode, "Continuous")
            auto = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(languages=languages)
            recognizer = speechsdk.SpeechRecognizer(
                speech_config=cfg, audio_config=audio_config, auto_detect_source_language_config=auto
            )
        else:
            recognizer = speechsdk.SpeechRecognizer(speech_config=cfg, audio_config=audio_config, language=languages[0])

        try:
            # Bias recognition toward digit words: live calls heard "تسعة" as "Dessert" / "Oh" and
            # "أصفار" as "4" when callers dictated account numbers quickly.
            grammar = speechsdk.PhraseListGrammar.from_recognizer(recognizer)
            for phrase in _PHRASES:
                grammar.addPhrase(phrase)
        except (RuntimeError, ValueError, AttributeError) as exc:  # an optimisation; recognition works without
            logger.warning("stt phrase list not applied", extra={"error": type(exc).__name__})

        recognizer.recognizing.connect(self._on_recognizing)
        recognizer.recognized.connect(self._on_recognized)
        recognizer.canceled.connect(self._on_canceled)

        # start_continuous_recognition_async returns a ResultFuture whose .get() blocks.
        await asyncio.to_thread(lambda: recognizer.start_continuous_recognition_async().get())
        self._recognizer, self._stream = recognizer, stream
        for chunk in self._replay:
            stream.write(chunk)
        logger.info("stt recognizer started", extra={"languages": languages, "restarts": self._restarts})

    async def stop(self) -> None:
        self._stopped = True
        if self._restart_task is not None:
            self._restart_task.cancel()
        await self._close_current()

    async def _close_current(self) -> None:
        recognizer, stream = self._recognizer, self._stream
        self._recognizer = self._stream = None
        if stream is not None:
            stream.close()
        if recognizer is not None:
            for signal in (recognizer.recognizing, recognizer.recognized, recognizer.canceled):
                signal.disconnect_all()
            await asyncio.to_thread(lambda: recognizer.stop_continuous_recognition_async().get())

    # ----------------------------------------------------------------- audio + events

    def push_audio(self, pcm: bytes) -> None:
        self._replay.append(pcm)
        if self._stream is not None:
            self._stream.write(pcm)

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            yield await self._queue.get()

    def _emit_threadsafe(self, event: SttEvent) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._enqueue, event)

    def _enqueue(self, event: SttEvent) -> None:
        if self._queue.full():
            if isinstance(event, SttPartial):
                return  # superseded by the next partial
            try:
                dropped = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                dropped = None
            logger.warning("stt queue full; dropped oldest event", extra={"dropped": type(dropped).__name__})
        self._queue.put_nowait(event)

    @staticmethod
    def _language(result: Any) -> str | None:
        import azure.cognitiveservices.speech as speechsdk

        try:
            lang = speechsdk.AutoDetectSourceLanguageResult(result).language
        except (RuntimeError, ValueError):
            return None
        return lang or None

    def _now(self) -> float:
        return self._loop.time() if self._loop is not None else 0.0

    def _on_recognizing(self, evt: Any) -> None:
        text = evt.result.text
        if text:
            self._emit_threadsafe(SttPartial(text=text, language=self._language(evt.result), received_at=self._now()))

    def _on_recognized(self, evt: Any) -> None:
        import azure.cognitiveservices.speech as speechsdk

        result = evt.result
        if result.reason == speechsdk.ResultReason.RecognizedSpeech and result.text:
            self._emit_threadsafe(
                SttFinal(
                    text=result.text,
                    language=self._language(result),
                    received_at=self._now(),
                    offset_ms=int(result.offset) // _TICKS_PER_MS,
                    duration_ms=int(result.duration) // _TICKS_PER_MS,
                )
            )
        elif result.reason == speechsdk.ResultReason.NoMatch:
            # Speech-like audio that produced no words: report an empty final so endpointing
            # can discard the segment as noise without waiting for its grace timeout.
            self._emit_threadsafe(SttFinal(text="", language=None, received_at=self._now()))

    def _on_canceled(self, evt: Any) -> None:
        import azure.cognitiveservices.speech as speechsdk

        details = evt.cancellation_details
        if details.reason == speechsdk.CancellationReason.EndOfStream or self._stopped:
            return
        retryable = details.code in {
            speechsdk.CancellationErrorCode.ConnectionFailure,
            speechsdk.CancellationErrorCode.ServiceTimeout,
            speechsdk.CancellationErrorCode.ServiceUnavailable,
            speechsdk.CancellationErrorCode.ServiceError,
            speechsdk.CancellationErrorCode.TooManyRequests,
        }
        message = f"{details.code}: {details.error_details}"
        self._emit_threadsafe(SttError(message=message, retryable=retryable, received_at=self._now()))
        if retryable and self._loop is not None:
            self._loop.call_soon_threadsafe(self._schedule_restart)

    def _schedule_restart(self) -> None:
        if self._stopped or (self._restart_task is not None and not self._restart_task.done()):
            return
        self._restart_task = asyncio.get_running_loop().create_task(self._restart(), name="stt-restart")

    async def _restart(self) -> None:
        self._restarts += 1
        if self._restarts > self._restart_policy.max_attempts:
            logger.error("stt restart budget exhausted")
            self._enqueue(SttError("stt unavailable after restarts", retryable=False, received_at=self._now()))
            return
        await asyncio.sleep(self._restart_policy.backoff(self._restarts))
        await self._close_current()
        try:
            await self._open()
        except Exception as exc:  # SDK raises RuntimeError subclasses; report and retry
            logger.exception("stt reopen failed")
            self._enqueue(SttError(f"reopen failed: {exc}", retryable=True, received_at=self._now()))
            self._schedule_restart()
