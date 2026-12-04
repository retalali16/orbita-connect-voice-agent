"""ElevenLabs TTS provider: request shape, PCM framing, errors, cancellation and provider selection."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import ElevenLabsSettings, Settings, SpeechSettings
from app.core.exceptions import DependencyUnavailable
from app.speech.tts_elevenlabs import ElevenLabsTtsEngine


async def _stream(parts: list[bytes]):  # type: ignore[no-untyped-def]
    for part in parts:
        yield part


SETTINGS = ElevenLabsSettings(api_key=SecretStr("test-key"), voice_id="voice123")


def _engine(handler) -> ElevenLabsTtsEngine:  # type: ignore[no-untyped-def]
    return ElevenLabsTtsEngine(SETTINGS, 16000, transport=httpx.MockTransport(handler))


async def test_streams_pcm_in_whole_samples_and_sends_the_right_request() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={})
        # Odd-sized network chunks must never split a 16-bit sample.
        return httpx.Response(200, content=_stream([b"\x01\x02\x03", b"\x04\x05", b"\x06"]))

    tts = _engine(handler)
    chunks = [c async for c in tts.synthesize("باقة Home 250 جاهزة", "ar-EG")]
    assert b"".join(chunks) == b"\x01\x02\x03\x04\x05\x06" and all(len(c) % 2 == 0 for c in chunks)
    post = next(r for r in seen if r.method == "POST")
    assert post.url.path == "/v1/text-to-speech/voice123/stream"
    assert post.url.params["output_format"] == "pcm_16000"
    assert post.headers["xi-api-key"] == "test-key"
    body = json.loads(post.content)
    assert body == {"text": "باقة Home 250 جاهزة", "model_id": "eleven_flash_v2_5", "language_code": "ar"}
    await tts.close()


async def test_http_errors_become_dependency_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "invalid key"}) if request.method == "POST" else httpx.Response(200)

    tts = _engine(handler)
    with pytest.raises(DependencyUnavailable, match="HTTP 401"):
        _ = [c async for c in tts.synthesize("مرحبا", "ar-EG")]
    await tts.close()


async def test_cancel_stops_the_stream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return (
            httpx.Response(200, content=_stream([b"\x00\x00"] * 50))
            if request.method == "POST"
            else httpx.Response(200)
        )

    tts = _engine(handler)
    got = []
    async for chunk in tts.synthesize("جملة طويلة", "ar-EG"):
        got.append(chunk)
        await tts.cancel()  # barge-in after the first chunk
    assert len(got) == 1
    await tts.close()


def test_missing_settings_are_rejected_and_the_factory_falls_back_to_azure() -> None:
    with pytest.raises(DependencyUnavailable):
        ElevenLabsTtsEngine(ElevenLabsSettings(), 16000)
    from app.core.lifecycle import _speech_factories

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        speech=SpeechSettings(tts_provider="elevenlabs", key=SecretStr("k"), region="eastus"),
        elevenlabs=ElevenLabsSettings(),
    )
    container = type("C", (), {"missing": {"speech": []}})()
    _, tts_factory = _speech_factories(settings, container)  # type: ignore[arg-type]
    assert type(tts_factory()).__name__ == "AzureTtsEngine"
    # Live finding: "ELEVENLABS_API_KEY=" (blank line in .env) was taken as a key, so no fallback.
    blank = ElevenLabsSettings(api_key="  ", voice_id="")  # type: ignore[arg-type]
    assert blank.api_key is None and blank.voice_id is None


class _Voice:
    def __init__(self, name: str, fail: str | None = None) -> None:
        self.name, self.fail, self.spoken = name, fail, []

    async def synthesize(self, text: str, language: str):  # type: ignore[no-untyped-def]
        if self.fail:
            raise DependencyUnavailable(f"elevenlabs tts failed: {self.fail}", component=None)  # type: ignore[arg-type]
        self.spoken.append(text)
        yield self.name.encode()

    async def warm_up(self) -> None: ...
    async def cancel(self) -> None: ...
    async def close(self) -> None: ...


async def test_refused_voice_falls_back_to_azure_for_the_rest_of_the_call() -> None:
    # Live 2026-11-09: HTTP 402 "Free users cannot use library voices via the API" - the call must
    # not go silent; Azure speaks instead.
    from app.speech.tts_elevenlabs import FallbackTtsEngine

    primary, azure = _Voice("el", fail="HTTP 402 paid_plan_required"), _Voice("azure")
    tts = FallbackTtsEngine(primary, lambda: azure, name="elevenlabs")
    assert b"".join([c async for c in tts.synthesize("جملة أولى", "ar-EG")]) == b"azure"
    primary.fail = None  # even if it would work now, a permanent error keeps the call on Azure
    assert b"".join([c async for c in tts.synthesize("جملة تانية", "ar-EG")]) == b"azure"
    assert azure.spoken == ["جملة أولى", "جملة تانية"] and primary.spoken == []


async def test_transient_error_retries_the_primary_on_the_next_sentence() -> None:
    from app.speech.tts_elevenlabs import FallbackTtsEngine

    primary, azure = _Voice("el", fail="ReadTimeout"), _Voice("azure")
    tts = FallbackTtsEngine(primary, lambda: azure, name="elevenlabs")
    assert b"".join([c async for c in tts.synthesize("أولى", "ar-EG")]) == b"azure"
    primary.fail = None
    assert b"".join([c async for c in tts.synthesize("تانية", "ar-EG")]) == b"el"
