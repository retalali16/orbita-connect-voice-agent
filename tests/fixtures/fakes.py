"""Test doubles for Azure services, used to drive the *real* session pipeline.

Only the external services are faked (STT, TTS, LLM, transport). VAD, endpointing, the state
machine, generation tracking, playback pacing, interruption handling, context management and
tool execution all run the production code.

* :class:`FakeTransport` speaks the ACS media JSON protocol in both directions.
* :class:`CallerSimulator` streams PCM frames in real time (20 ms cadence, like ACS), silence
  between utterances, with optional jitter.
* :class:`ScriptedStt` segments the audio it receives by energy (like a recognizer's own
  endpointing) and emits partials/finals from a script, with configurable latency.
* :class:`FakeTts` produces PCM proportional to the text length and supports cancellation.
* :class:`ScriptedLlm` streams scripted responses token by token and records every prompt.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from app.llm.streaming import LlmEvent, StreamDone, TextDelta, ToolCallRequest
from app.speech.speech_events import SttEvent, SttFinal, SttPartial
from app.telephony.websocket_bridge import TransportClosed
from tests.fixtures import audio_synth as synth

SR = synth.SR
FRAME_BYTES = synth.FRAME_SAMPLES * 2


def audio_data_message(pcm: bytes, ts: datetime, participant: str = "4:+201000000000") -> str:
    return json.dumps(
        {
            "kind": "AudioData",
            "audioData": {
                "timestamp": ts.isoformat().replace("+00:00", "Z"),
                "participantRawID": participant,
                "data": base64.b64encode(pcm).decode(),
                "silent": not any(pcm),
            },
        }
    )


METADATA_MESSAGE = json.dumps(
    {
        "kind": "AudioMetadata",
        "audioMetadata": {
            "subscriptionId": "sub-1",
            "encoding": "PCM",
            "sampleRate": 16000,
            "channels": 1,
            "length": 640,
        },
    }
)


class FakeTransport:
    def __init__(self) -> None:
        self.inbound: asyncio.Queue[str | None] = asyncio.Queue()
        self.sent: list[tuple[float, dict[str, Any]]] = []
        self.closed = False

    async def receive_text(self) -> str:
        msg = await self.inbound.get()
        if msg is None:
            raise TransportClosed()
        return msg

    async def send_text(self, data: str) -> None:
        if self.closed:
            raise RuntimeError("closed")
        self.sent.append((asyncio.get_running_loop().time(), json.loads(data)))

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.closed = True
        self.inbound.put_nowait(None)

    def disconnect(self) -> None:
        """Simulate ACS/network dropping the socket."""
        self.inbound.put_nowait(None)

    # --- inspection helpers
    def audio_times(self) -> list[float]:
        return [t for t, m in self.sent if m.get("Kind") == "AudioData"]

    def stop_times(self) -> list[float]:
        return [t for t, m in self.sent if m.get("Kind") == "StopAudio"]


class CallerSimulator:
    """Streams caller audio continuously (silence when not speaking) like ACS mixed audio."""

    def __init__(
        self,
        transport: FakeTransport,
        jitter: Callable[[int], float] | None = None,
        background: np.ndarray | None = None,
    ) -> None:
        self._t = transport
        self._queue: deque[bytes] = deque()
        self._jitter = jitter
        self._background = synth.frames(background) if background is not None else None
        self._task: asyncio.Task[None] | None = None
        self._ts = datetime(2026, 1, 1, tzinfo=UTC)
        self.frames_sent = 0
        self.speech_started_at: list[float] = []

    def start(self) -> None:
        self._t.inbound.put_nowait(METADATA_MESSAGE)
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def say(self, signal: np.ndarray) -> float:
        """Queue speech; returns its duration in seconds."""
        frames = synth.frames(signal)
        self._queue.extend(frames)
        return len(frames) * 0.02

    async def say_and_wait(self, signal: np.ndarray) -> None:
        self.say(signal)
        while self._queue:
            await asyncio.sleep(0.01)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        start = loop.time()
        silence = b"\x00" * FRAME_BYTES
        i = 0
        while True:
            target = start + i * 0.02
            if self._jitter is not None:
                target += self._jitter(i)
            delay = target - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            if self._queue:
                pcm = self._queue.popleft()
            elif self._background is not None:
                pcm = self._background[i % len(self._background)]
            else:
                pcm = silence
            if self._queue and pcm is not silence and not self.speech_started_at:
                self.speech_started_at.append(loop.time())
            self._t.inbound.put_nowait(audio_data_message(pcm, self._ts + timedelta(milliseconds=20 * i)))
            self.frames_sent += 1
            i += 1


class ScriptedStt:
    """Energy-segmenting fake recognizer. Each detected speech segment consumes one script entry.

    An entry of ``""`` models audio the service cannot recognise (NoMatch -> empty final).
    """

    def __init__(
        self,
        script: list[str],
        partial_every_ms: int = 200,
        latency_s: float = 0.15,
        segmentation_silence_ms: int = 300,
        threshold_dbfs: float = -32.0,
        min_segment_ms: int = 120,
    ) -> None:
        self.script: deque[str] = deque(script)
        self._queue: asyncio.Queue[SttEvent] = asyncio.Queue()
        self._partial_every = partial_every_ms // 20
        self._latency = latency_s
        self._seg_silence = segmentation_silence_ms // 20
        self._threshold = 10 ** (threshold_dbfs / 20.0)
        # A recognizer does not produce words for a 40 ms knock: segments shorter than this
        # are dropped without consuming a script entry (like a real service's NoMatch-less drop).
        self._min_segment = max(1, min_segment_ms // 20)
        self._pending_frames = 0
        self._in_segment = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._text: str | None = None
        self.pushed_frames = 0
        self.recognized: list[str] = []
        self.stopped = False

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        self.stopped = True

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            yield await self._queue.get()

    def _emit_later(self, event_factory: Callable[[float], SttEvent]) -> None:
        loop = asyncio.get_running_loop()
        loop.call_later(self._latency, lambda: self._queue.put_nowait(event_factory(loop.time())))

    def push_audio(self, pcm: bytes) -> None:
        self.pushed_frames += 1
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        speech = rms > self._threshold
        if speech and not self._in_segment:
            self._pending_frames += 1
            if self._pending_frames < self._min_segment:
                return
            self._in_segment = True
            self._speech_frames = self._pending_frames - 1
            self._text = self.script.popleft() if self.script else "unexpected speech"
        elif not speech and not self._in_segment:
            self._pending_frames = 0
        if speech:
            self._silence_frames = 0
            self._speech_frames += 1
            if self._text and self._speech_frames % self._partial_every == 0:
                words = self._text.split()
                n = min(len(words), max(1, self._speech_frames // self._partial_every))
                partial = " ".join(words[:n])
                self._emit_later(lambda t, p=partial: SttPartial(p, "ar-EG", t))
        elif self._in_segment:
            self._silence_frames += 1
            if self._silence_frames == 5 and self._text:
                # Recognizers flush their hypothesis shortly after speech stops: the last partial
                # carries the complete text before the (segmentation-delayed) final.
                full = self._text
                self._emit_later(lambda t, p=full: SttPartial(p, "ar-EG", t))
            if self._silence_frames >= self._seg_silence:
                self._in_segment = False
                text = self._text or ""
                self.recognized.append(text)
                self._emit_later(lambda t, tx=text: SttFinal(tx, "ar-EG" if tx else None, t))


class FakeTts:
    def __init__(
        self,
        ms_per_char: float = 25.0,
        first_chunk_delay_s: float = 0.06,
        chunk_ms: int = 100,
        realtime_factor: float = 0.2,
    ) -> None:
        self.ms_per_char = ms_per_char
        self.first_delay = first_chunk_delay_s
        self.chunk_ms = chunk_ms
        self.rt = realtime_factor
        self.requests: list[str] = []
        self.cancels = 0
        self._cancelled = False
        self.warm_ups = 0

    async def warm_up(self) -> None:
        self.warm_ups += 1

    async def close(self) -> None:
        return None

    async def cancel(self) -> None:
        self.cancels += 1
        self._cancelled = True

    async def synthesize(self, text: str, language: str) -> AsyncIterator[bytes]:
        self._cancelled = False
        self.requests.append(text)
        total_ms = max(200.0, len(text) * self.ms_per_char)
        tone = synth.speech(total_ms / 1000.0, level_dbfs=-20.0, f0=200.0)
        pcm = (np.clip(tone, -1, 1) * 32767).astype("<i2").tobytes()
        step = SR * 2 * self.chunk_ms // 1000
        await asyncio.sleep(self.first_delay)
        for i in range(0, len(pcm), step):
            if self._cancelled:
                return
            yield pcm[i : i + step]
            await asyncio.sleep(self.chunk_ms / 1000.0 * self.rt)


Response = list[LlmEvent] | str | Callable[[list[dict[str, Any]]], list[LlmEvent] | str]


class ScriptedLlm:
    """Responses are assigned per *conversational request*, keyed by (user messages, tool messages)
    in the prompt. A speculative request that is discarded and re-issued for the same turn gets the
    same scripted answer, like a deterministic model would. ``prompts`` holds the latest prompt per
    request (what the model answered in the conversation); ``calls`` holds every raw call."""

    def __init__(
        self, responses: list[Response], first_token_delay_s: float = 0.25, token_delay_s: float = 0.02
    ) -> None:
        self.responses: deque[Response] = deque(responses)
        self.first_delay = first_token_delay_s
        self.token_delay = token_delay_s
        self.calls: list[list[dict[str, Any]]] = []
        self.call_times: list[float] = []
        self._assigned: dict[tuple[int, int], Response] = {}
        self._latest: dict[tuple[int, int], tuple[float, list[dict[str, Any]]]] = {}

    @property
    def prompts(self) -> list[list[dict[str, Any]]]:
        return [msgs for _, msgs in self._latest.values()]

    @property
    def prompt_times(self) -> list[float]:
        return [t for t, _ in self._latest.values()]

    async def stream_chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> AsyncGenerator[LlmEvent]:
        now = asyncio.get_running_loop().time()
        snapshot = [dict(m) for m in messages]
        self.calls.append(snapshot)
        self.call_times.append(now)
        key = (sum(m["role"] == "user" for m in messages), sum(m["role"] == "tool" for m in messages))
        if key not in self._assigned:
            self._assigned[key] = self.responses.popleft() if self.responses else "حاضر."
            self._latest[key] = (now, snapshot)
        else:
            self._latest[key] = (self._latest[key][0], snapshot)
        spec: Response = self._assigned[key]
        if callable(spec):
            spec = spec(messages)
        events: list[LlmEvent]
        if isinstance(spec, str):
            events = [TextDelta(w + " ") for w in spec.split(" ")]
        else:
            events = spec
        await asyncio.sleep(self.first_delay)
        for ev in events:
            yield ev
            if isinstance(ev, TextDelta):
                await asyncio.sleep(self.token_delay)
        yield StreamDone("stop", 100, 20)


def tool_call(name: str, call_id: str, **arguments: Any) -> ToolCallRequest:
    raw = json.dumps(arguments, ensure_ascii=False)
    return ToolCallRequest(id=call_id, name=name, arguments=arguments, raw_arguments=raw)


def user_messages(messages: list[dict[str, Any]]) -> list[str]:
    return [str(m["content"]) for m in messages if m["role"] == "user"]


def assistant_messages(messages: list[dict[str, Any]]) -> list[str]:
    return [str(m.get("content") or "") for m in messages if m["role"] == "assistant"]
