"""ACS bidirectional media-streaming WebSocket protocol.

Inbound (ACS -> app), per Microsoft Learn "Audio streaming quickstart":

    {"kind": "AudioMetadata", "audioMetadata": {"subscriptionId": "...", "encoding": "PCM",
                                                "sampleRate": 16000, "channels": 1, "length": 640}}
    {"kind": "AudioData", "audioData": {"timestamp": "2024-11-15T19:16:12.925Z",
                                        "participantRawID": "8:acs:...", "data": "<base64 PCM>",
                                        "silent": false}}
    {"kind": "DtmfData", "dtmfData": {"data": "3"}}

Outbound (app -> ACS). The only literal JSON Microsoft documents is the Python sample, which
uses PascalCase property names:

    {"Kind": "AudioData", "AudioData": {"Data": "<base64 PCM>"}, "StopAudio": null}
    {"Kind": "StopAudio", "AudioData": null, "StopAudio": {}}

The .NET/Java/JS SDKs produce these messages via helpers whose serialized casing is not shown
in the docs, so the casing is configurable (``ACS_OUTBOUND_JSON_CASING``); PascalCase, the
documented form, is the default. Parsing of inbound messages accepts either casing.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from app.core.exceptions import AudioFormatError, Component

PCM_SAMPLE_WIDTH = 2  # 16-bit little endian


@dataclass(frozen=True, slots=True)
class AudioMetadata:
    subscription_id: str | None
    encoding: str
    sample_rate: int
    channels: int
    length: int


@dataclass(frozen=True, slots=True)
class AudioFrame:
    pcm: bytes
    timestamp: datetime | None
    participant_raw_id: str | None
    silent: bool


@dataclass(frozen=True, slots=True)
class DtmfTone:
    tone: str


InboundMessage = AudioMetadata | AudioFrame | DtmfTone


def _ci_get(obj: dict[str, Any], key: str) -> Any:
    """Case-insensitive dict lookup (ACS samples use both camelCase and PascalCase)."""
    if key in obj:
        return obj[key]
    lower = key.lower()
    for k, v in obj.items():
        if k.lower() == lower:
            return v
    return None


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_inbound(raw: str | bytes) -> InboundMessage | None:
    """Parse one WebSocket text message. Returns ``None`` for kinds we do not handle.

    Raises :class:`AudioFormatError` for malformed JSON or invalid audio payloads.
    """
    try:
        msg = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise AudioFormatError(f"invalid media message JSON: {exc}", component=Component.WEBSOCKET) from exc
    if not isinstance(msg, dict):
        raise AudioFormatError("media message is not an object", component=Component.WEBSOCKET)

    kind = _ci_get(msg, "kind")
    if kind == "AudioData":
        body = _ci_get(msg, "audioData") or {}
        data_b64 = _ci_get(body, "data")
        silent = bool(_ci_get(body, "silent"))
        pcm = b""
        if data_b64:
            try:
                pcm = base64.b64decode(data_b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise AudioFormatError("invalid base64 audio", component=Component.WEBSOCKET) from exc
        if len(pcm) % PCM_SAMPLE_WIDTH:
            raise AudioFormatError(f"odd PCM16 payload length {len(pcm)}", component=Component.WEBSOCKET)
        return AudioFrame(
            pcm=pcm,
            timestamp=_parse_timestamp(_ci_get(body, "timestamp")),
            participant_raw_id=_ci_get(body, "participantRawID"),
            silent=silent,
        )
    if kind == "AudioMetadata":
        body = _ci_get(msg, "audioMetadata") or {}
        try:
            return AudioMetadata(
                subscription_id=_ci_get(body, "subscriptionId"),
                encoding=str(_ci_get(body, "encoding") or "PCM"),
                sample_rate=int(_ci_get(body, "sampleRate")),
                channels=int(_ci_get(body, "channels") or 1),
                length=int(_ci_get(body, "length") or 0),
            )
        except (TypeError, ValueError) as exc:
            raise AudioFormatError(f"invalid audio metadata: {body}", component=Component.WEBSOCKET) from exc
    if kind == "DtmfData":
        body = _ci_get(msg, "dtmfData") or {}
        tone = _ci_get(body, "data")
        return DtmfTone(tone=str(tone)) if tone is not None else None
    return None


Casing = Literal["pascal", "camel"]


def build_audio_message(pcm: bytes, casing: Casing = "pascal") -> str:
    data = base64.b64encode(pcm).decode("ascii")
    if casing == "pascal":
        return json.dumps({"Kind": "AudioData", "AudioData": {"Data": data}, "StopAudio": None})
    return json.dumps({"kind": "AudioData", "audioData": {"data": data}, "stopAudio": None})


def build_stop_audio_message(casing: Casing = "pascal") -> str:
    if casing == "pascal":
        return json.dumps({"Kind": "StopAudio", "AudioData": None, "StopAudio": {}})
    return json.dumps({"kind": "StopAudio", "audioData": None, "stopAudio": {}})


def validate_metadata(meta: AudioMetadata, expected_rate: int) -> None:
    if meta.encoding.upper() != "PCM":
        raise AudioFormatError(f"unsupported encoding {meta.encoding}", component=Component.WEBSOCKET)
    if meta.channels != 1:
        raise AudioFormatError(f"expected mono audio, got {meta.channels} channels", component=Component.WEBSOCKET)
    if meta.sample_rate != expected_rate:
        raise AudioFormatError(
            f"sample rate mismatch: ACS={meta.sample_rate} configured={expected_rate}",
            component=Component.WEBSOCKET,
        )
