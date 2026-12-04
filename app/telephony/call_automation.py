"""Azure Communication Services Call Automation operations (official async SDK).

Verified against ``azure-communication-callautomation`` 1.6.1:

* ``CallAutomationClient.answer_call(incoming_call_context, callback_url, *, media_streaming=...,
  cognitive_services_endpoint=..., operation_context=...)``
* ``MediaStreamingOptions(transport_url, transport_type, content_type, audio_channel_type,
  start_media_streaming, enable_bidirectional, audio_format)``
* ``CallConnectionClient.transfer_call_to_participant(target, *, operation_context,
  operation_callback_url, sip_headers, voip_headers, source_caller_id_number)``
* ``CallConnectionClient.hang_up(is_for_everyone)``
* ``CallAutomationClient.start_recording(call_connection_id=..., recording_state_callback_url=...,
  recording_content_type, recording_channel_type, recording_format_type)``
* ``CallAutomationClient.download_recording(recording_url)`` (coroutine; see ``download_recording``)

Callback and media URLs carry an HMAC token bound to the call id (verified by our endpoints in
addition to the ACS-signed JWT).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from azure.communication.callautomation import (
    AudioFormat,
    CommunicationUserIdentifier,
    MediaStreamingAudioChannelType,
    MediaStreamingContentType,
    MediaStreamingOptions,
    MicrosoftTeamsAppIdentifier,
    PhoneNumberIdentifier,
    RecordingChannel,
    RecordingContent,
    RecordingFormat,
    StreamingTransportType,
)
from azure.communication.callautomation.aio import CallAutomationClient

from app.core.config import Settings
from app.core.exceptions import Component, ConfigurationError, classify_exception
from app.core.security import sign_token

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AnswerResult:
    call_connection_id: str
    server_call_id: str | None
    correlation_id: str | None


def parse_raw_id(raw_id: str | None) -> tuple[str, str] | None:
    """Return (kind, value) for an ACS raw identifier: '4:+1555' -> ('phone', '+1555')."""
    if not raw_id:
        return None
    if raw_id.startswith("4:"):
        return "phone", raw_id[2:]
    if raw_id.startswith("8:acs:") or raw_id.startswith("8:spool:"):
        return "acs_user", raw_id
    if raw_id.startswith("28:"):
        return "teams_app", raw_id
    return "unknown", raw_id


def build_target(kind: str, value: str) -> Any:
    if kind == "phone":
        return PhoneNumberIdentifier(value)
    if kind == "acs_user":
        return CommunicationUserIdentifier(value)
    if kind == "teams_app":
        return MicrosoftTeamsAppIdentifier(value)
    raise ConfigurationError(f"unsupported transfer target type {kind}", component=Component.ACS)


class AcsCallAutomation:
    def __init__(self, settings: Settings, credential: AsyncTokenCredential | None = None) -> None:
        self._settings = settings
        acs = settings.acs
        if acs.connection_string is not None:
            self._client = CallAutomationClient.from_connection_string(acs.connection_string.get_secret_value())
        elif acs.endpoint and credential is not None:
            self._client = CallAutomationClient(acs.endpoint, credential)
        else:
            raise ConfigurationError(
                "ACS_CONNECTION_STRING or ACS_ENDPOINT + managed identity required", component=Component.ACS
            )
        if not acs.callback_base_url:
            raise ConfigurationError("ACS_CALLBACK_BASE_URL is required", component=Component.ACS)
        if settings.security.url_signing_key is None:
            raise ConfigurationError("SECURITY_URL_SIGNING_KEY is required to sign ACS URLs", component=Component.ACS)
        self._key = settings.security.url_signing_key.get_secret_value().encode()

    def _token(self, call_id: str) -> str:
        return quote(sign_token(self._key, call_id, self._settings.acs.media_token_ttl_s))

    def callback_url(self, call_id: str) -> str:
        base = str(self._settings.acs.callback_base_url).rstrip("/")
        return f"{base}/api/callbacks/{call_id}?token={self._token(call_id)}"

    def media_url(self, call_id: str) -> str:
        base = self._settings.acs.websocket_base_url or str(self._settings.acs.callback_base_url)
        base = base.rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
        return f"{base}/ws/media/{call_id}?token={self._token(call_id)}"

    async def answer(self, incoming_call_context: str, call_id: str) -> AnswerResult:
        s = self._settings
        media = MediaStreamingOptions(
            transport_url=self.media_url(call_id),
            transport_type=StreamingTransportType.WEBSOCKET,
            content_type=MediaStreamingContentType.AUDIO,
            audio_channel_type=(
                MediaStreamingAudioChannelType.UNMIXED
                if s.acs.audio_channel == "unmixed"
                else MediaStreamingAudioChannelType.MIXED
            ),
            start_media_streaming=True,
            enable_bidirectional=True,
            audio_format=AudioFormat.PCM24_K_MONO if s.audio.sample_rate == 24000 else AudioFormat.PCM16_K_MONO,
        )
        try:
            props = await self._client.answer_call(
                incoming_call_context,
                self.callback_url(call_id),
                media_streaming=media,
                cognitive_services_endpoint=s.acs.cognitive_services_endpoint,
                operation_context=call_id,
            )
        except Exception as exc:
            raise classify_exception(exc, Component.ACS) from exc
        if not props.call_connection_id:
            raise classify_exception(RuntimeError("answer_call returned no call_connection_id"), Component.ACS)
        return AnswerResult(
            call_connection_id=props.call_connection_id,
            server_call_id=getattr(props, "server_call_id", None),
            correlation_id=getattr(props, "correlation_id", None),
        )

    async def transfer(
        self,
        call_connection_id: str,
        call_id: str,
        operation_context: str,
        context_headers: dict[str, str] | None = None,
    ) -> None:
        """Request the transfer. Success is confirmed only by the CallTransferAccepted event."""
        acs = self._settings.acs
        if not acs.transfer_target:
            raise ConfigurationError("ACS_TRANSFER_TARGET is not configured", component=Component.ACS)
        target = build_target(acs.transfer_target_type, acs.transfer_target)
        kwargs: dict[str, Any] = {
            "operation_context": operation_context,
            "operation_callback_url": self.callback_url(call_id),
        }
        if context_headers:
            # Custom SIP headers must use the X-MS-Custom- prefix; VoIP headers for ACS/Teams targets.
            if acs.transfer_target_type == "phone":
                kwargs["sip_headers"] = {f"X-MS-Custom-{k}": v for k, v in context_headers.items()}
            else:
                kwargs["voip_headers"] = dict(context_headers)
        if acs.transfer_source_caller_id and acs.transfer_target_type == "phone":
            kwargs["source_caller_id_number"] = PhoneNumberIdentifier(acs.transfer_source_caller_id)
        connection = self._client.get_call_connection(call_connection_id)
        try:
            await connection.transfer_call_to_participant(target, **kwargs)
        except Exception as exc:
            raise classify_exception(exc, Component.ACS) from exc

    async def hang_up(self, call_connection_id: str) -> None:
        try:
            await self._client.get_call_connection(call_connection_id).hang_up(is_for_everyone=True)
        except Exception as exc:
            err = classify_exception(exc, Component.ACS)
            if "404" in str(err) or "not found" in str(err).lower():
                return  # call already gone
            raise err from exc

    async def start_recording(self, call_connection_id: str, call_id: str) -> str:
        try:
            props = await self._client.start_recording(
                call_connection_id=call_connection_id,
                recording_state_callback_url=self.callback_url(call_id),
                recording_content_type=RecordingContent.AUDIO,
                recording_channel_type=RecordingChannel.MIXED,
                recording_format_type=RecordingFormat.WAV,
            )
        except Exception as exc:
            raise classify_exception(exc, Component.ACS) from exc
        return str(props.recording_id)

    async def download_recording(self, content_location: str) -> AsyncIterator[bytes]:
        """Stream a recording from ACS storage.

        SDK 1.6.1 annotates ``download_recording`` as ``AsyncIterable[bytes]`` but actually
        returns the streaming ``AsyncHttpResponse`` (see the SDK's own comment, issue #42835),
        so we iterate ``iter_bytes()`` and always close the response.
        """
        try:
            response: Any = await self._client.download_recording(content_location)
        except Exception as exc:
            raise classify_exception(exc, Component.ACS) from exc
        try:
            if hasattr(response, "iter_bytes"):
                async for chunk in response.iter_bytes():
                    yield chunk
            else:  # future SDK versions that return a real async iterable
                async for chunk in response:
                    yield chunk
        finally:
            close = getattr(response, "close", None)
            if close is not None:
                result = close()
                if hasattr(result, "__await__"):
                    await result

    async def close(self) -> None:
        await self._client.close()
