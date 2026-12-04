"""Builds Azure Speech SDK configuration objects (key or Microsoft Entra ID auth)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.config import SpeechSettings
from app.core.exceptions import Component, ConfigurationError

if TYPE_CHECKING:
    import azure.cognitiveservices.speech as speechsdk


def build_speech_config(
    settings: SpeechSettings, managed_identity_client_id: str | None = None
) -> speechsdk.SpeechConfig:
    import azure.cognitiveservices.speech as speechsdk

    if settings.key is not None:
        key = settings.key.get_secret_value()
        if settings.endpoint:
            return speechsdk.SpeechConfig(subscription=key, endpoint=settings.endpoint)
        if settings.region:
            return speechsdk.SpeechConfig(subscription=key, region=settings.region)
        raise ConfigurationError("SPEECH_REGION or SPEECH_ENDPOINT required", component=Component.SPEECH_STT)

    # Microsoft Entra ID: requires a custom-domain endpoint on the Speech resource.
    if not settings.endpoint:
        raise ConfigurationError(
            "Entra ID auth for Speech requires SPEECH_ENDPOINT (custom domain) when SPEECH_KEY is not set",
            component=Component.SPEECH_STT,
        )
    from azure.identity import DefaultAzureCredential

    credential = DefaultAzureCredential(managed_identity_client_id=managed_identity_client_id)
    return speechsdk.SpeechConfig(endpoint=settings.endpoint, token_credential=credential)


def build_ssml(text: str, voice: str, language: str, rate: str) -> str:
    from xml.sax.saxutils import escape

    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{language}">'
        f'<voice name="{escape(voice)}"><lang xml:lang="{language}">'
        f'<prosody rate="{escape(rate)}">{escape(text)}</prosody>'
        "</lang></voice></speak>"
    )
