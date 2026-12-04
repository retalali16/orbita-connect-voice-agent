"""Azure OpenAI client factories (API key or Microsoft Entra ID / Managed Identity)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from openai import AsyncAzureOpenAI

from app.core.exceptions import Component, ConfigurationError

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential
    from pydantic import SecretStr

COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"


def build_azure_openai_client(
    endpoint: str | None,
    api_key: SecretStr | None,
    api_version: str,
    credential: AsyncTokenCredential | None,
    timeout_s: float = 30.0,
) -> AsyncAzureOpenAI:
    if not endpoint:
        raise ConfigurationError("Azure OpenAI endpoint is not configured", component=Component.LLM)
    if api_key is not None:
        return AsyncAzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key.get_secret_value(),
            api_version=api_version,
            timeout=timeout_s,
            max_retries=0,  # retries are owned by our policies (they know what is safe to retry)
        )
    if credential is None:
        raise ConfigurationError("no API key and no Azure credential for Azure OpenAI", component=Component.LLM)
    from azure.identity.aio import get_bearer_token_provider

    return AsyncAzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=get_bearer_token_provider(credential, COGNITIVE_SERVICES_SCOPE),
        api_version=api_version,
        timeout=timeout_s,
        max_retries=0,
    )
