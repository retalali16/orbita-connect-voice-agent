"""Async Redis client factory (password or Microsoft Entra ID auth) with retry + health checks."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import redis.asyncio as redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialWithJitterBackoff
from redis.credentials import CredentialProvider
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.core.config import RedisSettings

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential

logger = logging.getLogger(__name__)

REDIS_SCOPE = "https://redis.azure.com/.default"


class EntraIdCredentialProvider(CredentialProvider):
    """Supplies (object_id, access_token) for Azure Cache for Redis Entra ID authentication.

    Tokens are refreshed when within 5 minutes of expiry. redis-py calls this on every new
    connection, so long-lived pooled connections are re-authenticated as they are recycled.
    """

    def __init__(self, credential: AsyncTokenCredential, username: str) -> None:
        self._credential = credential
        self._username = username
        self._token: str | None = None
        self._expires_on = 0

    def get_credentials(self) -> tuple[str, str]:
        if self._token is None:
            raise RuntimeError("Entra ID Redis credentials are only available through the async client")
        return self._username, self._token

    async def get_credentials_async(self) -> tuple[str, str]:
        if self._token is None or self._expires_on - time.time() < 300:
            token = await self._credential.get_token(REDIS_SCOPE)
            self._token, self._expires_on = token.token, token.expires_on
        return self._username, self._token


def build_redis(
    settings: RedisSettings, credential: AsyncTokenCredential | None = None, entra_username: str | None = None
) -> redis.Redis:
    kwargs: dict[str, object] = {
        "decode_responses": True,
        "socket_timeout": settings.socket_timeout_s,
        "socket_connect_timeout": settings.socket_timeout_s * 2,
        "health_check_interval": 15,
        "max_connections": settings.max_connections,
        "retry": Retry(ExponentialWithJitterBackoff(base=0.02, cap=0.5), retries=3),
        "retry_on_error": [RedisConnectionError, RedisTimeoutError],
    }
    if settings.use_entra_id:
        if credential is None or not entra_username:
            raise ValueError("Entra ID Redis auth requires a credential and REDIS principal object id")
        kwargs["credential_provider"] = EntraIdCredentialProvider(credential, entra_username)
    elif settings.password is not None:
        kwargs["password"] = settings.password.get_secret_value()
    return redis.Redis.from_url(settings.url, **kwargs)  # type: ignore[arg-type]
