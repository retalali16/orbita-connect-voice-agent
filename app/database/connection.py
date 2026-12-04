"""Async engine/session factory for Azure SQL (aioodbc) with Managed Identity tokens.

Azure SQL accepts a Microsoft Entra access token through the ODBC pre-connect attribute
``SQL_COPT_SS_ACCESS_TOKEN`` (1256), encoded as a length-prefixed UTF-16-LE byte string. The
token is fetched asynchronously by :class:`SqlTokenCache` and refreshed in the background, so
the synchronous ``do_connect`` hook never performs network I/O on the event loop.
"""

from __future__ import annotations

import asyncio
import logging
import re
import struct
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import SqlSettings
from app.core.exceptions import Component, ConfigurationError

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential

logger = logging.getLogger(__name__)

SQL_COPT_SS_ACCESS_TOKEN = 1256
SQL_SCOPE = "https://database.windows.net/.default"


class SqlTokenCache:
    def __init__(self, credential: AsyncTokenCredential) -> None:
        self._credential = credential
        self._token: str | None = None
        self._expires_on = 0
        self._task: asyncio.Task[None] | None = None

    async def refresh(self) -> None:
        token = await self._credential.get_token(SQL_SCOPE)
        self._token, self._expires_on = token.token, token.expires_on

    async def start(self) -> None:
        await self.refresh()
        self._task = asyncio.create_task(self._loop(), name="sql-token-refresh")

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(max(60.0, self._expires_on - time.time() - 600))
            try:
                await self.refresh()
            except Exception:  # keep the old token; next connect fails loudly if it expires
                logger.exception("sql token refresh failed; retrying in 60s")
                await asyncio.sleep(60)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()

    def token_struct(self) -> bytes:
        if self._token is None:
            raise ConfigurationError("SQL access token not loaded", component=Component.SQL)
        encoded = self._token.encode("utf-16-le")
        return struct.pack(f"<I{len(encoded)}s", len(encoded), encoded)


class Database:
    def __init__(self, settings: SqlSettings, credential: AsyncTokenCredential | None = None) -> None:
        if not settings.url:
            raise ConfigurationError("SQL_URL is not configured", component=Component.SQL)
        self._settings = settings
        is_sqlite = settings.url.startswith("sqlite")
        kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if not is_sqlite:
            kwargs.update(pool_size=settings.pool_size, max_overflow=settings.max_overflow, pool_recycle=1800)
        self.engine: AsyncEngine = create_async_engine(settings.url, **kwargs)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self._tokens: SqlTokenCache | None = None
        if settings.use_managed_identity:
            if credential is None:
                raise ConfigurationError("SQL managed identity requires an Azure credential", component=Component.SQL)
            self._tokens = SqlTokenCache(credential)
            tokens = self._tokens

            @event.listens_for(self.engine.sync_engine, "do_connect")
            def _inject_token(dialect: Any, conn_rec: Any, cargs: Any, cparams: dict[str, Any]) -> None:
                # SQLAlchemy adds Trusted_Connection=Yes when the URL has no username.
                # ODBC Driver 18 rejects that option alongside an Entra access token.
                def _without_trusted_connection(value: str) -> str:
                    value = re.sub(
                        r"(?:^|;)\s*Trusted_Connection\s*=\s*(?:yes|true|sspi)\s*(?=;|$)",
                        "",
                        value,
                        flags=re.IGNORECASE,
                    )
                    return re.sub(r";{2,}", ";", value).strip(";")

                if cargs:
                    cargs[0] = _without_trusted_connection(cargs[0])
                if isinstance(cparams.get("dsn"), str):
                    cparams["dsn"] = _without_trusted_connection(cparams["dsn"])
                attrs = dict(cparams.pop("attrs_before", {}) or {})
                attrs[SQL_COPT_SS_ACCESS_TOKEN] = tokens.token_struct()
                cparams["attrs_before"] = attrs

    async def start(self) -> None:
        if self._tokens is not None:
            await self._tokens.start()

    async def close(self) -> None:
        if self._tokens is not None:
            await self._tokens.stop()
        await self.engine.dispose()

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.sessions() as session:
            yield session

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        async with self.sessions() as session, session.begin():
            yield session

    async def ping(self) -> bool:
        async with asyncio.timeout(self._settings.command_timeout_s), self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True

    async def create_all(self) -> None:
        """Development/test convenience; production schema is managed by Alembic migrations."""
        from app.database.models import Base

        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
