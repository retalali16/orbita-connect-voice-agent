"""Integration fixtures against real local emulators (``docker compose up -d redis azurite``).

Tests are skipped – not mocked – when an emulator is not reachable, and the skip reason says so.
"""

from __future__ import annotations

import socket
import uuid
from collections.abc import AsyncIterator

import pytest

AZURITE_CONNECTION_STRING = (
    "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
)


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture
async def redis_client() -> AsyncIterator[object]:
    if not _port_open(6379):
        pytest.skip("Redis not running on localhost:6379 (docker compose up -d redis)")
    from app.cache.redis_client import build_redis
    from app.core.config import RedisSettings

    client = build_redis(RedisSettings(url="redis://127.0.0.1:6379/15"))
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


@pytest.fixture
async def blob_store() -> AsyncIterator[object]:
    if not _port_open(10000):
        pytest.skip("Azurite not running on localhost:10000 (docker compose up -d azurite)")
    from pydantic import SecretStr

    from app.core.config import BlobSettings
    from app.storage.blob_client import BlobStore

    suffix = uuid.uuid4().hex[:6]
    settings = BlobSettings(
        connection_string=SecretStr(AZURITE_CONNECTION_STRING),
        container_recordings=f"rec-{suffix}",
        container_transcripts=f"tr-{suffix}",
        container_summaries=f"sum-{suffix}",
        container_events=f"ev-{suffix}",
        container_attachments=f"att-{suffix}",
        container_knowledge=f"kb-{suffix}",
    )
    store = BlobStore(settings)
    await store.ensure_containers()
    yield store
    service = store._service
    for name in store.containers():
        await service.delete_container(name)
    await store.close()


@pytest.fixture
async def database() -> AsyncIterator[object]:
    """SQLite with the production models (Azure SQL dialect is not available locally)."""
    from app.core.config import SqlSettings
    from app.database.connection import Database

    db = Database(SqlSettings(url="sqlite+aiosqlite:///:memory:"))
    await db.create_all()
    yield db
    await db.close()
