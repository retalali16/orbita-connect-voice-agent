"""Startup validation of the embedding configuration through the real application container."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from app.core.lifecycle import build_container, close_container
from tests.conftest import make_settings
from tests.integration.conftest import _port_open

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("endpoint", "model", "dims", "message"),
    [
        ("https://res.services.ai.azure.com/api/projects/demo", "text-embedding-3-large", 3072, "project"),
        ("https://res.openai.azure.com", "text-embedding-3-small", 3072, "at most 1536"),
        (
            "https://res.openai.azure.com/openai/deployments/other/embeddings?api-version=2024-10-21",
            "text-embedding-3-large",
            3072,
            "names deployment 'other'",
        ),
    ],
)
async def test_invalid_embedding_configuration_fails_readiness_without_calling_azure(
    endpoint: str, model: str, dims: int, message: str
) -> None:
    if not _port_open(6379):
        pytest.skip("Redis not running on localhost:6379 (docker compose up -d redis)")
    settings = make_settings(
        redis__url="redis://127.0.0.1:6379/13",
        openai__embedding_endpoint=endpoint,
        openai__embedding_deployment="kb-embeddings",
        openai__embedding_model=model,
        openai__embedding_dimensions=dims,
        openai__embedding_api_key=SecretStr("not-a-real-key"),
    )
    container = await build_container(settings)
    try:
        assert container.embeddings is None and container.indexer is None
        assert (
            container.verification["embeddings"].startswith("FAILED")
            and message in container.verification["embeddings"]
        )
    finally:
        await close_container(container)
