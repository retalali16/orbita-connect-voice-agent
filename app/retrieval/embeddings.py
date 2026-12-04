"""Embedding generation through an Azure OpenAI / Azure AI Foundry embedding deployment.

Azure AI Speech does not provide text embeddings; the embedding model must be a *deployment*
of an embedding model on an Azure OpenAI-compatible endpoint (an Azure OpenAI resource, or the
Azure OpenAI endpoint of an Azure AI Foundry resource). Supported models:

=========================  ===============  ===================================
model                      native dims      ``dimensions`` request parameter
=========================  ===============  ===================================
text-embedding-3-large     3072             accepted (1..3072, Matryoshka)
text-embedding-3-small     1536             accepted (1..1536, Matryoshka)
text-embedding-ada-002     1536             not accepted (fixed 1536)
=========================  ===============  ===================================

Everything comes from configuration (never from the model name):

    AZURE_OPENAI_EMBEDDING_ENDPOINT     resource endpoint, or the deployment "Target URI"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT   deployment name chosen in Foundry (may differ from model)
    AZURE_OPENAI_EMBEDDING_API_VERSION  defaults to AZURE_OPENAI_API_VERSION
    AZURE_OPENAI_EMBEDDING_MODEL        underlying model (controls the ``dimensions`` parameter)
    AZURE_OPENAI_EMBEDDING_DIMENSIONS   vector size; must equal the search index field size

:func:`resolve_embedding_config` validates the combination before any client is built;
:meth:`EmbeddingService.verify` then probes the live deployment and fails readiness if the
returned vector size differs from the configured dimensions. One service instance (same
deployment, same dimensions) is used for both document indexing and query embedding, and every
indexed chunk is tagged with :attr:`EmbeddingService.model_tag` so queries never mix vectors
from different models.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
from redis.exceptions import RedisError

from app.core.exceptions import AppError, Component, ConfigurationError, PermanentError
from app.core.resilience import CircuitBreaker, RetryPolicy, retry_async

logger = logging.getLogger(__name__)

# Models that accept the `dimensions` request parameter (Matryoshka-trained).
_SHORTENABLE = re.compile(r"^text-embedding-3-(small|large)")
_MAX_INPUT_CHARS = 24000  # ~8k tokens, the input limit of OpenAI embedding models
NATIVE_DIMENSIONS = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-ada-002": 1536,
}
_TARGET_URI = re.compile(r"/openai/deployments/(?P<deployment>[^/]+)/embeddings/?$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class EmbeddingInfo:
    deployment: str
    model: str | None
    dimensions: int
    endpoint: str


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Validated, normalized embedding configuration."""

    endpoint: str  # resource base URL passed to AsyncAzureOpenAI(azure_endpoint=...)
    deployment: str
    api_version: str
    model: str | None
    dimensions: int
    notes: tuple[str, ...] = ()


def resolve_embedding_config(
    endpoint: str | None,
    deployment: str | None,
    api_version: str | None,
    model: str | None,
    dimensions: int | None,
) -> EmbeddingConfig:
    """Validate embedding settings; raises :class:`ConfigurationError` with the variable to fix.

    Accepts either the resource endpoint or the full Target URI shown on the Foundry deployment
    page (``https://<res>.openai.azure.com/openai/deployments/<name>/embeddings?api-version=...``).
    A Target URI is reduced to its base and cross-checked against the configured deployment and
    API version so a copy/paste mix-up is caught at startup, not on the first caller's question.
    """
    c = Component.EMBEDDINGS
    if not endpoint:
        raise ConfigurationError("AZURE_OPENAI_EMBEDDING_ENDPOINT (or AZURE_OPENAI_ENDPOINT) is not set", component=c)
    if not deployment:
        raise ConfigurationError("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not set", component=c)
    if not dimensions:
        raise ConfigurationError("AZURE_OPENAI_EMBEDDING_DIMENSIONS is not set", component=c)
    notes: list[str] = []
    parts = urlsplit(endpoint.strip())
    if parts.scheme != "https" or not parts.netloc:
        raise ConfigurationError(f"embedding endpoint must be an https URL, got '{parts.scheme}://...'", component=c)
    if "/api/projects/" in parts.path:
        raise ConfigurationError(
            "AZURE_OPENAI_EMBEDDING_ENDPOINT is an Azure AI Foundry *project* endpoint; use the resource's "
            "Azure OpenAI endpoint (https://<resource>.openai.azure.com) or the deployment Target URI",
            component=c,
        )
    base = f"https://{parts.netloc}"
    match = _TARGET_URI.search(parts.path)
    if match:
        uri_deployment = match.group("deployment")
        if uri_deployment != deployment:
            raise ConfigurationError(
                f"Target URI names deployment '{uri_deployment}' but AZURE_OPENAI_EMBEDDING_DEPLOYMENT='{deployment}'",
                component=c,
            )
        uri_version = parse_qs(parts.query).get("api-version", [None])[0]
        if uri_version and api_version and uri_version != api_version:
            notes.append(f"api-version {uri_version} from the Target URI overrides {api_version}")
        api_version = uri_version or api_version
        notes.append("endpoint given as deployment Target URI; using its resource base URL")
    elif parts.path not in ("", "/"):
        raise ConfigurationError(
            f"unexpected path '{parts.path}' in the embedding endpoint; give the resource URL or the Target URI",
            component=c,
        )
    if not api_version:
        raise ConfigurationError(
            "AZURE_OPENAI_EMBEDDING_API_VERSION (or AZURE_OPENAI_API_VERSION) is not set", component=c
        )
    if model:
        native = NATIVE_DIMENSIONS.get(model)
        if native is None:
            notes.append(f"model '{model}' is not in the known list; dimensions are verified by the live probe only")
        elif _SHORTENABLE.match(model):
            if dimensions > native:
                raise ConfigurationError(
                    f"{model} produces at most {native} dimensions; AZURE_OPENAI_EMBEDDING_DIMENSIONS={dimensions}",
                    component=c,
                )
        elif dimensions != native:
            raise ConfigurationError(
                f"{model} always returns {native} dimensions; AZURE_OPENAI_EMBEDDING_DIMENSIONS={dimensions}",
                component=c,
            )
    else:
        notes.append("AZURE_OPENAI_EMBEDDING_MODEL not set: the `dimensions` parameter is not sent")
    if deployment in NATIVE_DIMENSIONS and model and deployment != model:
        notes.append(f"deployment is named after model '{deployment}' but AZURE_OPENAI_EMBEDDING_MODEL='{model}'")
    return EmbeddingConfig(base, deployment, api_version, model, dimensions, tuple(notes))


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()[:_MAX_INPUT_CHARS]


class EmbeddingService:
    def __init__(
        self,
        client: Any,  # openai.AsyncAzureOpenAI
        endpoint: str,
        deployment: str,
        dimensions: int,
        model: str | None = None,
        batch_size: int = 16,
        redis: Any | None = None,
        cache_ttl_s: int = 86400,
        lru_size: int = 2048,
        request_timeout_s: float = 10.0,
        query_timeout_s: float = 1.5,
        max_attempts: int = 4,
    ) -> None:
        self._client = client
        self.info = EmbeddingInfo(deployment=deployment, model=model, dimensions=dimensions, endpoint=endpoint)
        self._batch = batch_size
        self._redis = redis
        self._cache_ttl = cache_ttl_s
        self._lru: OrderedDict[str, list[float]] = OrderedDict()
        self._lru_size = lru_size
        self._send_dimensions = bool(model and _SHORTENABLE.match(model))
        self._policy = RetryPolicy(
            max_attempts=max_attempts, base_delay_s=0.5, max_delay_s=8.0, attempt_timeout_s=request_timeout_s
        )
        self._query_policy = RetryPolicy(
            max_attempts=2, base_delay_s=0.1, max_delay_s=0.3, attempt_timeout_s=query_timeout_s
        )
        self._probe_policy = RetryPolicy(
            max_attempts=2, base_delay_s=0.5, max_delay_s=2.0, attempt_timeout_s=max(request_timeout_s, 5.0)
        )
        self._breaker = CircuitBreaker(Component.EMBEDDINGS, failure_threshold=5, reset_timeout_s=30)

    @property
    def model_tag(self) -> str:
        """Identifier stored on every indexed chunk; queries filter on it to avoid mixing models."""
        return f"{self.info.model or self.info.deployment}:{self.info.dimensions}"

    async def _request(self, inputs: list[str], policy: RetryPolicy) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self.info.deployment, "input": inputs}
        if self._send_dimensions:
            kwargs["dimensions"] = self.info.dimensions

        async def op() -> list[list[float]]:
            response = await self._client.embeddings.create(**kwargs)
            data = sorted(response.data, key=lambda d: d.index)
            return [list(d.embedding) for d in data]

        vectors: list[list[float]] = await retry_async(
            op, component=Component.EMBEDDINGS, policy=policy, breaker=self._breaker, op_name="embeddings"
        )
        if len(vectors) != len(inputs):
            raise PermanentError(
                f"embedding deployment returned {len(vectors)} vectors for {len(inputs)} inputs",
                component=Component.EMBEDDINGS,
            )
        for v in vectors:
            if len(v) != self.info.dimensions:
                raise ConfigurationError(
                    f"embedding deployment '{self.info.deployment}' returned {len(v)} dimensions, "
                    f"configured AZURE_OPENAI_EMBEDDING_DIMENSIONS={self.info.dimensions}",
                    component=Component.EMBEDDINGS,
                )
        return vectors

    async def verify(self) -> EmbeddingInfo:
        """Probe the live deployment; raises ConfigurationError with an actionable message.

        Distinguishes: dimension mismatch, deployment not found (wrong name / wrong resource),
        authentication / RBAC failure, and transient unavailability.
        """
        try:
            await self._request(["dimension probe"], self._probe_policy)
        except ConfigurationError as exc:
            if "dimensions" in str(exc):
                raise
            raise ConfigurationError(
                f"embedding deployment '{self.info.deployment}' at {self.info.endpoint}: authentication or "
                "authorization failed (API key, or 'Cognitive Services OpenAI User' role for the managed identity)",
                component=Component.EMBEDDINGS,
            ) from exc
        except AppError as exc:
            cause = exc.__cause__
            status = getattr(cause, "status_code", None)
            if status == 404 or "NotFound" in type(cause).__name__:
                raise ConfigurationError(
                    f"embedding deployment '{self.info.deployment}' was not found at {self.info.endpoint} "
                    "(check AZURE_OPENAI_EMBEDDING_DEPLOYMENT is the deployment name, not the model name, and "
                    "that the endpoint is the resource hosting it)",
                    component=Component.EMBEDDINGS,
                ) from exc
            raise
        return self.info

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Batch embedding for ingestion (bounded batch size, retries with Retry-After)."""
        cleaned = [_clean(t) for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(cleaned), self._batch):
            out.extend(await self._request(cleaned[i : i + self._batch], self._policy))
        return out

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"emb:{self.model_tag}:{digest}"

    async def embed_query(self, text: str) -> list[float]:
        """Query embedding with LRU + Redis caching (frequent questions repeat across calls)."""
        cleaned = _clean(text)
        key = self._cache_key(cleaned)
        cached = self._lru.get(key)
        if cached is not None:
            self._lru.move_to_end(key)
            return cached
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
            except (RedisError, OSError) as exc:
                logger.warning("embedding cache read failed", extra={"error": type(exc).__name__})
                raw = None
            if raw:
                vector = np.frombuffer(base64.b64decode(raw), dtype=np.float32).tolist()
                if len(vector) == self.info.dimensions:
                    self._remember(key, vector)
                    return vector
        vector = (await self._request([cleaned], self._query_policy))[0]
        self._remember(key, vector)
        if self._redis is not None:
            encoded = base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode()
            task = asyncio.create_task(self._redis.set(key, encoded, ex=self._cache_ttl))
            task.add_done_callback(_log_task_error)
        return vector

    def _remember(self, key: str, vector: list[float]) -> None:
        self._lru[key] = vector
        self._lru.move_to_end(key)
        while len(self._lru) > self._lru_size:
            self._lru.popitem(last=False)


def _log_task_error(task: asyncio.Task[Any]) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("embedding cache write failed", extra={"error": repr(task.exception())})
