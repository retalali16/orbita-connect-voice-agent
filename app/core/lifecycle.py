"""Application container: builds, verifies and tears down every dependency.

Each integration is created only when its configuration is present; otherwise it is ``None``
and ``container.missing`` explains which environment variables are needed. Readiness fails
when a dependency required for live calls is missing or unhealthy, so a misconfigured replica
never receives traffic.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core.config import Environment, Settings
from app.core.exceptions import AppError, ConfigurationError
from app.core.telemetry import configure_telemetry
from app.orchestrator.engine import SessionDeps
from app.orchestrator.session_manager import SessionManager
from app.telephony.call_transfer import TransferCoordinator, TransferWaiters
from app.tools import build_default_registry

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential

    from app.cache.session_store import SessionStore
    from app.database.connection import Database
    from app.events.service_bus import PostCallDispatcher
    from app.retrieval.embeddings import EmbeddingService
    from app.retrieval.indexing import KnowledgeIndexer
    from app.retrieval.retriever import KnowledgeRetriever
    from app.storage.blob_client import BlobStore
    from app.storage.storage_service import BackgroundBlobWriter, CallArtifactStorage
    from app.telephony.call_automation import AcsCallAutomation

logger = logging.getLogger(__name__)

REQUIRED_FOR_CALLS = ("redis", "acs", "speech", "llm")


@dataclass
class Container:
    settings: Settings
    credential: AsyncTokenCredential | None = None
    redis: Any = None
    store: SessionStore | None = None
    db: Database | None = None
    blob: BlobStore | None = None
    artifacts: CallArtifactStorage | None = None
    writer: BackgroundBlobWriter | None = None
    acs: AcsCallAutomation | None = None
    embeddings: EmbeddingService | None = None
    indexer: KnowledgeIndexer | None = None
    retriever: KnowledgeRetriever | None = None
    dispatcher: PostCallDispatcher | None = None
    sessions: SessionManager | None = None
    closers: list[Any] = field(default_factory=list)
    background: list[asyncio.Task[Any]] = field(default_factory=list)
    missing: dict[str, list[str]] = field(default_factory=dict)
    verification: dict[str, str] = field(default_factory=dict)

    def capability_ready(self, name: str) -> bool:
        return not self.missing.get(name)


def _needs_credential(s: Settings) -> bool:
    return any(
        (
            s.acs.connection_string is None and s.acs.endpoint,
            s.speech.key is None and s.speech.endpoint,
            s.openai.api_key is None and s.openai.endpoint,
            s.search.api_key is None and s.search.endpoint,
            s.blob.connection_string is None and s.blob.account_url,
            s.sql.use_managed_identity,
            s.redis.use_entra_id,
            s.messaging.eventgrid_topic_key is None and s.messaging.eventgrid_topic_endpoint,
            s.messaging.servicebus_connection_string is None and s.messaging.servicebus_namespace,
        )
    )


async def build_container(settings: Settings) -> Container:
    c = Container(settings=settings)
    for capability in (
        "acs",
        "transfer",
        "speech",
        "llm",
        "embeddings",
        "search",
        "sql",
        "blob",
        "eventgrid",
        "servicebus",
    ):
        c.missing[capability] = settings.missing_for(capability)
    configure_telemetry(
        settings.applicationinsights_connection_string.get_secret_value()
        if settings.applicationinsights_connection_string
        else None,
        settings.service_name,
    )
    if _needs_credential(settings):
        from azure.identity.aio import DefaultAzureCredential

        c.credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
        c.closers.append(c.credential.close)

    # --- Redis (shared session state)
    from app.cache.redis_client import build_redis
    from app.cache.session_store import SessionStore

    c.redis = build_redis(settings.redis, c.credential, settings.redis.entra_principal_id)
    c.store = SessionStore(c.redis, settings.redis.session_ttl_s, settings.redis.memory_ttl_s)
    c.closers.append(c.redis.aclose)
    c.missing["redis"] = []

    # --- Azure SQL
    tickets = calls = customers = None
    if not c.missing["sql"]:
        from app.database.connection import Database
        from app.database.repositories.calls import CallRepository, CustomerRepository
        from app.database.repositories.tickets import TicketRepository

        c.db = Database(settings.sql, c.credential)
        await c.db.start()
        if (
            settings.environment in (Environment.DEVELOPMENT, Environment.TESTING)
            and settings.sql.url
            and settings.sql.url.startswith("sqlite")
        ):
            await c.db.create_all()
        c.closers.append(c.db.close)
        tickets, calls, customers = TicketRepository(c.db), CallRepository(c.db), CustomerRepository(c.db)

    # --- Blob Storage
    if not c.missing["blob"]:
        from app.storage.blob_client import BlobStore
        from app.storage.storage_service import BackgroundBlobWriter, CallArtifactStorage

        c.blob = BlobStore(settings.blob, c.credential)
        c.artifacts = CallArtifactStorage(c.blob)
        c.writer = BackgroundBlobWriter(settings.blob.writer_queue_size, settings.blob.writer_concurrency)
        c.writer.start()
        c.closers.append(c.blob.close)
        try:
            await c.blob.ensure_containers()
        except AppError as exc:
            c.verification["blob"] = f"container check failed: {exc}"

    # --- Azure OpenAI chat
    llm = None
    if not c.missing["llm"]:
        from app.core.exceptions import Component
        from app.core.resilience import CircuitBreaker
        from app.llm.client import build_azure_openai_client
        from app.llm.streaming import AzureChatStreamer

        o = settings.openai
        chat_client = build_azure_openai_client(o.endpoint, o.api_key, o.api_version, c.credential)
        c.closers.append(chat_client.close)
        llm = AzureChatStreamer(
            chat_client,
            str(o.chat_deployment),
            o.temperature,
            o.max_output_tokens,
            o.first_token_timeout_s,
            o.stream_idle_timeout_s,
            o.max_retries_before_first_token,
            CircuitBreaker(Component.LLM),
        )

    # --- Embeddings + Azure AI Search
    retriever = None
    if not c.missing["embeddings"]:
        from app.retrieval.embeddings import resolve_embedding_config

        try:
            c.embeddings = _build_embeddings(settings, c, resolve_embedding_config)
        except ConfigurationError as exc:
            c.verification["embeddings"] = f"FAILED: {exc}"
            logger.error("embedding configuration invalid", extra={"error": str(exc)})
    if not c.missing["search"]:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents.aio import SearchClient
        from azure.search.documents.indexes.aio import SearchIndexClient

        from app.retrieval.indexing import KnowledgeIndexer, ensure_index
        from app.retrieval.retriever import KnowledgeRetriever

        sset = settings.search
        cred: Any = AzureKeyCredential(sset.api_key.get_secret_value()) if sset.api_key else c.credential
        if cred is None:
            raise ConfigurationError("SEARCH_API_KEY or managed identity required")
        search_client = SearchClient(str(sset.endpoint), sset.index_name, cred)
        index_client = SearchIndexClient(str(sset.endpoint), cred)
        c.closers.extend([search_client.close, index_client.close])
        retriever = KnowledgeRetriever(search_client, c.embeddings, sset)
        c.retriever = retriever
        if c.embeddings is not None:
            c.indexer = KnowledgeIndexer(search_client, c.embeddings, sset.chunk_chars, sset.chunk_overlap_chars)
            try:
                info = await c.embeddings.verify()
                report = await ensure_index(index_client, sset, info.dimensions)
                c.verification["embeddings"] = (
                    f"ok: deployment={info.deployment} model={info.model} "
                    f"dimensions={info.dimensions} (probed) index={sset.index_name}"
                )
                c.verification["search_index"] = report.summary()
                if report.analyzer_problems:
                    c.verification["analyzers"] = "FAILED: " + "; ".join(report.analyzer_problems)
                else:
                    c.verification["analyzers"] = "ok: " + ", ".join(report.analyzers_verified)
            except AppError as exc:
                c.verification["embeddings"] = f"FAILED: {exc}"
                logger.error("embedding/index verification failed", extra={"error": str(exc)})
        c.verification["semantic_ranker"] = (
            "configured, not yet observed in a response" if sset.semantic_configuration else "not configured"
        )

    # --- ACS
    if not c.missing["acs"]:
        from app.telephony.call_automation import AcsCallAutomation

        try:
            c.acs = AcsCallAutomation(settings, c.credential)
            c.closers.append(c.acs.close)
        except ConfigurationError as exc:
            c.missing["acs"] = [str(exc)]

    # --- Post-call messaging
    eg = sb = None
    if not c.missing["eventgrid"]:
        from app.events.event_grid import EventGridPublisher

        eg = EventGridPublisher(settings.messaging, c.credential)
        c.closers.append(eg.close)
    if not c.missing["servicebus"]:
        from app.events.service_bus import ServiceBusPublisher

        sb = ServiceBusPublisher(settings.messaging, c.credential)
        c.closers.append(sb.close)
    from app.events.service_bus import PostCallDispatcher

    c.dispatcher = PostCallDispatcher(eg, sb, c.store) if (eg or sb) else None

    # --- Speech engine factories
    stt_factory, tts_factory = _speech_factories(settings, c)

    waiters = TransferWaiters()
    deps = SessionDeps(
        settings=settings,
        store=c.store,
        stt_factory=stt_factory,
        tts_factory=tts_factory,
        llm=llm,
        tools=build_default_registry(),
        transfer=TransferCoordinator(c.acs, waiters, settings.acs.transfer_timeout_s),
        retriever=retriever,
        embeddings=c.embeddings,
        tickets=tickets,
        calls=calls,
        customers=customers,
        artifacts=c.artifacts,
        blob_writer=c.writer,
        dispatcher=c.dispatcher,
        acs=c.acs,
        replica=socket.gethostname(),
    )
    c.sessions = SessionManager(deps, waiters, settings.max_concurrent_calls_per_replica)
    c.background.append(asyncio.create_task(c.sessions.listen(c.redis), name="session-commands"))
    if c.dispatcher is not None:
        c.background.append(asyncio.create_task(c.dispatcher.run_reconciler(), name="outbox-reconciler"))
    if not c.missing["speech"]:
        c.background.append(asyncio.create_task(_cache_greetings(settings, deps), name="greeting-cache"))
    return c


def _build_embeddings(settings: Settings, c: Container, resolve: Any) -> EmbeddingService:
    from app.llm.client import build_azure_openai_client
    from app.retrieval.embeddings import EmbeddingService

    o = settings.openai
    cfg = resolve(
        o.embedding_endpoint or o.endpoint,
        o.embedding_deployment,
        o.embedding_api_version or o.api_version,
        o.embedding_model,
        o.embedding_dimensions,
    )
    for note in cfg.notes:
        logger.warning("embedding configuration note", extra={"note": note})
    client = build_azure_openai_client(
        cfg.endpoint, o.embedding_api_key or o.api_key, cfg.api_version, c.credential, timeout_s=o.embedding_timeout_s
    )
    c.closers.append(client.close)
    return EmbeddingService(
        client,
        cfg.endpoint,
        cfg.deployment,
        cfg.dimensions,
        cfg.model,
        o.embedding_batch_size,
        c.redis,
        o.embedding_query_cache_ttl_s,
        request_timeout_s=o.embedding_timeout_s,
        query_timeout_s=o.embedding_query_timeout_s,
        max_attempts=o.embedding_max_attempts,
    )


def _speech_factories(settings: Settings, c: Container) -> tuple[Any, Any]:
    if c.missing["speech"]:

        def unavailable() -> Any:
            raise ConfigurationError("Azure Speech is not configured: " + ", ".join(c.missing["speech"]))

        return unavailable, unavailable
    from app.speech.stt import AzureSttEngine
    from app.speech.tts import AzureTtsEngine

    a, mi = settings.audio, settings.managed_identity_client_id
    stt = lambda: AzureSttEngine(settings.speech, a.sample_rate, a.frame_ms, mi)  # noqa: E731
    if settings.speech.tts_provider == "elevenlabs":
        el = settings.elevenlabs
        if el.api_key is not None and el.voice_id:
            from app.speech.tts_elevenlabs import ElevenLabsTtsEngine, FallbackTtsEngine

            logger.info("tts provider: elevenlabs", extra={"voice_id": el.voice_id, "model": el.model_id})

            def elevenlabs_with_fallback() -> Any:
                # Azure speaks any sentence ElevenLabs refuses or cannot deliver: no silent calls.
                return FallbackTtsEngine(
                    ElevenLabsTtsEngine(el, a.sample_rate),
                    lambda: AzureTtsEngine(settings.speech, a.sample_rate, mi),
                    name="elevenlabs",
                )

            return stt, elevenlabs_with_fallback
        logger.warning(
            "SPEECH_TTS_PROVIDER=elevenlabs but ELEVENLABS_API_KEY / ELEVENLABS_VOICE_ID missing; using Azure"
        )
    return stt, lambda: AzureTtsEngine(settings.speech, a.sample_rate, mi)


async def _cache_greetings(settings: Settings, deps: SessionDeps) -> None:
    """Pre-synthesize greetings so a new call hears audio within one frame of connecting."""
    for lang, text, locale in (("ar", settings.greeting_ar, "ar-EG"), ("en", settings.greeting_en, "en-US")):
        tts = deps.tts_factory()
        try:
            chunks = [chunk async for chunk in tts.synthesize(text, locale)]
            deps.greeting_audio[lang] = b"".join(chunks)
            logger.info("greeting cached", extra={"language": lang, "bytes": len(deps.greeting_audio[lang])})
        except AppError as exc:
            logger.warning("greeting pre-synthesis failed; will synthesize per call", extra={"error": str(exc)})
        finally:
            await tts.close()


async def close_container(c: Container) -> None:
    if c.sessions is not None:
        await c.sessions.drain(timeout_s=25.0)
    for task in c.background:
        task.cancel()
    await asyncio.gather(*c.background, return_exceptions=True)
    if c.writer is not None:
        await c.writer.drain(timeout_s=20.0)
    for closer in reversed(c.closers):
        try:
            result = closer()
            if asyncio.iscoroutine(result):
                await result
        except Exception as exc:  # noqa: BLE001 - close every client even if one fails
            logger.warning("close failed", extra={"error": repr(exc)})
