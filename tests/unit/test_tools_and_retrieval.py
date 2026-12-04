"""Tool registry, ticket tools, embeddings service, indexing and hybrid retrieval (fake SDK clients)."""

from __future__ import annotations

import asyncio
import dataclasses
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.config import SearchSettings
from app.core.exceptions import ConfigurationError
from app.core.security import SecureVault
from app.database.repositories.tickets import CreateResult, TicketView
from app.intelligence.escalation import EscalationPolicy
from app.llm.output_validator import OutputValidator
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.indexing import KnowledgeIndexer, build_index, chunk_text, index_vector_dimensions
from app.retrieval.retriever import KnowledgeRetriever
from app.tools import build_default_registry
from app.tools.context import ToolContext
from app.tools.registry import ToolRegistry
from tests.fixtures.fakes import tool_call

NOW = datetime(2026, 11, 1, tzinfo=UTC)


def ctx(**kw: Any) -> ToolContext:
    async def handoff(reason: str, summary: str) -> dict[str, Any]:
        return {"status": "transfer_initiated", "reason": reason}

    base: dict[str, Any] = dict(
        call_id="call-1",
        customer_id="cust-1",
        language="ar-EG",
        vault=SecureVault(),
        validator=OutputValidator(),
        escalation=EscalationPolicy(),
        retriever=None,
        tickets=None,
        embeddings=None,
        request_handoff=handoff,
    )
    base.update(kw)
    return ToolContext(**base)


async def test_registry_validates_arguments_and_unknown_tools() -> None:
    reg = build_default_registry()
    names = [s["function"]["name"] for s in reg.schemas()]
    assert names == [
        "search_kb",
        "verify_customer",
        "register_customer",
        "match_ticket",
        "create_ticket",
        "resolve_ticket",
        "request_callback",
        "handoff",
    ]
    bad = await reg.execute(tool_call("create_ticket", "1", category="billing"), ctx())
    assert not bad.ok and bad.payload["error"] == "invalid arguments"
    unknown = await reg.execute(tool_call("delete_everything", "2"), ctx())
    assert not unknown.ok


async def test_registry_converts_timeouts_and_failures_into_results() -> None:
    class SlowTickets:
        async def create_idempotent(self, **kw: Any) -> CreateResult:
            await asyncio.sleep(10)
            raise AssertionError

    spec = build_default_registry().get("create_ticket")
    assert spec is not None and spec.side_effect
    # A private registry with a short-timeout *copy*: mutating the shared module-level SPEC
    # leaked a 50 ms timeout into every later test in the same process.
    reg = ToolRegistry()
    reg.register(dataclasses.replace(spec, timeout_s=0.05))
    result = await reg.execute(
        tool_call("create_ticket", "3", category="technical", issue_summary="router keeps rebooting"),
        ctx(tickets=SlowTickets()),
    )
    assert result.status == "timeout" and result.payload["retryable"]


async def test_match_ticket_high_grey_none() -> None:
    reg = build_default_registry()
    open_ticket = TicketView(
        "TCK-1000001", "technical", "Internet connection drops every evening", "open", NOW, NOW, "c0"
    )
    other = TicketView("TCK-1000002", "billing", "Double charge on the October invoice", "resolved", NOW, NOW, "c0")
    c = ctx(known_tickets=[open_ticket, other])
    high = await reg.execute(
        tool_call(
            "match_ticket", "a", category="technical", issue_summary="internet connection drops every evening again"
        ),
        c,
    )
    assert high.payload["match"] == "high" and high.payload["ticket"]["ticket_ref"] == "TCK-1000001"
    assert "TCK1000001" in c.validator.known_ticket_refs  # now speakable
    grey = await reg.execute(
        tool_call("match_ticket", "b", category="technical", issue_summary="connection problem with router"), c
    )
    assert grey.payload["match"] in ("grey", "none")
    none = await reg.execute(
        tool_call("match_ticket", "c", category="delivery", issue_summary="package never arrived at my address"), c
    )
    assert none.payload["match"] == "none"


async def test_create_ticket_dedupes_reworded_issue_in_same_call() -> None:
    class Tickets:
        def __init__(self) -> None:
            self.calls = 0

        async def create_idempotent(self, **kw: Any) -> CreateResult:
            self.calls += 1
            return CreateResult(
                TicketView(f"TCK-200000{self.calls}", kw["category"], kw["summary"], "open", NOW, NOW, kw["call_id"]),
                created=True,
            )

    tickets = Tickets()
    reg = build_default_registry()
    c = ctx(tickets=tickets)
    first = await reg.execute(
        tool_call("create_ticket", "1", category="technical", issue_summary="internet down since yesterday at home"), c
    )
    second = await reg.execute(
        tool_call(
            "create_ticket", "2", category="technical", issue_summary="at home the internet is down since yesterday"
        ),
        c,
    )
    assert first.payload["status"] == "created" and second.payload["status"] == "already_created"
    assert tickets.calls == 1 and c.validator.ticket_created_this_turn


async def test_create_ticket_redacts_pii_before_persisting() -> None:
    captured: dict[str, Any] = {}

    class Tickets:
        async def create_idempotent(self, **kw: Any) -> CreateResult:
            captured.update(kw)
            return CreateResult(TicketView("TCK-3000001", kw["category"], kw["summary"], "open", NOW, NOW, "c"), True)

    await build_default_registry().execute(
        tool_call("create_ticket", "1", category="billing", issue_summary="charged twice on card 4111 1111 1111 1111"),
        ctx(tickets=Tickets()),
    )
    assert "4111" not in captured["summary"] and "[REDACTED_CARD_NUMBER]" in captured["summary"]


# ---------------------------------------------------------------- embeddings


class FakeEmbeddingsApi:
    def __init__(self, dims: int, fail_times: int = 0) -> None:
        self.dims = dims
        self.requests: list[dict[str, Any]] = []
        self.fail_times = fail_times

    async def create(self, **kw: Any) -> Any:
        self.requests.append(kw)
        if self.fail_times:
            self.fail_times -= 1

            class RateLimitError(Exception):
                status_code = 429
                response = SimpleNamespace(headers={"retry-after-ms": "10"}, status_code=429)

            raise RateLimitError()
        data = [SimpleNamespace(index=i, embedding=[float(len(t) % 7)] * self.dims) for i, t in enumerate(kw["input"])]
        return SimpleNamespace(data=list(reversed(data)))


def embedding_service(dims: int = 8, model: str = "text-embedding-3-large", **kw: Any) -> tuple[EmbeddingService, Any]:
    api = FakeEmbeddingsApi(dims, **kw)
    client = SimpleNamespace(embeddings=api)
    return EmbeddingService(client, "https://x.openai.azure.com", "emb-deploy", dims, model, batch_size=3), api


async def test_embeddings_batching_order_dimensions_param_and_cache() -> None:
    svc, api = embedding_service()
    vectors = await svc.embed_documents([f"doc {i}" for i in range(7)])
    assert len(vectors) == 7 and len(api.requests) == 3  # batch size 3
    assert api.requests[0]["dimensions"] == 8 and api.requests[0]["model"] == "emb-deploy"
    await svc.embed_query("what is the refund policy")
    await svc.embed_query("what   is the refund policy")  # whitespace-normalized cache hit
    assert len(api.requests) == 4
    assert svc.model_tag == "text-embedding-3-large:8"


async def test_embeddings_ada_does_not_send_dimensions_and_mismatch_fails_verification() -> None:
    svc, api = embedding_service(model="text-embedding-ada-002")
    await svc.embed_query("x")
    assert "dimensions" not in api.requests[0]
    bad = EmbeddingService(
        SimpleNamespace(embeddings=FakeEmbeddingsApi(1536)), "e", "d", 3072, "text-embedding-3-large"
    )
    with pytest.raises(ConfigurationError, match="1536 dimensions"):
        await bad.verify()


async def test_embeddings_retry_on_rate_limit() -> None:
    svc, api = embedding_service(fail_times=2)
    await svc.embed_documents(["a", "b"])
    assert len(api.requests) == 3


# ---------------------------------------------------------------- indexing + retrieval


class FakeSearch:
    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self.last_query: dict[str, Any] = {}

    async def search(self, **kw: Any) -> Any:
        self.last_query = kw
        flt = kw.get("filter") or ""
        if flt.startswith("document_id eq"):
            doc_id = flt.split("'")[1]
            items = [
                {"id": d["id"], "content_hash": d["content_hash"]}
                for d in self.docs.values()
                if d["document_id"] == doc_id
            ]
        else:
            items = [
                {**d, "@search.score": 0.033 - i * 0.005, "@search.reranker_score": None}
                for i, d in enumerate(self.docs.values())
            ]

        async def gen() -> Any:
            for item in items[: kw.get("top", 1000)]:
                yield item

        return gen()

    async def merge_or_upload_documents(self, documents: list[dict[str, Any]]) -> list[Any]:
        for d in documents:
            self.docs[d["id"]] = d
        return [SimpleNamespace(key=d["id"], succeeded=True) for d in documents]

    async def delete_documents(self, documents: list[dict[str, Any]]) -> list[Any]:
        for d in documents:
            self.docs.pop(d["id"], None)
        return []


def test_index_schema_dimensions_and_semantic() -> None:
    index = build_index("kb", 3072, "kb-semantic")
    assert index_vector_dimensions(index) == 3072
    assert index.semantic_search is not None and index.vector_search.profiles[0].name == "kb-vector-profile"


def test_chunking_overlap_and_long_paragraphs() -> None:
    text = "\n\n".join([f"Paragraph {i}. " + "sentence. " * 40 for i in range(5)])
    chunks = chunk_text(text, chunk_chars=500, overlap_chars=50)
    assert all(len(c) <= 600 for c in chunks) and len(chunks) >= 5


async def test_incremental_ingestion_skips_unchanged_chunks() -> None:
    svc, api = embedding_service()
    search = FakeSearch()
    indexer = KnowledgeIndexer(search, svc, chunk_chars=200, overlap_chars=0)
    text = "\n\n".join(f"Policy section {i}: refunds are processed within {i + 3} days." for i in range(4))
    first = await indexer.ingest("refund-policy", "Refunds", text, "en", "blob://kb/refund")
    assert first.embedded == first.chunks and first.unchanged == 0
    second = await indexer.ingest("refund-policy", "Refunds", text, "en", "blob://kb/refund")
    assert second.embedded == 0 and second.unchanged == first.chunks
    shorter = await indexer.ingest("refund-policy", "Refunds", text.split("\n\n")[0], "en", "blob://kb/refund")
    assert shorter.deleted == first.chunks - 1
    assert all(d["embedding_model"] == svc.model_tag for d in search.docs.values())


async def test_hybrid_retrieval_confidence_and_keyword_fallback() -> None:
    svc, _ = embedding_service()
    search = FakeSearch()
    await KnowledgeIndexer(search, svc, 300, 0).ingest("p1", "Refunds", "Refunds take 5 days.", "en", "s")
    settings = SearchSettings(min_hybrid_score=0.02)
    result = await KnowledgeRetriever(search, svc, settings).retrieve("how long do refunds take")
    assert result.confident and result.mode == "hybrid" and result.passages[0].title == "Refunds"
    assert search.last_query["vector_queries"][0].fields == "content_vector"
    assert search.last_query["filter"] == f"embedding_model eq '{svc.model_tag}'"

    broken, _ = embedding_service(fail_times=10)
    degraded = await KnowledgeRetriever(search, broken, settings).retrieve("refunds")
    assert degraded.degraded and degraded.mode == "keyword" and "vector_queries" not in search.last_query
