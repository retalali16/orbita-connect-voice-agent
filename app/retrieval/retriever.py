"""Hybrid retrieval (BM25 + vector, fused by Azure AI Search RRF, optionally semantic-reranked).

One request per question; Azure AI Search does the fusion - no second, custom fusion here::

    caller question
      |-- normalize_for_search() --> BM25 over title/section/content/content_ar/content_en/policy_ids
      |-- strip_diacritics() -> embed_query() (cached) --> vector query, k nearest neighbours (SEARCH_KNN)
      '-- strip_diacritics() ----> semantic_query (semantic ranker input, when enabled)
    Azure AI Search: RRF(BM25, vector) -> top SEARCH_CANDIDATES -> semantic reranker (top 50)
      -> confidence gate -> source check -> final SEARCH_TOP_K passages (3-5) -> search_kb -> LLM

Modes (``RetrievalMode``) exist so the evaluation harness can compare BM25-only, vector-only,
hybrid RRF and hybrid + semantic reranking against the same index with the same code path.

Semantic ranker status is *observed*, not assumed: it counts as applied only when the response
carries ``@search.reranker_score`` values. Requests use ``semantic_error_mode="partial"`` so a
reranker timeout/overload returns base (RRF) results instead of failing the caller's question;
if the service rejects semantic queries (tier without semantic ranker, missing configuration)
the retriever disables them for this process, records why, and retries once without them.

Confidence: semantic reranker score (0-4) vs ``SEARCH_MIN_RERANKER_SCORE`` when reranked; RRF
score vs ``SEARCH_MIN_HYBRID_SCORE`` for hybrid; vector similarity vs
``SEARCH_MIN_VECTOR_SCORE`` for vector-only; BM25 > 1.0 for keyword-only. Below threshold the
result is ``confident = False`` and search_kb reports that nothing reliable was found.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from azure.core.exceptions import HttpResponseError
from azure.search.documents.models import VectorizedQuery

from app.core.config import SearchSettings
from app.core.exceptions import AppError, Component, classify_exception
from app.core.resilience import CircuitBreaker
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.indexing import DEFAULT_POLICY_ID, TEXT_SEARCH_FIELDS, VECTOR_FIELD
from app.retrieval.text_normalization import normalize_for_search, strip_diacritics

logger = logging.getLogger(__name__)

_SELECT = [
    "id",
    "document_id",
    "chunk_index",
    "title",
    "section",
    "content",
    "source",
    "language",
    "policy_ids",
    "version",
]


class RetrievalMode(StrEnum):
    KEYWORD = "keyword"  # BM25 only
    VECTOR = "vector"  # vector only
    HYBRID = "hybrid"  # BM25 + vector, RRF
    HYBRID_SEMANTIC = "hybrid_semantic"  # RRF + semantic reranker


@dataclass(frozen=True, slots=True)
class Passage:
    id: str
    document_id: str
    title: str
    content: str
    source: str
    score: float
    reranker_score: float | None
    section: str = ""
    language: str = ""
    chunk_index: int = 0
    policy_ids: tuple[str, ...] = ()
    version: str = ""

    @property
    def reference(self) -> str:
        """Traceable citation: document, chunk and section."""
        where = f"#{self.chunk_index}"
        return f"{self.document_id}{where}" + (f" ({self.section})" if self.section else "")


@dataclass
class RetrievalResult:
    passages: list[Passage] = field(default_factory=list)
    confident: bool = False
    top_score: float = 0.0
    degraded: bool = False
    mode: str = "hybrid"
    candidates: int = 0
    semantic_requested: bool = False
    semantic_applied: bool = False
    dropped_unidentifiable: int = 0
    conflicts: list[str] = field(default_factory=list)


@dataclass
class SemanticStatus:
    requested: int = 0
    applied: int = 0  # responses that carried reranker scores
    unavailable_reason: str | None = None

    def describe(self) -> str:
        if self.unavailable_reason:
            return f"unavailable: {self.unavailable_reason}"
        if not self.requested:
            return "configured, not yet observed in a response"
        return f"applied in {self.applied}/{self.requested} responses (reranker scores present)"


class KnowledgeRetriever:
    def __init__(self, search_client: Any, embeddings: EmbeddingService | None, settings: SearchSettings) -> None:
        self._search = search_client
        self._embeddings = embeddings
        self._s = settings
        self._breaker = CircuitBreaker(Component.SEARCH, failure_threshold=5, reset_timeout_s=20)
        self.semantic = SemanticStatus()

    @property
    def semantic_enabled(self) -> bool:
        return bool(self._s.semantic_configuration) and self.semantic.unavailable_reason is None

    def default_mode(self) -> RetrievalMode:
        return RetrievalMode.HYBRID_SEMANTIC if self.semantic_enabled else RetrievalMode.HYBRID

    async def retrieve(
        self,
        query: str,
        language: str | None = None,
        top: int | None = None,
        mode: RetrievalMode | None = None,
        filter_expression: str | None = None,
    ) -> RetrievalResult:
        """``filter_expression``: optional OData filter ANDed with the embedding-model filter
        (e.g. ``document_id eq 'x'``; used by the evaluation harness)."""
        top = top or self._s.top_k
        mode = mode or self.default_mode()
        vector: list[float] | None = None
        degraded = False
        if mode is not RetrievalMode.KEYWORD:
            if self._embeddings is not None:
                try:
                    vector = await self._embeddings.embed_query(strip_diacritics(query))
                except AppError as exc:
                    logger.warning("query embedding failed; keyword-only search", extra={"error": str(exc)})
                    degraded = True
            else:
                degraded = True
        if mode is RetrievalMode.VECTOR and vector is None:
            return RetrievalResult(degraded=True, mode="vector")
        effective = RetrievalMode.KEYWORD if (degraded or mode is RetrievalMode.KEYWORD) else mode

        kwargs = self._request(query, effective, vector, filter_expression)
        semantic = "query_type" in kwargs
        docs = await self._execute(kwargs, semantic)
        if semantic and docs is None:  # semantic rejected by the service: retry without it
            effective = RetrievalMode.HYBRID if vector is not None else RetrievalMode.KEYWORD
            kwargs = self._request(query, effective, vector, filter_expression)
            semantic = False
            docs = await self._execute(kwargs, False)
        passages = [self._passage(d) for d in docs or []]
        semantic_applied = semantic and any(p.reranker_score is not None for p in passages)
        if semantic:
            self.semantic.requested += 1
            self.semantic.applied += int(semantic_applied)

        mode_name = "keyword" if effective is RetrievalMode.KEYWORD else effective.value
        if semantic and not semantic_applied:
            mode_name = RetrievalMode.HYBRID.value  # reranker skipped (partial response): base RRF results
        result = RetrievalResult(
            degraded=degraded,
            mode=mode_name,
            candidates=len(passages),
            semantic_requested=semantic,
            semantic_applied=semantic_applied,
        )
        if not passages:
            return result
        identifiable = [p for p in passages if p.document_id and (p.title or p.source)]
        result.dropped_unidentifiable = len(passages) - len(identifiable)
        if not identifiable:
            return result
        passages = identifiable

        if semantic_applied:
            passages.sort(key=lambda p: p.reranker_score or 0.0, reverse=True)
            result.top_score = passages[0].reranker_score or 0.0
            result.confident = result.top_score >= self._s.min_reranker_score
            passages = [
                p for p in passages if (p.reranker_score or 0.0) >= self._s.min_reranker_score * 0.75
            ] or passages[:1]
        else:
            result.top_score = passages[0].score
            if effective is RetrievalMode.KEYWORD:
                # BM25 scores are unbounded; a clearly positive match is the best signal we have.
                result.confident = result.top_score > 1.0
            elif effective is RetrievalMode.VECTOR:
                result.confident = result.top_score >= self._s.min_vector_score
            else:
                result.confident = result.top_score >= self._s.min_hybrid_score
        exact = self._exact_id_matches(query, identifiable)
        if exact:
            # A policy identifier named in the question is unambiguous: those chunks go first.
            passages = exact + [p for p in passages if p not in exact]
            result.confident = True
        result.passages = passages[:top]
        result.conflicts = find_conflicts(result.passages)
        return result

    def _request(
        self, query: str, mode: RetrievalMode, vector: list[float] | None, filter_expression: str | None = None
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"top": self._s.candidates, "select": _SELECT}
        filters = [filter_expression] if filter_expression else []
        if mode is RetrievalMode.VECTOR:
            kwargs["search_text"] = None
        else:
            kwargs["search_text"] = normalize_for_search(query)
            kwargs["search_fields"] = TEXT_SEARCH_FIELDS
        if vector is not None and mode is not RetrievalMode.KEYWORD and self._embeddings is not None:
            kwargs["vector_queries"] = [
                VectorizedQuery(vector=vector, k_nearest_neighbors=self._s.knn, fields=VECTOR_FIELD)
            ]
            filters.append(f"embedding_model eq '{self._embeddings.model_tag}'")
        if filters:
            kwargs["filter"] = " and ".join(filters)
        if mode is RetrievalMode.HYBRID_SEMANTIC and self.semantic_enabled:
            kwargs["query_type"] = "semantic"
            kwargs["semantic_configuration_name"] = self._s.semantic_configuration
            # The reranker reads the caller's wording (harakat removed, nothing else folded).
            kwargs["semantic_query"] = strip_diacritics(query)
            kwargs["semantic_error_mode"] = "partial"
            kwargs["semantic_max_wait_in_milliseconds"] = self._s.semantic_max_wait_ms
        return kwargs

    async def _execute(self, kwargs: dict[str, Any], semantic: bool) -> list[dict[str, Any]] | None:
        """Run one search; returns None only when a semantic query was rejected by the service."""
        self._breaker.before_call()
        try:
            async with asyncio.timeout(self._s.timeout_s):
                results = await self._search.search(**kwargs)
                docs = [doc async for doc in results]
        except asyncio.CancelledError:
            raise
        except HttpResponseError as exc:
            if semantic and exc.status_code == 400 and "semantic" in (exc.message or "").lower():
                self.semantic.unavailable_reason = (exc.message or "rejected").splitlines()[0][:200]
                logger.error("semantic ranker rejected; disabled", extra={"reason": self.semantic.unavailable_reason})
                self._breaker.record_success()
                return None
            err = classify_exception(exc, Component.SEARCH)
            self._breaker.record_failure(err)
            raise err from exc
        except Exception as exc:
            err = classify_exception(exc, Component.SEARCH)
            self._breaker.record_failure(err)
            raise err from exc
        self._breaker.record_success()
        return docs

    @staticmethod
    def _passage(doc: dict[str, Any]) -> Passage:
        rerank = doc.get("@search.reranker_score")
        return Passage(
            id=doc["id"],
            document_id=doc.get("document_id") or "",
            title=doc.get("title") or "",
            content=doc.get("content") or "",
            source=doc.get("source") or "",
            score=float(doc.get("@search.score") or 0.0),
            reranker_score=float(rerank) if rerank is not None else None,
            section=doc.get("section") or "",
            language=doc.get("language") or "",
            chunk_index=int(doc.get("chunk_index") or 0),
            policy_ids=tuple(doc.get("policy_ids") or ()),
            version=doc.get("version") or "",
        )

    @staticmethod
    def _exact_id_matches(query: str, passages: list[Passage]) -> list[Passage]:
        wanted = set(DEFAULT_POLICY_ID.findall(query.upper()))
        if not wanted:
            return []
        exact = [p for p in passages if wanted & set(p.policy_ids)]
        # Chunks of the section that *defines* the policy before chunks that merely reference it.
        exact.sort(key=lambda p: not any(w in p.section for w in wanted))
        return exact


def find_conflicts(passages: list[Passage]) -> list[str]:
    """The same policy identifier served by different documents with different versions."""
    seen: dict[str, set[tuple[str, str]]] = {}
    for p in passages:
        for pid in p.policy_ids:
            seen.setdefault(pid, set()).add((p.document_id, p.version))
    return sorted(
        f"{pid}: " + ", ".join(f"{d}@{v or '?'}" for d, v in sorted(versions))
        for pid, versions in seen.items()
        if len({d for d, _ in versions}) > 1 and len({v for _, v in versions}) > 1
    )
