"""Azure AI Search index schema and incremental document ingestion.

Pipeline (one pipeline for JSON text, TXT, PDF and DOCX uploads)::

    document text (markdown-style "#" headings optional)
      -> sections (heading path) -> paragraph-aware chunks with overlap
      -> only new/changed chunks are embedded -> merge-or-upload -> delete chunks that vanished

A chunk's ``content_hash`` covers the embedding model tag, title, section and content, so
switching embedding model/dimensions re-embeds everything while unchanged chunks under the same
model are never re-embedded. Chunks indexed under an older ``schema_version`` (missing the
language fields added later) are refreshed with a metadata-only merge - no embedding call.

Search fields (BM25 runs over all of them; the vector field holds the embedding):

==================  ===============================================================
``content``         original chunk text, standard analyzer, returned to the LLM
``content_ar``      ``normalize_for_search(chunk)``, ``ar.microsoft`` (Arabic stemming)
``content_en``      original chunk text, ``en.microsoft`` (English stemming)
``title/section``   document title and heading path ("Refunds > POL-REF-001 ...")
``policy_ids``      identifiers found in the chunk (exact filtering + keyword matching)
==================  ===============================================================
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from azure.core.exceptions import HttpResponseError, ResourceNotFoundError
from azure.search.documents.indexes.models import (
    AnalyzeTextOptions,
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

from app.core.config import SearchSettings
from app.core.exceptions import Component, ConfigurationError, ValidationFailed
from app.core.security import find_injection_phrases
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.text_normalization import normalize_for_search

logger = logging.getLogger(__name__)

VECTOR_FIELD = "content_vector"
SCHEMA_VERSION = 2
TEXT_SEARCH_FIELDS = ["title", "section", "content", "content_ar", "content_en", "policy_ids"]
_KEY_SAFE = re.compile(r"[^A-Za-z0-9_\-=]")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
DEFAULT_POLICY_ID = re.compile(r"\bPOL-[A-Z]{2,6}-\d{2,4}\b")
_ANALYZER_PROBES = {
    "ar": "سياسة الاسترجاع والاستبدال للمنتجات",
    "en": "Refunds are processed for returned products",
}


def _fields(dimensions: int, arabic_analyzer: str, english_analyzer: str) -> list[SearchField]:
    return [
        SimpleField(name="id", type=SearchFieldDataType.STRING, key=True),
        SimpleField(name="document_id", type=SearchFieldDataType.STRING, filterable=True),
        SimpleField(name="chunk_index", type=SearchFieldDataType.INT32, sortable=True),
        SearchableField(name="title", type=SearchFieldDataType.STRING),
        SearchableField(name="content", type=SearchFieldDataType.STRING),
        SimpleField(name="language", type=SearchFieldDataType.STRING, filterable=True),
        SimpleField(name="source", type=SearchFieldDataType.STRING),
        SimpleField(name="content_hash", type=SearchFieldDataType.STRING, filterable=True),
        SimpleField(name="embedding_model", type=SearchFieldDataType.STRING, filterable=True),
        SimpleField(name="updated_at", type=SearchFieldDataType.DATE_TIME_OFFSET, sortable=True),
        SearchField(
            name=VECTOR_FIELD,
            type="Collection(Edm.Single)",
            searchable=True,
            vector_search_dimensions=dimensions,
            vector_search_profile_name="kb-vector-profile",
        ),
        # --- schema_version 2 (added in place to existing indexes; see ensure_index)
        SearchableField(name="section", type=SearchFieldDataType.STRING),
        SearchableField(name="content_ar", type=SearchFieldDataType.STRING, analyzer_name=arabic_analyzer, hidden=True),
        SearchableField(
            name="content_en", type=SearchFieldDataType.STRING, analyzer_name=english_analyzer, hidden=True
        ),
        SearchableField(name="policy_ids", type=SearchFieldDataType.STRING, collection=True, filterable=True),
        SimpleField(name="version", type=SearchFieldDataType.STRING, filterable=True),
        SimpleField(name="schema_version", type=SearchFieldDataType.INT32, filterable=True),
    ]


def _semantic(semantic_configuration: str) -> SemanticSearch:
    return SemanticSearch(
        configurations=[
            SemanticConfiguration(
                name=semantic_configuration,
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="title"),
                    content_fields=[SemanticField(field_name="content")],
                    keywords_fields=[SemanticField(field_name="section"), SemanticField(field_name="policy_ids")],
                ),
            )
        ]
    )


def build_index(
    name: str,
    dimensions: int,
    semantic_configuration: str | None,
    arabic_analyzer: str = "ar.microsoft",
    english_analyzer: str = "en.microsoft",
) -> SearchIndex:
    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name="kb-hnsw", parameters=HnswParameters(m=4, ef_construction=400, ef_search=500, metric="cosine")
            )
        ],
        profiles=[VectorSearchProfile(name="kb-vector-profile", algorithm_configuration_name="kb-hnsw")],
    )
    return SearchIndex(
        name=name,
        fields=_fields(dimensions, arabic_analyzer, english_analyzer),
        vector_search=vector_search,
        semantic_search=_semantic(semantic_configuration) if semantic_configuration else None,
    )


def index_vector_dimensions(index: SearchIndex) -> int | None:
    for f in index.fields or []:
        if f.name == VECTOR_FIELD:
            dims = f.vector_search_dimensions
            return int(dims) if dims is not None else None
    return None


@dataclass
class IndexReport:
    index: str
    created: bool = False
    fields_added: list[str] = field(default_factory=list)
    semantic_added: bool = False
    analyzers_verified: list[str] = field(default_factory=list)
    analyzer_problems: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"index={self.index}", "created" if self.created else "existing"]
        if self.fields_added:
            parts.append("fields added: " + ",".join(self.fields_added))
        if self.semantic_added:
            parts.append("semantic configuration added")
        return " ".join(parts)


async def ensure_index(index_client: Any, settings: SearchSettings, dimensions: int) -> IndexReport:
    """Create the index, or upgrade an existing one in place; verify analyzers on the service.

    * Vector dimensions of an existing index must match the embedding deployment (cannot be
      changed in place) -> ConfigurationError naming the fix (new SEARCH_INDEX_NAME + re-ingest).
    * Fields added by later schema versions are *added* (Azure AI Search allows adding fields
      and semantic configurations to an existing index); existing fields are never modified.
    * An existing language field with a different analyzer than configured is reported (an
      analyzer cannot be changed on an existing field).
    * Each configured analyzer is exercised through the Analyze API, so "ar.microsoft works on
      this service" is a verified fact rather than an assumption.
    """
    name = settings.index_name
    wanted = build_index(
        name, dimensions, settings.semantic_configuration, settings.arabic_analyzer, settings.english_analyzer
    )
    report = IndexReport(index=name)
    try:
        existing = await index_client.get_index(name)
    except ResourceNotFoundError:
        try:
            await index_client.create_index(wanted)
        except HttpResponseError as exc:
            raise ConfigurationError(
                f"search index '{name}' could not be created ({_http_message(exc)}); check SEARCH_ARABIC_ANALYZER / "
                "SEARCH_ENGLISH_ANALYZER and that the service tier supports the configured features",
                component=Component.SEARCH,
            ) from exc
        report.created = True
        logger.info("created search index", extra={"index": name, "dimensions": dimensions})
    else:
        found = index_vector_dimensions(existing)
        if found != dimensions:
            raise ConfigurationError(
                f"search index '{name}' vector field has {found} dimensions but the embedding deployment "
                f"produces {dimensions}; create a new index (SEARCH_INDEX_NAME) and re-ingest",
                component=Component.SEARCH,
            )
        have = {f.name: f for f in existing.fields or []}
        for f in wanted.fields or []:
            if f.name not in have:
                existing.fields.append(f)
                report.fields_added.append(f.name)
            elif f.name in ("content_ar", "content_en") and (have[f.name].analyzer_name or None) != f.analyzer_name:
                report.analyzer_problems.append(
                    f"field {f.name} uses analyzer {have[f.name].analyzer_name} (configured {f.analyzer_name}); "
                    "analyzers cannot change on an existing field - use a new SEARCH_INDEX_NAME and re-ingest"
                )
        if settings.semantic_configuration:
            configs = existing.semantic_search.configurations if existing.semantic_search else []
            if not any(cfg.name == settings.semantic_configuration for cfg in configs or []):
                existing.semantic_search = _semantic(settings.semantic_configuration)
                report.semantic_added = True
        if report.fields_added or report.semantic_added:
            try:
                await index_client.create_or_update_index(existing)
            except HttpResponseError as exc:
                raise ConfigurationError(
                    f"could not upgrade search index '{name}' ({_http_message(exc)})", component=Component.SEARCH
                ) from exc
            logger.info("upgraded search index", extra={"index": name, "detail": report.summary()})
    for lang, analyzer in (("ar", settings.arabic_analyzer), ("en", settings.english_analyzer)):
        try:
            result = await index_client.analyze_text(
                name, AnalyzeTextOptions(text=_ANALYZER_PROBES[lang], analyzer_name=analyzer)
            )
            tokens = [t.token for t in (result.tokens or [])]
            if tokens:
                report.analyzers_verified.append(f"{analyzer} ({len(tokens)} tokens, e.g. {tokens[0]})")
            else:
                report.analyzer_problems.append(f"{analyzer} returned no tokens for a {lang} probe")
        except HttpResponseError as exc:
            report.analyzer_problems.append(f"{analyzer} rejected by the service: {_http_message(exc)}")
    return report


def _http_message(exc: HttpResponseError) -> str:
    return f"{exc.status_code}: {(exc.message or '').splitlines()[0][:200]}"


# ------------------------------------------------------------------------------------ chunking


def chunk_text(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    """Paragraph-aware chunking with character overlap between consecutive chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        para = paragraph
        while len(para) > chunk_chars:  # very long paragraph: split at sentence boundary if possible
            cut = max(para.rfind(". ", 0, chunk_chars), para.rfind("؟", 0, chunk_chars))
            cut = cut + 1 if cut > chunk_chars // 2 else chunk_chars
            head, para = para[:cut].strip(), para[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if len(current) + len(para) + 2 <= chunk_chars:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap_chars:] if current and overlap_chars else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
    if current:
        chunks.append(current)
    return chunks


@dataclass(frozen=True, slots=True)
class Chunk:
    section: str  # heading path, "" when the document has no headings
    content: str


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split on markdown-style headings into (heading path, body). No headings -> [("", text)]."""
    lines = text.splitlines()
    if not any(_HEADING.match(line) for line in lines):
        return [("", text)]
    sections: list[tuple[str, str]] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(h for _, h in path), content))
        body.clear()

    for line in lines:
        m = _HEADING.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading))
        else:
            body.append(line)
    flush()
    return sections


def chunk_document(text: str, chunk_chars: int, overlap_chars: int) -> list[Chunk]:
    """Section-aware chunking. Text without headings is chunked exactly as before (same chunk
    boundaries and hashes), so documents ingested by earlier versions are not re-embedded."""
    out: list[Chunk] = []
    for section, body in split_sections(text):
        out.extend(Chunk(section, c) for c in chunk_text(body, chunk_chars, overlap_chars))
    return out


# ----------------------------------------------------------------------------------- ingestion


@dataclass(frozen=True, slots=True)
class IngestResult:
    document_id: str
    chunks: int
    embedded: int
    unchanged: int
    deleted: int
    refreshed: int = 0  # metadata-only updates (schema upgrade), no embedding call
    sections: int = 0
    flagged_chunks: int = 0  # chunks containing instruction-like (prompt-injection) phrases


class KnowledgeIndexer:
    def __init__(
        self,
        search_client: Any,
        embeddings: EmbeddingService,
        chunk_chars: int,
        overlap_chars: int,
        policy_id_pattern: re.Pattern[str] = DEFAULT_POLICY_ID,
    ) -> None:
        self._search = search_client
        self._embeddings = embeddings
        self._chunk_chars = chunk_chars
        self._overlap = overlap_chars
        self._policy_ids = policy_id_pattern

    def _chunk_id(self, document_id: str, index: int) -> str:
        return f"{_KEY_SAFE.sub('_', document_id)}-{index}"

    def _hash(self, title: str, chunk: Chunk) -> str:
        basis = f"{self._embeddings.model_tag}|{title}|{chunk.content}"
        if chunk.section:
            basis = f"{self._embeddings.model_tag}|{title}|{chunk.section}|{chunk.content}"
        return hashlib.sha256(basis.encode("utf-8")).hexdigest()

    @staticmethod
    def _embedding_text(title: str, chunk: Chunk) -> str:
        return f"{title}\n{chunk.section}\n{chunk.content}" if chunk.section else f"{title}\n{chunk.content}"

    async def _existing(self, document_id: str) -> dict[str, tuple[str, int]]:
        safe = document_id.replace("'", "''")
        results = await self._search.search(
            search_text="*",
            filter=f"document_id eq '{safe}'",
            select=["id", "content_hash", "schema_version"],
            top=1000,
        )
        return {doc["id"]: (doc["content_hash"], int(doc.get("schema_version") or 1)) async for doc in results}

    async def ingest(
        self,
        document_id: str,
        title: str,
        text: str,
        language: str,
        source: str,
        version: str | None = None,
    ) -> IngestResult:
        chunks = chunk_document(text, self._chunk_chars, self._overlap)
        if not chunks:
            # Never index an empty document: re-ingesting would also delete every existing chunk.
            raise ValidationFailed(f"document '{document_id}' has no indexable text", component=Component.SEARCH)
        existing = await self._existing(document_id)
        now = datetime.now(UTC).isoformat()
        to_embed: list[tuple[str, int, Chunk, str]] = []
        to_refresh: list[tuple[str, int, Chunk, str]] = []
        flagged = 0
        for i, chunk in enumerate(chunks):
            cid = self._chunk_id(document_id, i)
            digest = self._hash(title, chunk)
            if find_injection_phrases(chunk.content):
                flagged += 1
            known = existing.get(cid)
            if known is None or known[0] != digest:
                to_embed.append((cid, i, chunk, digest))
            elif known[1] < SCHEMA_VERSION:
                to_refresh.append((cid, i, chunk, digest))
        texts = [self._embedding_text(title, c[2]) for c in to_embed]
        vectors = await self._embeddings.embed_documents(texts) if to_embed else []

        def doc(cid: str, i: int, chunk: Chunk, digest: str) -> dict[str, Any]:
            return {
                "id": cid,
                "document_id": document_id,
                "chunk_index": i,
                "title": title,
                "section": chunk.section,
                "content": chunk.content,
                "content_ar": normalize_for_search(chunk.content),
                "content_en": chunk.content,
                "policy_ids": sorted(set(self._policy_ids.findall(f"{chunk.section}\n{chunk.content}"))),
                "language": language,
                "source": source,
                "version": version or "",
                "content_hash": digest,
                "embedding_model": self._embeddings.model_tag,
                "schema_version": SCHEMA_VERSION,
                "updated_at": now,
            }

        docs = [{**doc(*item), VECTOR_FIELD: vector} for item, vector in zip(to_embed, vectors, strict=True)] + [
            doc(*item) for item in to_refresh
        ]  # merge keeps the stored vector
        for start in range(0, len(docs), 100):
            results = await self._search.merge_or_upload_documents(documents=docs[start : start + 100])
            failed = [r.key for r in results if not r.succeeded]
            if failed:
                raise RuntimeError(f"search indexing failed for chunks: {failed[:5]}")
        current_ids = {self._chunk_id(document_id, i) for i in range(len(chunks))}
        stale = [{"id": cid} for cid in existing if cid not in current_ids]
        if stale:
            await self._search.delete_documents(documents=stale)
        result = IngestResult(
            document_id,
            len(chunks),
            len(to_embed),
            len(chunks) - len(to_embed),
            len(stale),
            refreshed=len(to_refresh),
            sections=len({c.section for c in chunks}),
            flagged_chunks=flagged,
        )
        logger.info("document ingested", extra=asdict(result))
        if flagged:
            logger.warning(
                "document contains instruction-like phrases; they are neutralized at retrieval time",
                extra={"document_id": document_id, "flagged_chunks": flagged},
            )
        return result

    async def delete_document(self, document_id: str) -> int:
        existing = await self._existing(document_id)
        if existing:
            await self._search.delete_documents(documents=[{"id": cid} for cid in existing])
        return len(existing)
