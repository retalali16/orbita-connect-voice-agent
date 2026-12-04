"""Operator endpoints (``X-Admin-Key``): latency metrics, live sessions, knowledge-base ingestion."""

from __future__ import annotations

import hashlib
import logging
from pathlib import PurePath
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from app.api.dependencies import get_container, require_admin
from app.core.exceptions import AppError, ValidationFailed
from app.core.lifecycle import Container
from app.core.telemetry import metrics
from app.retrieval.document_extraction import ExtractionError, extract_document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])

DOCUMENT_ID_PATTERN = r"^[A-Za-z0-9_\-=.]+$"
_UNPROCESSABLE = 422  # numeric: the Starlette constant names changed between versions
_EXTRACTION_STATUS = {
    "empty_file": status.HTTP_400_BAD_REQUEST,
    "too_large": 413,
    "unsupported_type": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "encrypted": _UNPROCESSABLE,
    "corrupted": _UNPROCESSABLE,
    "no_text": _UNPROCESSABLE,
}
_CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
}


@router.get("/metrics")
async def latency_metrics() -> dict[str, Any]:
    """p50 / p95 / p99 of every real-time SLO metric observed by this replica."""
    return metrics.summary()


@router.get("/sessions")
async def live_sessions(request: Request) -> dict[str, Any]:
    c = get_container(request)
    verification = dict(c.verification)
    if c.retriever is not None and c.settings.search.semantic_configuration:
        verification["semantic_ranker"] = c.retriever.semantic.describe()
    return {
        "active": c.sessions.active if c.sessions else 0,
        "sessions": c.sessions.snapshot() if c.sessions else [],
        "blob_writer": c.writer.stats.__dict__ if c.writer else None,
        "missing_configuration": {k: v for k, v in c.missing.items() if v},
        "verification": verification,
    }


class KnowledgeDocument(BaseModel):
    document_id: str = Field(..., min_length=1, max_length=200, pattern=DOCUMENT_ID_PATTERN)
    title: str = Field(..., min_length=1, max_length=300)
    text: str = Field(..., min_length=1, max_length=2_000_000)
    language: Literal["ar", "en"] = "ar"
    source: str = Field("", max_length=1000)
    version: str | None = Field(None, max_length=50)


def _require_indexer(c: Container) -> None:
    if c.indexer is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            {
                "error": "knowledge indexing unavailable",
                "missing": {"embeddings": c.missing.get("embeddings"), "search": c.missing.get("search")},
                "verification": c.verification.get("embeddings"),
            },
        )


async def _ingest(
    c: Container, document_id: str, title: str, text: str, language: str, source: str, version: str | None
) -> dict[str, Any]:
    assert c.indexer is not None
    try:
        result = await c.indexer.ingest(document_id, title, text, language, source, version=version)
    except ValidationFailed as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from exc
    except AppError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    return {
        "document_id": result.document_id,
        "chunks": result.chunks,
        "embedded": result.embedded,
        "unchanged": result.unchanged,
        "deleted": result.deleted,
        "refreshed": result.refreshed,
        "sections": result.sections,
        "flagged_chunks": result.flagged_chunks,
        "source": source,
    }


@router.post("/kb/documents")
async def ingest_document(doc: KnowledgeDocument, request: Request) -> dict[str, Any]:
    c = get_container(request)
    _require_indexer(c)
    source = doc.source
    if c.artifacts is not None:
        digest = hashlib.sha256(doc.text.encode("utf-8")).hexdigest()[:12]
        source = source or await c.artifacts.save_knowledge_document(
            doc.document_id, f"{digest}.txt", doc.text.encode("utf-8"), "text/plain; charset=utf-8"
        )
    return await _ingest(c, doc.document_id, doc.title, doc.text, doc.language, source, doc.version)


@router.post("/kb/files")
async def ingest_file(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF, DOCX or UTF-8 text file")],
    document_id: Annotated[str, Form(min_length=1, max_length=200, pattern=DOCUMENT_ID_PATTERN)],
    title: Annotated[str | None, Form(max_length=300)] = None,
    language: Annotated[Literal["ar", "en"], Form()] = "ar",
    source: Annotated[str, Form(max_length=1000)] = "",
    version: Annotated[str | None, Form(max_length=50)] = None,
) -> dict[str, Any]:
    """Upload a PDF / DOCX / TXT file; text is extracted and indexed by the same pipeline as
    ``POST /kb/documents`` (same chunking, embedding, idempotent update and deletion rules)."""
    c = get_container(request)
    _require_indexer(c)
    max_bytes = c.settings.search.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    filename = PurePath(file.filename or "upload").name
    try:
        extracted = extract_document(filename, file.content_type, data, max_bytes)
    except ExtractionError as exc:
        logger.warning(
            "knowledge file rejected",
            # "filename" is a reserved LogRecord attribute: logging it under that key raises KeyError.
            extra={"document_id": document_id, "code": exc.code, "bytes": len(data), "upload_name": filename},
        )
        raise HTTPException(_EXTRACTION_STATUS[exc.code], {"error": exc.code, "detail": str(exc)}) from exc
    logger.info(
        "knowledge file extracted",
        extra={
            "document_id": document_id,
            "format": extracted.format,
            "bytes": len(data),
            "pages": extracted.pages,
            "headings": extracted.headings,
            "chars": len(extracted.text),
        },
    )
    if c.artifacts is not None and not source:
        digest = hashlib.sha256(data).hexdigest()[:12]
        ext = PurePath(filename).suffix.lower() or f".{extracted.format}"
        source = await c.artifacts.save_knowledge_document(
            document_id, f"{digest}{ext}", data, _CONTENT_TYPES[extracted.format]
        )
        # The extracted text is kept next to the original so every indexed chunk is traceable.
        await c.artifacts.save_knowledge_document(
            document_id, f"{digest}.extracted.txt", extracted.text.encode("utf-8"), _CONTENT_TYPES["txt"]
        )
    result = await _ingest(
        c,
        document_id,
        title or extracted.title or PurePath(filename).stem,
        extracted.text,
        language,
        source or filename,
        version,
    )
    return {**result, "format": extracted.format, "pages": extracted.pages, "headings": extracted.headings}


@router.delete("/kb/documents/{document_id}")
async def delete_document(document_id: str, request: Request) -> dict[str, Any]:
    c = get_container(request)
    if c.indexer is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "knowledge indexing unavailable")
    return {"deleted_chunks": await c.indexer.delete_document(document_id)}


@router.get("/calls/{call_id}/transcript-link")
async def transcript_link(call_id: str, date: str, request: Request) -> dict[str, str]:
    """Short-lived read SAS for a call transcript (``date`` = YYYY/MM/DD of the call)."""
    c = get_container(request)
    if c.blob is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "blob storage unavailable")
    name = f"{date}/{call_id}/transcript.json"
    if not await c.blob.exists(c.settings.blob.container_transcripts, name):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "transcript not found")
    return {"url": await c.blob.read_sas_url(c.settings.blob.container_transcripts, name, minutes=15)}
