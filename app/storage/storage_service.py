"""High-level call artifact storage + non-blocking background writer.

Blob layout (date = call start, UTC)::

    call-recordings/YYYY/MM/DD/{call_id}/recording-{n}.wav
    transcripts/YYYY/MM/DD/{call_id}/transcript.json          final transcript (redacted)
    transcripts/YYYY/MM/DD/{call_id}/segments.jsonl           timestamped segments
    call-summaries/YYYY/MM/DD/{call_id}/summary.json          post-call analysis
    call-summaries/YYYY/MM/DD/{call_id}/metadata.json         call metadata + latency stats
    conversation-events/YYYY/MM/DD/{call_id}/events.ndjson    append-only event log
    conversation-events/YYYY/MM/DD/{call_id}/tools.json       tool executions
    conversation-events/YYYY/MM/DD/{call_id}/transfer.json    escalation / transfer record
    customer-attachments/{customer_id}/{attachment_id}
    knowledge-documents/{document_id}/{filename}

The live call never awaits Blob I/O: :class:`BackgroundBlobWriter` accepts jobs into a bounded
queue (``offer``) and drains them with a small worker pool. If the queue is full, *event-log*
jobs are dropped (logged + counted) while *artifact* jobs wait briefly at call end, where
latency no longer matters.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.core.exceptions import AppError, Component, classify_exception
from app.storage.blob_client import BlobStore

logger = logging.getLogger(__name__)


def call_prefix(call_id: str, started_at: datetime) -> str:
    return f"{started_at:%Y/%m/%d}/{call_id}"


class CallArtifactStorage:
    def __init__(self, store: BlobStore) -> None:
        self.store = store
        self.s = store.settings

    async def save_transcript(self, call_id: str, started_at: datetime, transcript: dict[str, Any]) -> str:
        return await self.store.put_json(
            self.s.container_transcripts,
            f"{call_prefix(call_id, started_at)}/transcript.json",
            transcript,
            metadata={"call_id": call_id, "kind": "transcript"},
        )

    async def save_segments(self, call_id: str, started_at: datetime, segments: list[dict[str, Any]]) -> str:
        body = "\n".join(json.dumps(s, ensure_ascii=False) for s in segments).encode("utf-8")
        return await self.store.put_latest(
            self.s.container_transcripts,
            f"{call_prefix(call_id, started_at)}/segments.jsonl",
            body,
            "application/x-ndjson; charset=utf-8",
            {"call_id": call_id},
        )

    async def save_summary(self, call_id: str, started_at: datetime, summary: dict[str, Any]) -> str:
        return await self.store.put_json(
            self.s.container_summaries,
            f"{call_prefix(call_id, started_at)}/summary.json",
            summary,
            metadata={"call_id": call_id, "kind": "summary"},
        )

    async def save_metadata(self, call_id: str, started_at: datetime, metadata: dict[str, Any]) -> str:
        return await self.store.put_json(
            self.s.container_summaries,
            f"{call_prefix(call_id, started_at)}/metadata.json",
            metadata,
            metadata={"call_id": call_id, "kind": "metadata"},
        )

    async def save_tool_log(self, call_id: str, started_at: datetime, records: list[dict[str, Any]]) -> str:
        return await self.store.put_json(
            self.s.container_events, f"{call_prefix(call_id, started_at)}/tools.json", records
        )

    async def save_transfer(self, call_id: str, started_at: datetime, record: dict[str, Any]) -> str:
        return await self.store.put_json(
            self.s.container_events, f"{call_prefix(call_id, started_at)}/transfer.json", record
        )

    async def append_events(self, call_id: str, started_at: datetime, events: list[dict[str, Any]]) -> None:
        body = ("\n".join(json.dumps(e, ensure_ascii=False, default=str) for e in events) + "\n").encode("utf-8")
        await self.store.append(self.s.container_events, f"{call_prefix(call_id, started_at)}/events.ndjson", body)

    async def save_recording(
        self,
        call_id: str,
        started_at: datetime,
        index: int,
        chunks: AsyncIterable[bytes],
        content_type: str = "audio/wav",
    ) -> tuple[str, int]:
        ext = "wav" if "wav" in content_type else "mp3" if "mpeg" in content_type else "bin"
        return await self.store.upload_stream(
            self.s.container_recordings,
            f"{call_prefix(call_id, started_at)}/recording-{index}.{ext}",
            chunks,
            content_type,
            metadata={"call_id": call_id, "kind": "recording"},
        )

    async def save_attachment(self, customer_id: str, attachment_id: str, data: bytes, content_type: str) -> str:
        return await self.store.put_immutable(
            self.s.container_attachments,
            f"{customer_id}/{attachment_id}",
            data,
            content_type,
            {"customer_id": customer_id},
        )

    async def save_knowledge_document(self, document_id: str, filename: str, data: bytes, content_type: str) -> str:
        return await self.store.put_latest(
            self.s.container_knowledge, f"{document_id}/{filename}", data, content_type, {"document_id": document_id}
        )


Job = Callable[[], Awaitable[Any]]


@dataclass
class _QueuedJob:
    name: str
    job: Job
    critical: bool
    on_failure: Callable[[str, BaseException], Awaitable[None]] | None = None


@dataclass
class WriterStats:
    completed: int = 0
    failed: int = 0
    dropped: int = 0
    failures: list[str] = field(default_factory=list)


class BackgroundBlobWriter:
    def __init__(self, queue_size: int, concurrency: int) -> None:
        self._queue: asyncio.Queue[_QueuedJob | None] = asyncio.Queue(maxsize=queue_size)
        self._concurrency = concurrency
        self._workers: list[asyncio.Task[None]] = []
        self.stats = WriterStats()

    def start(self) -> None:
        self._workers = [
            asyncio.create_task(self._worker(i), name=f"blob-writer-{i}") for i in range(self._concurrency)
        ]

    def offer(self, name: str, job: Job) -> bool:
        """Non-blocking enqueue for best-effort jobs (event logs). False if dropped."""
        try:
            self._queue.put_nowait(_QueuedJob(name, job, critical=False))
            return True
        except asyncio.QueueFull:
            self.stats.dropped += 1
            logger.warning("blob writer queue full; dropped job", extra={"job": name})
            return False

    async def submit(
        self,
        name: str,
        job: Job,
        on_failure: Callable[[str, BaseException], Awaitable[None]] | None = None,
        timeout_s: float = 5.0,
    ) -> bool:
        """Enqueue a critical job, waiting up to ``timeout_s`` for space."""
        try:
            async with asyncio.timeout(timeout_s):
                await self._queue.put(_QueuedJob(name, job, critical=True, on_failure=on_failure))
            return True
        except TimeoutError:
            self.stats.dropped += 1
            logger.error("blob writer saturated; critical job not queued", extra={"job": name})
            if on_failure is not None:
                await on_failure(name, TimeoutError("writer queue saturated"))
            return False

    async def _worker(self, index: int) -> None:
        while True:
            item = await self._queue.get()
            try:
                if item is None:
                    return
                try:
                    await item.job()
                    self.stats.completed += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # the worker must survive any job failure
                    err = classify_exception(exc, Component.BLOB)
                    self.stats.failed += 1
                    self.stats.failures.append(f"{item.name}: {err}")
                    del self.stats.failures[:-50]
                    logger.error(
                        "blob job failed job=%s critical=%s: %s",
                        item.name,
                        item.critical,
                        err,
                        exc_info=not isinstance(exc, AppError),
                    )
                    if item.on_failure is not None:
                        await item.on_failure(item.name, exc)
            finally:
                self._queue.task_done()

    async def drain(self, timeout_s: float = 30.0) -> None:
        """Wait for queued jobs to finish, then stop workers (graceful shutdown)."""
        try:
            async with asyncio.timeout(timeout_s):
                await self._queue.join()
        except TimeoutError:
            logger.error("blob writer drain timed out", extra={"pending": self._queue.qsize()})
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []
