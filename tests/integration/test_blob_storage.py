"""BlobStore + CallArtifactStorage against the Azurite emulator."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest

from app.core.exceptions import DuplicateOperation
from app.storage.storage_service import BackgroundBlobWriter, CallArtifactStorage

pytestmark = pytest.mark.integration
STARTED = datetime(2026, 11, 5, 10, 30, tzinfo=UTC)


async def test_immutable_write_is_idempotent_and_conflicts_are_detected(blob_store) -> None:
    c = blob_store.settings.container_transcripts
    url1 = await blob_store.put_immutable(c, "a/b.json", b'{"x":1}', "application/json")
    url2 = await blob_store.put_immutable(c, "a/b.json", b'{"x":1}', "application/json")  # retry: same content
    assert url1 == url2
    with pytest.raises(DuplicateOperation):
        await blob_store.put_immutable(c, "a/b.json", b'{"x":2}', "application/json")


async def test_call_artifacts_layout_and_unicode(blob_store) -> None:
    artifacts = CallArtifactStorage(blob_store)
    segments = [{"seq": 1, "role": "user", "text": "عايز ألغي الاشتراك", "t_ms": 1200}]
    await artifacts.save_transcript("call-1", STARTED, {"call_id": "call-1", "segments": segments})
    await artifacts.save_segments("call-1", STARTED, segments)
    await artifacts.save_summary("call-1", STARTED, {"summary": "ok"})
    await artifacts.save_metadata("call-1", STARTED, {"end_reason": "caller_hung_up"})
    s = blob_store.settings
    names = await blob_store.list_names(s.container_transcripts, "2026/11/05/call-1/")
    assert names == ["2026/11/05/call-1/segments.jsonl", "2026/11/05/call-1/transcript.json"]
    doc = json.loads(await blob_store.read_bytes(s.container_transcripts, "2026/11/05/call-1/transcript.json"))
    assert doc["segments"][0]["text"] == "عايز ألغي الاشتراك"
    assert await blob_store.exists(s.container_summaries, "2026/11/05/call-1/summary.json")


async def test_append_blob_event_log_concurrent_appends(blob_store) -> None:
    artifacts = CallArtifactStorage(blob_store)
    await asyncio.gather(*(artifacts.append_events("call-2", STARTED, [{"type": "e", "i": i}]) for i in range(10)))
    raw = await blob_store.read_bytes(blob_store.settings.container_events, "2026/11/05/call-2/events.ndjson")
    lines = [json.loads(line) for line in raw.decode().splitlines() if line]
    assert sorted(e["i"] for e in lines) == list(range(10))


async def test_streamed_recording_upload_is_verified(blob_store) -> None:
    artifacts = CallArtifactStorage(blob_store)
    chunk = b"\x01\x02" * 512 * 1024  # 1 MiB

    async def chunks():
        for _ in range(6):  # 6 MiB > max_block_size: staged block upload
            yield chunk
            await asyncio.sleep(0)

    url, size = await artifacts.save_recording("call-3", STARTED, 0, chunks())
    assert size == 6 * len(chunk)
    assert url.endswith("2026/11/05/call-3/recording-0.wav")
    props = await blob_store._service.get_blob_client(
        blob_store.settings.container_recordings, "2026/11/05/call-3/recording-0.wav"
    ).get_blob_properties()
    assert props.size == size and props.content_settings.content_md5 is not None


async def test_background_writer_does_not_block_and_reports_failures(blob_store) -> None:
    writer = BackgroundBlobWriter(queue_size=4, concurrency=2)
    writer.start()
    artifacts = CallArtifactStorage(blob_store)
    failures: list[str] = []

    async def on_failure(name: str, exc: BaseException) -> None:
        failures.append(name)

    for i in range(4):
        assert writer.offer(f"seg-{i}", lambda i=i: artifacts.save_segments(f"call-w{i}", STARTED, [{"seq": i}]))

    async def boom() -> None:
        raise ConnectionError("network down")

    await writer.submit("bad", boom, on_failure=on_failure)
    await writer.drain(timeout_s=10)
    assert writer.stats.completed == 4
    assert writer.stats.failed == 1 and failures == ["bad"]
