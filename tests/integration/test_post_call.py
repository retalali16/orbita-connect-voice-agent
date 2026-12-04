"""Post-call processor: idempotency, analysis fallback, ticket sync, memory, artifacts (SQLite + Redis)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from app.cache.session_store import SessionStore
from app.core.exceptions import TransientError
from app.database.models import Call
from app.database.repositories.calls import CallRepository, CustomerRepository
from app.database.repositories.post_call import PostCallRepository
from app.database.repositories.tickets import TicketRepository
from app.events.event_grid import call_completed_event
from app.workers.post_call import PostCallProcessor

pytestmark = pytest.mark.integration

ANALYSIS = {
    "summary": "Caller reported internet outage; ticket created.",
    "issues": [
        {"category": "technical", "description": "Internet outage at home since yesterday", "resolved": False},
        {"category": "billing", "description": "Asked about invoice date", "resolved": True},
    ],
    "resolution": "unresolved",
    "sentiment": "negative",
    "follow_up_required": True,
    "follow_up_reason": "technician visit",
    "customer_facts": ["prefers Arabic", "card 4111 1111 1111 1111"],
}


class FakeLlm:
    def __init__(self, content: str | Exception) -> None:
        self.content = content
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw: Any) -> Any:
        self.calls += 1
        if isinstance(self.content, Exception):
            raise self.content
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


async def _setup(database, redis_client, llm: FakeLlm) -> tuple[PostCallProcessor, SessionStore]:
    customers = CustomerRepository(database)
    customer, _ = await customers.get_or_create("h" * 64, "+***1", "ar-EG")
    await CallRepository(database).create(
        Call(id="call-pc", customer_id=customer.id, started_at=datetime.now(UTC), language="ar-EG")
    )
    store = SessionStore(redis_client, 600, 600)
    for i, (role, text) in enumerate(
        [("assistant", "أهلا"), ("user", "النت قاطع من امبارح"), ("assistant", "هفتح تذكرة")], start=1
    ):
        await store.append_transcript("call-pc", {"seq": i, "role": role, "text": text, "language": "ar-EG"})
    processor = PostCallProcessor(
        store,
        CallRepository(database),
        customers,
        TicketRepository(database),
        PostCallRepository(database),
        artifacts=None,
        llm_client=llm,
        summary_deployment="gpt",
    )
    return processor, store


async def test_post_call_processes_once_and_syncs_everything(database, redis_client) -> None:
    llm = FakeLlm(json.dumps(ANALYSIS))
    processor, store = await _setup(database, redis_client, llm)
    event = call_completed_event("/test", "call-pc", {"end_reason": "caller_hung_up"})
    assert await processor.process(event) == "processed"
    assert await processor.process(event) == "duplicate"  # redelivery is a no-op
    assert llm.calls == 1

    analysis = await PostCallRepository(database).get_analysis("call-pc")
    assert analysis is not None and analysis.resolution == "unresolved" and analysis.analytics["user_turns"] == 1
    tickets = await TicketRepository(database).for_call("call-pc")
    assert [t.category for t in tickets] == ["technical"]  # resolved billing question creates no ticket
    call = await CallRepository(database).get("call-pc")
    assert call is not None and call.ended_at is not None
    memory = await store.get_customer_memory(call.customer_id or "")
    assert memory and "prefers Arabic" in memory["facts"]
    assert all("4111" not in f for f in memory["facts"])  # PII never reaches long-term memory


async def test_post_call_retries_on_llm_failure_then_falls_back(database, redis_client) -> None:
    llm = FakeLlm(ConnectionError("aoai down"))
    processor, _ = await _setup(database, redis_client, llm)
    event = call_completed_event("/test", "call-pc", {})
    with pytest.raises(TransientError):
        await processor.process(event)  # -> Service Bus redelivery
    assert not await PostCallRepository(database).already_processed("post-call-v1", event["id"])
    assert await processor.process(event, final_attempt=True) == "processed"
    analysis = await PostCallRepository(database).get_analysis("call-pc")
    assert analysis is not None and analysis.follow_up_required and "Automatic summary unavailable" in analysis.summary


async def test_recording_event_subject_parsing() -> None:
    from app.workers.post_call import _server_call_id_from_subject

    subject = "/recording/call/abc/serverCallId/aHR0cHM6Ly9z/recordingId/r1"
    assert _server_call_id_from_subject(subject) == "aHR0cHM6Ly9z"
    assert _server_call_id_from_subject("/other") is None
