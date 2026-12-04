"""SessionStore against a real Redis 7 (Lua CAS, pipelines, pub/sub, outbox)."""

from __future__ import annotations

import asyncio

import pytest

from app.cache.session_store import SessionStore

pytestmark = pytest.mark.integration


async def test_session_lifecycle_and_connection_mapping(redis_client) -> None:
    store = SessionStore(redis_client, 60, 600)
    await store.create_session("c1", {"state": "idle", "call_connection_id": "conn-9", "started_at": "x"})
    assert (await store.get_session("c1"))["state"] == "idle"
    assert await store.call_id_for_connection("conn-9") == "c1"
    assert 0 < await redis_client.ttl("call:c1:session") <= 60


async def test_generation_mirror_never_goes_backwards(redis_client) -> None:
    store = SessionStore(redis_client, 60, 600)
    await store.create_session("c2", {"state": "idle"})
    assert await store.mirror_state("c2", "thinking", 5)
    assert await store.mirror_state("c2", "speaking", 5)
    assert not await store.mirror_state("c2", "listening", 4)  # stale write from an old generation
    session = await store.get_session("c2")
    assert session["state"] == "speaking" and session["generation_id"] == "5"


async def test_transcript_append_order_and_unicode(redis_client) -> None:
    store = SessionStore(redis_client, 60, 600)
    await asyncio.gather(*(store.append_transcript("c3", {"seq": i, "text": f"رسالة {i}"}) for i in range(20)))
    segments = await store.get_transcript("c3")
    assert sorted(s["seq"] for s in segments) == list(range(20))
    assert segments[0]["text"].startswith("رسالة")


async def test_claim_once_is_exclusive_under_concurrency(redis_client) -> None:
    store = SessionStore(redis_client, 60, 600)
    results = await asyncio.gather(*(store.claim_once("call_completed", "c4") for _ in range(25)))
    assert sum(results) == 1


async def test_pubsub_command_delivery(redis_client) -> None:
    store = SessionStore(redis_client, 60, 600)
    received: list[dict] = []

    async def listen() -> None:
        async for cmd in store.subscribe_commands("c5"):
            received.append(cmd)
            return

    task = asyncio.create_task(listen())
    await asyncio.sleep(0.2)
    assert await store.publish_command("c5", {"type": "call_disconnected"}) == 1
    await asyncio.wait_for(task, 3)
    assert received == [{"type": "call_disconnected"}]


async def test_outbox_fifo(redis_client) -> None:
    store = SessionStore(redis_client, 60, 600)
    for i in range(3):
        await store.push_outbox({"id": f"e{i}"})
    assert [(await store.pop_outbox())["id"] for _ in range(3)] == ["e0", "e1", "e2"]
    assert await store.pop_outbox() is None


async def test_dispatcher_falls_back_to_outbox_and_reconciles(redis_client) -> None:
    from app.core.exceptions import Component, DependencyUnavailable
    from app.events.service_bus import PostCallDispatcher

    class Flaky:
        def __init__(self) -> None:
            self.down = True
            self.sent: list[str] = []

        async def publish(self, event: dict) -> None:
            if self.down:
                raise DependencyUnavailable("eventgrid down", component=Component.EVENTGRID)
            self.sent.append(event["id"])

    store = SessionStore(redis_client, 60, 600)
    eg = Flaky()
    dispatcher = PostCallDispatcher(eg, None, store)
    dispatcher._policy = type(dispatcher._policy)(max_attempts=1)
    assert await dispatcher.dispatch({"id": "call-completed-x", "type": "t"}) == "outbox"
    eg.down = False
    assert await dispatcher.reconcile() == 1
    assert eg.sent == ["call-completed-x"]


async def test_session_manager_routes_command_across_replicas(redis_client) -> None:
    """A callback handled on replica B reaches the session owned by replica A via Redis."""
    from app.orchestrator.session_manager import SessionManager
    from app.telephony.call_transfer import TransferOutcome, TransferStatus, TransferWaiters
    from tests.conftest import make_settings

    store = SessionStore(redis_client, 60, 600)

    class _Deps:
        def __init__(self) -> None:
            self.store = store
            self.settings = make_settings()

    waiters_a = TransferWaiters()
    replica_a = SessionManager(_Deps(), waiters_a, 10)  # type: ignore[arg-type]
    replica_b = SessionManager(_Deps(), TransferWaiters(), 10)  # type: ignore[arg-type]
    listener = asyncio.create_task(replica_a.listen(redis_client))
    await asyncio.sleep(0.3)
    future = waiters_a.register("call-x", "transfer:call-x:1")
    outcome = TransferOutcome(TransferStatus.ACCEPTED, "transfer:call-x:1", 0, 0, "ok")
    assert await replica_b.resolve_transfer("call-x", outcome)
    assert (await asyncio.wait_for(future, 3)).status is TransferStatus.ACCEPTED
    listener.cancel()
    await asyncio.gather(listener, return_exceptions=True)
