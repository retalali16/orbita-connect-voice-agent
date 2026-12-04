"""Service Bus sender (direct fallback path) and the reliable post-call dispatcher.

Dispatch chain for a ``CallCompleted`` event, each step only if the previous failed:

1. Event Grid custom topic (normal path; Event Grid retries delivery to Service Bus).
2. Direct send to the Service Bus queue (same CloudEvent body, ``message_id`` = event id so
   duplicate detection collapses double publication).
3. Redis outbox list, drained by :meth:`PostCallDispatcher.reconcile` on every replica.

Nothing in this chain runs on the live-call path: it is triggered after the call ended.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any, Protocol

from azure.servicebus import ServiceBusMessage
from azure.servicebus.aio import ServiceBusClient

from app.core.config import MessagingSettings
from app.core.exceptions import AppError, Component, ConfigurationError, classify_exception
from app.core.resilience import RetryPolicy, retry_async

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential

    from app.cache.session_store import SessionStore

logger = logging.getLogger(__name__)


class ServiceBusPublisher:
    def __init__(self, settings: MessagingSettings, credential: AsyncTokenCredential | None) -> None:
        if settings.servicebus_connection_string is not None:
            self._client = ServiceBusClient.from_connection_string(
                settings.servicebus_connection_string.get_secret_value()
            )
        elif settings.servicebus_namespace and credential is not None:
            self._client = ServiceBusClient(settings.servicebus_namespace, credential)
        else:
            raise ConfigurationError(
                "Service Bus namespace/connection string not configured", component=Component.SERVICEBUS
            )
        self._queue = settings.post_call_queue

    async def send(self, event: dict[str, Any]) -> None:
        message = ServiceBusMessage(
            json.dumps(event, ensure_ascii=False),
            message_id=event["id"],
            content_type="application/cloudevents+json",
            subject=event["type"],
            application_properties={"source": "direct"},
        )
        try:
            async with self._client.get_queue_sender(self._queue) as sender:
                await sender.send_messages(message)
        except Exception as exc:
            raise classify_exception(exc, Component.SERVICEBUS) from exc

    async def close(self) -> None:
        await self._client.close()


class _Publisher(Protocol):
    async def publish(self, event: dict[str, Any]) -> None: ...


class _Sender(Protocol):
    async def send(self, event: dict[str, Any]) -> None: ...


class PostCallDispatcher:
    def __init__(self, event_grid: _Publisher | None, service_bus: _Sender | None, store: SessionStore) -> None:
        self._eg = event_grid
        self._sb = service_bus
        self._store = store
        self._policy = RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=4.0, attempt_timeout_s=10.0)

    async def dispatch(self, event: dict[str, Any]) -> str:
        """Returns the path that accepted the event: 'eventgrid', 'servicebus' or 'outbox'."""
        if self._eg is not None:
            eg = self._eg
            try:
                await retry_async(
                    lambda: eg.publish(event),
                    component=Component.EVENTGRID,
                    policy=self._policy,
                    op_name="eventgrid.publish",
                )
                return "eventgrid"
            except AppError as exc:
                logger.error("event grid publish failed; falling back to service bus", extra={"error": str(exc)})
        if self._sb is not None:
            sb = self._sb
            try:
                await retry_async(
                    lambda: sb.send(event),
                    component=Component.SERVICEBUS,
                    policy=self._policy,
                    op_name="servicebus.send",
                )
                return "servicebus"
            except AppError as exc:
                logger.error("service bus send failed; writing to outbox: %s", exc)
        await self._store.push_outbox(event)
        return "outbox"

    async def reconcile(self, max_items: int = 50) -> int:
        """Re-dispatch outbox events; stops at the first event that still cannot be sent."""
        sent = 0
        for _ in range(max_items):
            event = await self._store.pop_outbox()
            if event is None:
                break
            path = await self.dispatch(event)
            if path == "outbox":
                break  # dispatch() already re-queued it; dependencies are still down
            sent += 1
        return sent

    async def run_reconciler(self, interval_s: float = 30.0) -> None:
        while True:
            await asyncio.sleep(interval_s)
            try:
                count = await self.reconcile()
                if count:
                    logger.info("outbox events re-dispatched", extra={"count": count})
            except AppError as exc:
                logger.warning("outbox reconcile failed", extra={"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - reconciler must keep running; Redis errors are redis.*
                logger.warning(
                    "outbox reconcile failed", extra={"error": repr(classify_exception(exc, Component.REDIS))}
                )
