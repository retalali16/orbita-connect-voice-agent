"""Publishes post-call events to an Event Grid custom topic (CloudEvents 1.0 schema).

The topic's subscription delivers to the Service Bus ``post-call`` queue (see infra/bicep), where
Azure Functions consume it. Event ids are deterministic per call (``call-completed-{call_id}``)
so re-publication is de-duplicated by Service Bus duplicate detection and by the consumer's
processed-event ledger.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from azure.core.credentials import AzureKeyCredential
from azure.core.messaging import CloudEvent
from azure.eventgrid.aio import EventGridPublisherClient

from app.core.config import MessagingSettings
from app.core.exceptions import Component, ConfigurationError, classify_exception

if TYPE_CHECKING:
    from azure.core.credentials_async import AsyncTokenCredential

CALL_COMPLETED = "CallCenter.Call.Completed"


def call_completed_event(source: str, call_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """CloudEvent as a plain dict (also the Service Bus message body for the direct fallback)."""
    return {
        "specversion": "1.0",
        "id": f"call-completed-{call_id}",
        "source": source,
        "type": CALL_COMPLETED,
        "subject": f"calls/{call_id}",
        "time": datetime.now(UTC).isoformat(),
        "datacontenttype": "application/json",
        "data": {"call_id": call_id, **data},
    }


class EventGridPublisher:
    def __init__(self, settings: MessagingSettings, credential: AsyncTokenCredential | None) -> None:
        if not settings.eventgrid_topic_endpoint:
            raise ConfigurationError("MESSAGING_EVENTGRID_TOPIC_ENDPOINT not set", component=Component.EVENTGRID)
        cred: Any
        if settings.eventgrid_topic_key is not None:
            cred = AzureKeyCredential(settings.eventgrid_topic_key.get_secret_value())
        elif credential is not None:
            cred = credential
        else:
            raise ConfigurationError("Event Grid needs a topic key or managed identity", component=Component.EVENTGRID)
        self._client = EventGridPublisherClient(settings.eventgrid_topic_endpoint, cred)

    async def publish(self, event: dict[str, Any]) -> None:
        cloud_event = CloudEvent(
            source=event["source"],
            type=event["type"],
            id=event["id"],
            subject=event.get("subject"),
            data=event["data"],
            datacontenttype="application/json",
        )
        try:
            await self._client.send(cloud_event)
        except Exception as exc:
            raise classify_exception(exc, Component.EVENTGRID) from exc

    async def close(self) -> None:
        await self._client.close()
