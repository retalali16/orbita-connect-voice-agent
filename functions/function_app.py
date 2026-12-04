"""Azure Functions (Python v2 programming model): post-call pipeline consumers.

    Event Grid (custom topic: CallCenter.Call.Completed;
                ACS system topic: RecordingFileStatusUpdated)
        -> Service Bus queue ``post-call`` (duplicate detection, maxDeliveryCount=10)
        -> post_call_processor          (this file)
        -> post-call/$deadletterqueue   -> post_call_dead_letter (persists for replay + alerts)

Retries: an exception abandons the message; Service Bus redelivers it (with lock/back-off)
until ``maxDeliveryCount`` and then dead-letters it. ``delivery_count`` is used to switch the
LLM analysis to its deterministic fallback on the last attempt.

The shared ``app`` package (workers, repositories, storage) is copied next to this file at
build time by ``scripts/build_functions.sh`` so the Functions host and the orchestrator run
exactly the same business logic.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import azure.functions as func

from app.core.exceptions import AppError, PermanentError

app = func.FunctionApp()
logger = logging.getLogger("post_call_function")

_deps: dict[str, Any] = {}  # built once per worker process
MAX_DELIVERY_COUNT = int(os.environ.get("POST_CALL_MAX_DELIVERY_COUNT", "10"))


async def _get_processor() -> Any:
    """Build dependencies once per worker process (connection pools are reused across invocations)."""
    if "processor" in _deps:
        return _deps["processor"]
    from azure.identity.aio import DefaultAzureCredential

    from app.cache.redis_client import build_redis
    from app.cache.session_store import SessionStore
    from app.core.config import get_settings
    from app.database.connection import Database
    from app.database.repositories.calls import CallRepository, CustomerRepository
    from app.database.repositories.post_call import PostCallRepository
    from app.database.repositories.tickets import TicketRepository
    from app.llm.client import build_azure_openai_client
    from app.storage.blob_client import BlobStore
    from app.storage.storage_service import CallArtifactStorage
    from app.workers.post_call import PostCallProcessor

    settings = get_settings()
    credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
    db = Database(settings.sql, credential)
    await db.start()
    redis_client = build_redis(settings.redis, credential, settings.redis.entra_principal_id)
    store = SessionStore(redis_client, settings.redis.session_ttl_s, settings.redis.memory_ttl_s)
    artifacts = None
    if settings.blob.account_url or settings.blob.connection_string:
        artifacts = CallArtifactStorage(BlobStore(settings.blob, credential))
    llm = None
    if settings.openai.endpoint:
        llm = build_azure_openai_client(
            settings.openai.endpoint, settings.openai.api_key, settings.openai.api_version, credential, timeout_s=60.0
        )
    acs = None
    if settings.acs.connection_string or settings.acs.endpoint:
        from app.telephony.call_automation import AcsCallAutomation

        acs = AcsCallAutomation(settings, credential)
    ledger = PostCallRepository(db)
    _deps["ledger"] = ledger
    _deps["processor"] = PostCallProcessor(
        store=store,
        calls=CallRepository(db),
        customers=CustomerRepository(db),
        tickets=TicketRepository(db),
        ledger=ledger,
        artifacts=artifacts,
        llm_client=llm,
        summary_deployment=settings.openai.summary_deployment or settings.openai.chat_deployment,
        acs=acs,
    )
    return _deps["processor"]


def _parse(msg: func.ServiceBusMessage) -> dict[str, Any]:
    body = msg.get_body().decode("utf-8")
    payload = json.loads(body)
    # Event Grid -> Service Bus delivers one event per message; tolerate a single-item array.
    if isinstance(payload, list):
        if len(payload) != 1:
            raise PermanentError(f"expected one event per message, got {len(payload)}")
        payload = payload[0]
    if not isinstance(payload, dict):
        raise PermanentError("message body is not an event object")
    return payload


@app.service_bus_queue_trigger(arg_name="msg", queue_name="%POST_CALL_QUEUE%", connection="ServiceBusConnection")
async def post_call_processor(msg: func.ServiceBusMessage) -> None:
    delivery = msg.delivery_count or 1
    try:
        event = _parse(msg)
    except (json.JSONDecodeError, UnicodeDecodeError, PermanentError) as exc:
        # Malformed messages can never succeed: let them reach the DLQ immediately by raising
        # on every delivery (logged once per attempt with the message id for triage).
        logger.error("unparseable post-call message", extra={"message_id": msg.message_id, "error": repr(exc)})
        raise
    processor = await _get_processor()
    try:
        result = await processor.process(event, final_attempt=delivery >= MAX_DELIVERY_COUNT)
    except AppError as exc:
        logger.error(
            "post-call processing failed",
            extra={
                "message_id": msg.message_id,
                "event_id": event.get("id"),
                "delivery_count": delivery,
                "retryable": exc.retryable,
                "error": str(exc),
            },
        )
        raise  # abandon -> redelivery -> DLQ after maxDeliveryCount
    logger.info(
        "post-call event handled", extra={"event_id": event.get("id"), "result": result, "delivery_count": delivery}
    )


@app.service_bus_queue_trigger(
    arg_name="msg", queue_name="%POST_CALL_QUEUE%/$deadletterqueue", connection="ServiceBusConnection"
)
async def post_call_dead_letter(msg: func.ServiceBusMessage) -> None:
    """Persist dead-lettered events for operator replay; raise an error log for alerting."""
    await _get_processor()
    body = msg.get_body().decode("utf-8", errors="replace")
    reason = msg.dead_letter_reason or "unknown"
    logger.error(
        "post-call event dead-lettered",
        extra={"message_id": msg.message_id, "reason": reason, "description": msg.dead_letter_error_description},
    )
    await _deps["ledger"].record_dead_letter(
        "post-call", msg.message_id, f"{reason}: {msg.dead_letter_error_description}", body
    )
