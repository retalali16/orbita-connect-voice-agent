"""Call control plane: answering incoming calls and reacting to ACS callback events.

Incoming call (Event Grid ``Microsoft.Communication.IncomingCall``):
    dedupe (Event Grid retries) -> create Redis session (so the media WebSocket, which may land
    on any replica, can load it) -> SQL call row -> ``answer_call`` with bidirectional media
    streaming -> map ``callConnectionId`` -> call id.

Callbacks (ACS mid-call events): deduped by event id, then
    CallConnected            -> session status, optional recording start
    CallDisconnected         -> end the live session (wherever it runs); safety-net post-call dispatch
    CallTransferAccepted/Failed -> resolve the pending transfer (wherever it waits)
    MediaStreamingFailed     -> end the live session (it cannot hear or speak)
    AnswerFailed             -> mark failed
    RecordingStateChanged    -> record recording id/state
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from app.core.exceptions import AppError
from app.core.lifecycle import Container
from app.core.pii_crypto import pii_encryptor
from app.database.repositories.calls import hash_identifier, hash_phone, mask_phone
from app.events.event_handlers import AcsCallbackEvent, IncomingCall
from app.telephony.demo_guard import apply_demo_limits
from app.telephony.call_transfer import TransferOutcome, TransferStatus

logger = logging.getLogger(__name__)

POST_CALL_SAFETY_NET_S = 20.0


class CallControl:
    def __init__(self, container: Container) -> None:
        self.c = container
        self._tasks: set[asyncio.Task[Any]] = set()

    def _spawn(self, coro: Any, name: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------------ incoming

    async def answer_incoming(self, call: IncomingCall) -> str | None:
        c = self.c
        if c.acs is None or c.store is None:
            logger.error("cannot answer: ACS or Redis not configured", extra={"missing": c.missing.get("acs")})
            return None
        dedupe_key = call.event_id or call.correlation_id or call.incoming_call_context[-64:]
        if not await c.store.claim_once("incoming", dedupe_key, ttl_s=600):
            logger.info("duplicate IncomingCall delivery ignored")
            return None
        call_id = str(uuid.uuid4())
        pepper_secret = c.settings.security.phone_hash_pepper
        pepper = pepper_secret.get_secret_value().encode() if pepper_secret else b""
        phone_hash = hash_phone(call.caller_phone, pepper) if call.caller_phone and pepper else ""
        # The ACS raw id of a PSTN caller is "4:+<number>": only its HMAC is stored.
        raw_id_hash = hash_identifier(call.caller_raw_id, pepper) if call.caller_raw_id and pepper else ""
        masked = mask_phone(call.caller_phone) if call.caller_phone else ""
        # Encrypted (never plain) so a new customer can be registered with a call-back number.
        encrypt = pii_encryptor(c.settings.security.pii_encryption_key)
        phone_enc = encrypt(call.caller_phone, "contact_phone") if encrypt and call.caller_phone else ""
        started = datetime.now(UTC)
        await c.store.create_session(
            call_id,
            {
                "state": "idle",
                "status": "answering",
                "started_at": started.isoformat(),
                "correlation_id": call.correlation_id or "",
                "server_call_id": call.server_call_id or "",
                "caller_id_hash": raw_id_hash,
                "caller_phone_hash": phone_hash,
                "caller_phone_masked": masked,
                "caller_phone_enc": phone_enc,
            },
        )
        if c.db is not None:
            from app.database.models import Call
            from app.database.repositories.calls import CallRepository

            await CallRepository(c.db).create(
                Call(
                    id=call_id,
                    correlation_id=call.correlation_id,
                    server_call_id=call.server_call_id,
                    caller_phone_hash=phone_hash or None,
                    caller_phone_masked=masked or None,
                    started_at=started,
                )
            )
        try:
            result = await c.acs.answer(call.incoming_call_context, call_id)
        except AppError as exc:
            logger.error("answer_call failed", extra={"error": str(exc)})
            await c.store.update_session(call_id, {"status": "answer_failed"})
            await c.store.release_claim("incoming", dedupe_key)  # allow Event Grid's retry to try again
            raise
        await c.store.update_session(call_id, {"status": "answered", "call_connection_id": result.call_connection_id})
        await c.store.map_connection(result.call_connection_id, call_id)
        if c.db is not None:
            from app.database.repositories.calls import CallRepository

            await CallRepository(c.db).update(call_id, call_connection_id=result.call_connection_id)
        logger.info("call answered", extra={"call_id": call_id, "call_connection_id": result.call_connection_id})
        await apply_demo_limits(c, call.caller_raw_id, call_id, result.call_connection_id, self._spawn)
        return call_id

    # ------------------------------------------------------------------ callbacks

    async def handle_callback(self, call_id: str, event: AcsCallbackEvent) -> None:
        c = self.c
        assert c.store is not None and c.sessions is not None
        if event.id and not await c.store.claim_once("callback", event.id, ttl_s=3600):
            return
        etype = event.type
        logger.info("acs event type=%s result_code=%s", etype, event.result_code)
        if etype == "CallConnected":
            await c.store.update_session(call_id, {"status": "connected"})
            if c.settings.acs.recording_enabled and c.acs is not None and event.call_connection_id:
                self._spawn(self._start_recording(call_id, event.call_connection_id), f"rec-{call_id[:8]}")
        elif etype == "CallDisconnected":
            await c.store.update_session(call_id, {"status": "disconnected"})
            delivered = await c.sessions.send_command(
                call_id, {"type": "call_disconnected", "reason": "caller_hung_up"}
            )
            if not delivered:
                c.sessions.waiters.resolve_call_disconnected(call_id)
            self._spawn(self._post_call_safety_net(call_id), f"postcall-{call_id[:8]}")
        elif etype in ("CallTransferAccepted", "CallTransferFailed") and event.operation_context:
            status = TransferStatus.ACCEPTED if etype == "CallTransferAccepted" else TransferStatus.FAILED
            outcome = TransferOutcome(
                status, event.operation_context, event.result_code, event.result_sub_code, event.result_message or ""
            )
            if not await c.sessions.resolve_transfer(call_id, outcome):
                logger.warning(
                    "transfer result had no waiter (timed out or replica gone)",
                    extra={"operation_context": event.operation_context},
                )
        elif etype == "MediaStreamingFailed":
            logger.error(
                "media streaming failed code=%s sub_code=%s message=%s",
                event.result_code,
                event.result_sub_code,
                event.result_message,
            )
            await c.sessions.send_command(call_id, {"type": "media_failed"})
            if c.acs is not None and event.call_connection_id:
                await c.acs.hang_up(event.call_connection_id)  # never leave the caller in dead air
        elif etype in ("AnswerFailed", "CreateCallFailed"):
            await c.store.update_session(call_id, {"status": "failed", "end_reason": etype})
            self._spawn(self._post_call_safety_net(call_id, delay_s=0.0), f"postcall-{call_id[:8]}")
        elif etype == "RecordingStateChanged":
            await c.store.update_session(
                call_id,
                {
                    "recording_state": str(event.data.get("state", "")),
                    "recording_id": str(event.data.get("recordingId", "")),
                },
            )
        else:
            logger.debug("unhandled acs event", extra={"event_type": etype})

    async def _start_recording(self, call_id: str, call_connection_id: str) -> None:
        assert self.c.acs is not None and self.c.store is not None
        try:
            recording_id = await self.c.acs.start_recording(call_connection_id, call_id)
            await self.c.store.update_session(call_id, {"recording_id": recording_id})
        except AppError as exc:
            logger.error("start recording failed", extra={"error": str(exc)})

    async def _post_call_safety_net(self, call_id: str, delay_s: float = POST_CALL_SAFETY_NET_S) -> None:
        """If no media session finalized this call (it never connected, or its replica died),
        dispatch the post-call event ourselves. ``claim_once`` makes this and the session's own
        dispatch mutually exclusive."""
        await asyncio.sleep(delay_s)
        c = self.c
        if c.store is None or c.dispatcher is None:
            return
        try:
            if not await c.store.claim_once("call_completed", call_id):
                return
            from app.events.event_grid import call_completed_event

            session = await c.store.get_session(call_id)
            event = call_completed_event(
                c.settings.messaging.event_source,
                call_id,
                {
                    "call_connection_id": session.get("call_connection_id"),
                    "started_at": session.get("started_at"),
                    "ended_at": datetime.now(UTC).isoformat(),
                    "end_reason": session.get("end_reason") or "caller_hung_up",
                    "customer_id": session.get("customer_id"),
                    "language": None,
                    "transferred": False,
                    "dispatched_by": "safety_net",
                },
            )
            await c.dispatcher.dispatch(event)
            logger.warning("post-call dispatched by safety net (no session finalized this call)")
        except Exception as exc:  # noqa: BLE001 - background safety net; failures are logged
            logger.error("post-call safety net failed", extra={"error": repr(exc)})

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
