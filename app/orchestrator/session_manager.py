"""Process-wide session registry and cross-replica command routing.

ACS delivers the media WebSocket and the HTTP callbacks for the same call independently, so
they can land on different replicas. The replica that accepted the WebSocket *owns* the live
session. Callbacks received elsewhere are forwarded through Redis pub/sub
(``call:{id}:commands``); each replica runs a single pattern subscription and delivers
commands to the sessions it owns. Transfer results are resolved against this replica's
:class:`TransferWaiters` or forwarded the same way.

The ``_sessions`` dict holds only live handles (sessions whose socket this process serves);
all shared call state lives in Redis.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any

from app.core.exceptions import AppError, NotFound
from app.orchestrator.engine import CallInfo, CallSession, SessionDeps
from app.telephony.call_transfer import TransferOutcome, TransferStatus, TransferWaiters
from app.telephony.websocket_bridge import MediaTransport

logger = logging.getLogger(__name__)


class SessionManager:
    def __init__(self, deps: SessionDeps, waiters: TransferWaiters, capacity: int) -> None:
        self.deps = deps
        self.waiters = waiters
        self.capacity = capacity
        self._sessions: dict[str, CallSession] = {}
        self._draining = False
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def active(self) -> int:
        return len(self._sessions)

    @property
    def at_capacity(self) -> bool:
        return self._draining or len(self._sessions) >= self.capacity

    def snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "call_id": cid,
                "state": s.state.state.value,
                "turns": s.turns.turn_id,
                "barge_ins": len(s.interruptions.records),
            }
            for cid, s in self._sessions.items()
        ]

    async def load_call_info(self, call_id: str) -> CallInfo:
        store = self.deps.store
        if store is None:
            raise NotFound("session store unavailable")
        data = await store.get_session(call_id)
        if not data:
            raise NotFound(f"no session for call {call_id}")
        started = data.get("started_at")
        return CallInfo(
            call_id=call_id,
            call_connection_id=data.get("call_connection_id") or None,
            correlation_id=data.get("correlation_id") or None,
            caller_id_hash=data.get("caller_id_hash") or None,
            caller_phone_hash=data.get("caller_phone_hash") or None,
            caller_phone_masked=data.get("caller_phone_masked") or None,
            caller_phone_enc=data.get("caller_phone_enc") or None,
            started_at=datetime.fromisoformat(started) if started else datetime.now(UTC),
        )

    async def run_session(self, call_id: str, transport: MediaTransport) -> None:
        if call_id in self._sessions:
            raise AppError(f"call {call_id} already has a live media session on this replica")
        info = await self.load_call_info(call_id)
        session = CallSession(info, self.deps, transport)
        self._sessions[call_id] = session
        self._idle.clear()
        if self.deps.store is not None:
            try:
                await self.deps.store.update_session(
                    call_id, {"owner_replica": self.deps.replica, "media": "connected"}
                )
            except Exception as exc:  # noqa: BLE001 - ownership marker is advisory
                logger.warning("could not record session owner", extra={"error": repr(exc)})
        try:
            await session.run()
        finally:
            self._sessions.pop(call_id, None)
            if not self._sessions:
                self._idle.set()

    # ------------------------------------------------------------------ routing

    async def send_command(self, call_id: str, command: dict[str, Any]) -> bool:
        """Deliver locally if this replica owns the call, otherwise publish via Redis."""
        local = self._sessions.get(call_id)
        if local is not None:
            local.handle_command(command)
            return True
        if self.deps.store is None:
            return False
        return await self.deps.store.publish_command(call_id, command) > 0

    async def resolve_transfer(self, call_id: str, outcome: TransferOutcome) -> bool:
        if self.waiters.resolve(outcome):
            return True
        if self.deps.store is None:
            return False
        command = {
            "type": "transfer_result",
            "status": outcome.status.value,
            "operation_context": outcome.operation_context,
            "result_code": outcome.result_code,
            "sub_code": outcome.sub_code,
            "message": outcome.message,
        }
        return await self.deps.store.publish_command(call_id, command) > 0

    def _deliver(self, call_id: str, command: dict[str, Any]) -> None:
        if command.get("type") == "transfer_result":
            self.waiters.resolve(
                TransferOutcome(
                    TransferStatus(command["status"]),
                    command["operation_context"],
                    command.get("result_code"),
                    command.get("sub_code"),
                    command.get("message", ""),
                )
            )
            return
        session = self._sessions.get(call_id)
        if session is not None:
            if command.get("type") == "call_disconnected":
                self.waiters.resolve_call_disconnected(call_id)
            session.handle_command(command)

    async def listen(self, redis_client: Any) -> None:
        """One pattern subscription per replica for all session commands."""
        while True:
            pubsub = redis_client.pubsub(ignore_subscribe_messages=True)
            try:
                await pubsub.psubscribe("call:*:commands")
                while True:
                    message = await pubsub.get_message(timeout=5.0)
                    if message is None:
                        continue
                    channel = str(message.get("channel", ""))
                    call_id = channel.split(":")[1] if channel.count(":") >= 2 else ""
                    try:
                        self._deliver(call_id, json.loads(message["data"]))
                    except (json.JSONDecodeError, KeyError, ValueError) as exc:
                        logger.warning("bad session command", extra={"error": repr(exc)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - Redis outage: resubscribe after a pause
                logger.error("command listener failed; resubscribing", extra={"error": repr(exc)})
                await asyncio.sleep(2.0)
            finally:
                try:
                    await pubsub.aclose()
                except Exception:  # noqa: BLE001 - connection may already be gone
                    logger.debug("pubsub close failed")

    async def drain(self, timeout_s: float = 30.0) -> None:
        """Stop taking new calls and give live calls time to finish (SIGTERM / scale-in)."""
        self._draining = True
        if not self._sessions:
            return
        logger.info("draining live sessions", extra={"count": len(self._sessions)})
        try:
            async with asyncio.timeout(timeout_s):
                await self._idle.wait()
        except TimeoutError:
            for session in list(self._sessions.values()):
                session.end("replica_shutdown")
