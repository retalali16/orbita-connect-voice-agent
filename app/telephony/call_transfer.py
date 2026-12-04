"""Human handoff via ACS ``transfer_call_to_participant`` with confirmed outcomes.

Sequence (see docs/pipeline.md, "Human handoff"):

1. Orchestrator stops AI speech and decides to hand off (LLM tool call or escalation policy).
2. Handoff context (summary, facts, redacted transcript link) is written to Redis
   (``call:{id}:handoff``) for the agent desktop screen-pop and persisted to SQL/Blob.
3. ``transfer_call_to_participant`` is requested with an ``operation_context`` and the call id in
   custom SIP/VoIP headers so the receiving system can correlate the screen-pop.
4. The coordinator waits for ``CallTransferAccepted`` / ``CallTransferFailed`` (or
   ``CallDisconnected``) with a timeout. ACS callbacks can land on any replica; a replica that
   does not own the waiter forwards the result through the call's Redis command channel.

The caller is told the transfer succeeded only after ``CallTransferAccepted`` – and in
practice after that event the AI leg is gone, so nothing more is said.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from app.core.exceptions import AppError, ConfigurationError

logger = logging.getLogger(__name__)


class TransferStatus(StrEnum):
    ACCEPTED = "accepted"
    FAILED = "failed"
    TIMEOUT = "timeout"
    DISCONNECTED = "disconnected"
    NOT_CONFIGURED = "not_configured"
    REJECTED = "rejected"  # ACS refused the request (invalid destination, bad state)


@dataclass(frozen=True, slots=True)
class TransferOutcome:
    status: TransferStatus
    operation_context: str
    result_code: int | None = None
    sub_code: int | None = None
    message: str = ""

    @property
    def succeeded(self) -> bool:
        return self.status is TransferStatus.ACCEPTED


class TransferWaiters:
    """Process-local registry of pending transfer futures keyed by operation context."""

    def __init__(self) -> None:
        self._waiters: dict[str, asyncio.Future[TransferOutcome]] = {}
        self._by_call: dict[str, str] = {}

    def register(self, call_id: str, operation_context: str) -> asyncio.Future[TransferOutcome]:
        future: asyncio.Future[TransferOutcome] = asyncio.get_running_loop().create_future()
        self._waiters[operation_context] = future
        self._by_call[call_id] = operation_context
        return future

    def resolve(self, outcome: TransferOutcome) -> bool:
        future = self._waiters.pop(outcome.operation_context, None)
        if future is None:
            return False
        for call_id, ctx in list(self._by_call.items()):
            if ctx == outcome.operation_context:
                del self._by_call[call_id]
        if not future.done():
            future.set_result(outcome)
        return True

    def resolve_call_disconnected(self, call_id: str) -> bool:
        ctx = self._by_call.get(call_id)
        if ctx is None:
            return False
        return self.resolve(TransferOutcome(TransferStatus.DISCONNECTED, ctx, message="caller disconnected"))

    def discard(self, operation_context: str) -> None:
        future = self._waiters.pop(operation_context, None)
        if future is not None and not future.done():
            future.cancel()
        for call_id, ctx in list(self._by_call.items()):
            if ctx == operation_context:
                del self._by_call[call_id]


class TransferExecutor(Protocol):
    async def transfer(
        self,
        call_connection_id: str,
        call_id: str,
        operation_context: str,
        context_headers: dict[str, str] | None = None,
    ) -> None: ...


class TransferCoordinator:
    def __init__(self, executor: TransferExecutor | None, waiters: TransferWaiters, timeout_s: float) -> None:
        self._executor = executor
        self._waiters = waiters
        self._timeout = timeout_s

    @staticmethod
    def new_operation_context(call_id: str) -> str:
        return f"transfer:{call_id}:{uuid.uuid4().hex[:12]}"

    async def execute(
        self, call_id: str, call_connection_id: str, operation_context: str, headers: dict[str, str] | None = None
    ) -> TransferOutcome:
        if self._executor is None:
            return TransferOutcome(TransferStatus.NOT_CONFIGURED, operation_context, message="ACS not configured")
        future = self._waiters.register(call_id, operation_context)
        try:
            await self._executor.transfer(call_connection_id, call_id, operation_context, headers)
        except ConfigurationError as exc:
            self._waiters.discard(operation_context)
            return TransferOutcome(TransferStatus.NOT_CONFIGURED, operation_context, message=str(exc))
        except AppError as exc:
            self._waiters.discard(operation_context)
            logger.error("transfer request rejected by ACS", extra={"error": str(exc)})
            return TransferOutcome(TransferStatus.REJECTED, operation_context, message=str(exc))
        try:
            async with asyncio.timeout(self._timeout):
                return await future
        except TimeoutError:
            self._waiters.discard(operation_context)
            logger.error("transfer outcome not received in time", extra={"timeout_s": self._timeout})
            return TransferOutcome(TransferStatus.TIMEOUT, operation_context, message="no transfer result event")
