"""Tool registry: schemas for the LLM, argument validation, timeouts, auditing.

Tools never raise into the conversation loop. Every outcome – success, validation error,
timeout, dependency failure – becomes a JSON result the LLM can reason about ("the ticket
system is unavailable"), and is recorded as a ``ToolExecution`` (arguments redacted).

``side_effect=True`` tools (create_ticket, handoff) are executed by the orchestrator as
*durable* tasks shielded from barge-in cancellation: once a ticket insert has started, an
interruption must not leave the caller unsure whether it happened. Their results are always
reconciled into the conversation history.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from app.core.exceptions import AppError, Component, classify_exception
from app.core.security import redact_pii
from app.core.telemetry import Metric, metrics
from app.llm.streaming import ToolCallRequest

if TYPE_CHECKING:
    from app.tools.context import ToolContext

logger = logging.getLogger(__name__)

Handler = Callable[[BaseModel, "ToolContext"], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: type[BaseModel]
    handler: Handler
    timeout_s: float = 3.0
    side_effect: bool = False

    def schema(self) -> dict[str, Any]:
        params = self.params.model_json_schema()
        params.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    payload: dict[str, Any]
    latency_ms: float
    status: str = "success"
    arguments_redacted: dict[str, Any] = field(default_factory=dict)

    def content(self) -> str:
        return json.dumps(self.payload, ensure_ascii=False, default=str)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name} already registered")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    async def execute(self, call: ToolCallRequest, ctx: ToolContext) -> ToolResult:
        started = time.perf_counter()
        redacted_args = json.loads(redact_pii(json.dumps(call.arguments, ensure_ascii=False)))

        def done(ok: bool, payload: dict[str, Any], status: str) -> ToolResult:
            latency = (time.perf_counter() - started) * 1000.0
            metrics.observe(Metric.TOOL_EXECUTION, latency, tool=call.name, status=status)
            return ToolResult(call.id, call.name, ok, payload, latency, status, redacted_args)

        spec = self._tools.get(call.name)
        if spec is None:
            return done(False, {"error": f"unknown tool '{call.name}'"}, "error")
        if call.parse_error:
            return done(False, {"error": "arguments were not valid JSON", "detail": call.parse_error}, "error")
        try:
            params = spec.params.model_validate(call.arguments)
        except ValidationError as exc:
            problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
            return done(False, {"error": "invalid arguments", "problems": problems}, "error")
        try:
            async with asyncio.timeout(spec.timeout_s):
                payload = await spec.handler(params, ctx)
            return done(True, payload, "success")
        except TimeoutError:
            logger.warning("tool timed out", extra={"tool": call.name, "timeout_s": spec.timeout_s})
            return done(False, {"error": "the system did not respond in time", "retryable": True}, "timeout")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # converted into a result the LLM can act on
            err = exc if isinstance(exc, AppError) else classify_exception(exc, Component.TOOL)
            logger.error(
                "tool failed", extra={"tool": call.name, "error": str(err)}, exc_info=not isinstance(exc, AppError)
            )
            return done(False, {"error": "the system is temporarily unavailable", "retryable": err.retryable}, "error")
