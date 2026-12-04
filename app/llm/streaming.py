"""Streaming chat completions with incremental tool-call assembly.

``stream_chat`` yields a small, SDK-independent event vocabulary:

* :class:`TextDelta` – content tokens, as they arrive.
* :class:`ToolCallRequest` – a fully assembled tool call (arguments are streamed in fragments
  keyed by ``index``; we emit only once the stream finishes, with arguments JSON-validated).
* :class:`StreamDone` – finish reason + token usage (for cost monitoring).

Retry policy: a request is retried (bounded, with backoff) only if it failed *before* the
first event was yielded. Once text has been spoken, replaying the request would duplicate
speech, so mid-stream failures propagate to the conversation layer, which apologises and
recovers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.exceptions import AppError, Component, DependencyTimeout, classify_exception
from app.core.resilience import CircuitBreaker, RetryPolicy

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass(frozen=True, slots=True)
class StreamDone:
    finish_reason: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0


LlmEvent = TextDelta | ToolCallRequest | StreamDone


@dataclass
class _ToolAccumulator:
    id: str = ""
    name: str = ""
    args: list[str] = field(default_factory=list)


class ChatStreamer(Protocol):
    def stream_chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> AsyncGenerator[LlmEvent]: ...


class AzureChatStreamer:
    def __init__(
        self,
        client: Any,  # openai.AsyncAzureOpenAI
        deployment: str,
        temperature: float,
        max_output_tokens: int,
        first_token_timeout_s: float,
        idle_timeout_s: float,
        max_retries: int,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._deployment = deployment
        self._temperature = temperature
        self._max_tokens = max_output_tokens
        self._first_timeout = first_token_timeout_s
        self._idle_timeout = idle_timeout_s
        self._policy = RetryPolicy(max_attempts=max_retries + 1, base_delay_s=0.15, max_delay_s=1.0)
        self._breaker = breaker or CircuitBreaker(Component.LLM)

    async def _open(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Any:
        kwargs: dict[str, Any] = {
            "model": self._deployment,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self._temperature,
            "max_completion_tokens": self._max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            kwargs["parallel_tool_calls"] = False  # deterministic side-effect ordering
        return await self._client.chat.completions.create(**kwargs)

    async def stream_chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> AsyncGenerator[LlmEvent]:
        attempt = 0
        while True:
            attempt += 1
            self._breaker.before_call()
            emitted = False
            try:
                async with asyncio.timeout(self._first_timeout):
                    stream = await self._open(messages, tools)
                    iterator = stream.__aiter__()
                    first = await iterator.__anext__()
                tools_acc: dict[int, _ToolAccumulator] = {}
                finish: str | None = None
                usage = (0, 0)
                chunk: Any = first
                while True:
                    for ev in self._consume_chunk(chunk, tools_acc):
                        emitted = True
                        yield ev
                    if chunk.choices and chunk.choices[0].finish_reason:
                        finish = chunk.choices[0].finish_reason
                    if getattr(chunk, "usage", None):
                        usage = (chunk.usage.prompt_tokens or 0, chunk.usage.completion_tokens or 0)
                    try:
                        async with asyncio.timeout(self._idle_timeout):
                            chunk = await iterator.__anext__()
                    except StopAsyncIteration:
                        break
                for req in self._finalize_tools(tools_acc):
                    emitted = True
                    yield req
                self._breaker.record_success()
                yield StreamDone(finish_reason=finish, prompt_tokens=usage[0], completion_tokens=usage[1])
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err: AppError
                if isinstance(exc, TimeoutError):
                    err = DependencyTimeout("llm stream timeout", component=Component.LLM)
                    err.__cause__ = exc
                else:
                    err = classify_exception(exc, Component.LLM)
                self._breaker.record_failure(err)
                if emitted or not err.retryable or attempt >= self._policy.max_attempts:
                    raise err from exc
                delay = self._policy.backoff(attempt, getattr(err, "retry_after_s", None))
                logger.warning(
                    "llm request failed before first token; retrying",
                    extra={"attempt": attempt, "error": str(err), "delay_s": round(delay, 3)},
                )
                await asyncio.sleep(delay)

    @staticmethod
    def _consume_chunk(chunk: Any, tools_acc: dict[int, _ToolAccumulator]) -> list[LlmEvent]:
        out: list[LlmEvent] = []
        if not chunk.choices:
            return out
        delta = chunk.choices[0].delta
        if delta is None:
            return out
        if delta.content:
            out.append(TextDelta(delta.content))
        for tc in delta.tool_calls or []:
            acc = tools_acc.setdefault(tc.index, _ToolAccumulator())
            if tc.id:
                acc.id = tc.id
            if tc.function is not None:
                if tc.function.name:
                    acc.name += tc.function.name
                if tc.function.arguments:
                    acc.args.append(tc.function.arguments)
        return out

    @staticmethod
    def _finalize_tools(tools_acc: dict[int, _ToolAccumulator]) -> list[ToolCallRequest]:
        out: list[ToolCallRequest] = []
        for index in sorted(tools_acc):
            acc = tools_acc[index]
            raw = "".join(acc.args) or "{}"
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("arguments must be a JSON object")
                out.append(
                    ToolCallRequest(id=acc.id or f"call_{index}", name=acc.name, arguments=parsed, raw_arguments=raw)
                )
            except (json.JSONDecodeError, ValueError) as exc:
                out.append(
                    ToolCallRequest(
                        id=acc.id or f"call_{index}",
                        name=acc.name,
                        arguments={},
                        raw_arguments=raw,
                        parse_error=str(exc),
                    )
                )
        return out


async def complete_text(
    client: Any,
    deployment: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
) -> str:
    """Non-streaming completion for background work (summaries, analysis)."""
    kwargs: dict[str, Any] = {
        "model": deployment,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": 0.2,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    async with asyncio.timeout(timeout_s):
        response = await client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content if response.choices else None
    return content or ""
