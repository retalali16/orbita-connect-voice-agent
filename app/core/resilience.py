"""Retry with exponential backoff + full jitter, and an async-safe circuit breaker.

Retries are only applied to operations that are safe to repeat (idempotent reads, idempotent
writes guarded by idempotency keys, or LLM requests that have not yet emitted output).
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum

from app.core.exceptions import (
    AppError,
    Component,
    DependencyUnavailable,
    ThrottledError,
    classify_exception,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.1
    max_delay_s: float = 2.0
    attempt_timeout_s: float | None = None

    def backoff(self, attempt: int, retry_after_s: float | None = None) -> float:
        """Full-jitter exponential backoff (AWS architecture blog), honouring Retry-After."""
        ceiling = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        delay = random.uniform(0, ceiling)  # noqa: S311 - jitter, not crypto
        if retry_after_s is not None:
            delay = max(delay, min(retry_after_s, self.max_delay_s * 4))
        return delay


async def retry_async[T](
    operation: Callable[[], Awaitable[T]],
    *,
    component: Component,
    policy: RetryPolicy | None = None,
    breaker: CircuitBreaker | None = None,
    op_name: str = "operation",
) -> T:
    """Run ``operation`` with bounded retries. Raises the classified :class:`AppError`."""
    policy = policy or RetryPolicy()
    last: AppError | None = None
    for attempt in range(1, policy.max_attempts + 1):
        if breaker is not None:
            breaker.before_call()
        try:
            if policy.attempt_timeout_s is not None:
                async with asyncio.timeout(policy.attempt_timeout_s):
                    result = await operation()
            else:
                result = await operation()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # classified below; non-retryable errors propagate
            err = classify_exception(exc, component)
            if breaker is not None:
                breaker.record_failure(err)
            last = err
            if not err.retryable or attempt == policy.max_attempts:
                raise err from exc
            retry_after = err.retry_after_s if isinstance(err, ThrottledError) else None
            delay = policy.backoff(attempt, retry_after)
            logger.warning(
                "retrying %s after error",
                op_name,
                extra={"component": str(component), "attempt": attempt, "delay_s": round(delay, 3), "error": str(err)},
            )
            await asyncio.sleep(delay)
        else:
            if breaker is not None:
                breaker.record_success()
            return result
    assert last is not None  # loop always returns or raises
    raise last


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Consecutive-failure circuit breaker.

    Runs on a single event loop, so plain attribute updates are atomic with respect to other
    coroutines (no awaits between read and write).
    """

    def __init__(self, component: Component, failure_threshold: int = 5, reset_timeout_s: float = 15.0) -> None:
        self.component = component
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._failures = 0
        self._opened_at = 0.0
        self._state = BreakerState.CLOSED
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and time.monotonic() - self._opened_at >= self.reset_timeout_s:
            self._state = BreakerState.HALF_OPEN
            self._half_open_probe_in_flight = False
        return self._state

    def before_call(self) -> None:
        state = self.state
        if state is BreakerState.OPEN:
            raise DependencyUnavailable("circuit open", component=self.component)
        if state is BreakerState.HALF_OPEN:
            if self._half_open_probe_in_flight:
                raise DependencyUnavailable("circuit half-open, probe in flight", component=self.component)
            self._half_open_probe_in_flight = True

    def record_success(self) -> None:
        self._failures = 0
        self._state = BreakerState.CLOSED
        self._half_open_probe_in_flight = False

    def record_failure(self, err: AppError) -> None:
        if not err.retryable:
            # Client errors (4xx) say nothing about dependency health.
            if self._state is BreakerState.HALF_OPEN:
                self._half_open_probe_in_flight = False
            return
        self._failures += 1
        if self._state is BreakerState.HALF_OPEN or self._failures >= self.failure_threshold:
            if self._state is not BreakerState.OPEN:
                logger.error("circuit opened", extra={"component": str(self.component), "failures": self._failures})
            self._state = BreakerState.OPEN
            self._opened_at = time.monotonic()
            self._half_open_probe_in_flight = False
