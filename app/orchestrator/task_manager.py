"""Supervised asyncio tasks for one call session.

* Every task is named and owned by exactly one supervisor; nothing is fire-and-forget.
* ``spawn(critical=True)``: if the task fails, the session is told to end (fail safe).
* ``spawn(critical=False)``: failures are logged and counted; the call continues.
* ``spawn_durable``: side-effecting work (ticket insert, transfer) that must survive barge-in
  cancellation; only ``shutdown`` (call end) may cancel it, after a grace period.
* ``shutdown`` cancels everything and awaits completion so no task outlives its call.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class TaskSupervisor:
    def __init__(self, name: str, on_critical_failure: Callable[[str, BaseException], None]) -> None:
        self._name = name
        self._tasks: set[asyncio.Task[Any]] = set()
        self._durable: set[asyncio.Task[Any]] = set()
        self._on_critical_failure = on_critical_failure
        self.failures = 0
        self._closed = False

    def spawn(self, coro: Coroutine[Any, Any, T], name: str, critical: bool = False) -> asyncio.Task[T]:
        if self._closed:
            coro.close()
            raise RuntimeError(f"supervisor {self._name} is shut down")
        task = asyncio.create_task(coro, name=f"{self._name}:{name}")
        self._tasks.add(task)
        task.add_done_callback(lambda t: self._done(t, critical))
        return task

    def spawn_durable(self, coro: Coroutine[Any, Any, T], name: str) -> asyncio.Task[T]:
        task = self.spawn(coro, name, critical=False)
        self._durable.add(task)
        task.add_done_callback(self._durable.discard)
        return task

    def _done(self, task: asyncio.Task[Any], critical: bool) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is None:
            return
        self.failures += 1
        logger.error(
            "session task failed",
            extra={"task": task.get_name(), "critical": critical},
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        if critical and not self._closed:
            self._on_critical_failure(task.get_name(), exc)

    @property
    def active(self) -> int:
        return len(self._tasks)

    async def shutdown(self, durable_grace_s: float = 5.0) -> None:
        self._closed = True
        if self._durable:
            _, pending = await asyncio.wait(set(self._durable), timeout=durable_grace_s)
            if pending:
                logger.warning("durable tasks still running at shutdown; cancelling", extra={"count": len(pending)})
        current = asyncio.current_task()
        to_cancel = [t for t in self._tasks if t is not current]
        for task in to_cancel:
            task.cancel()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)
