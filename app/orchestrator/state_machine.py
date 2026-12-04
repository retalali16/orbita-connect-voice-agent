"""Explicit, validated call state machine.

::

    IDLE -> LISTENING -> THINKING -> SPEAKING -> LISTENING
                 ^          |           |
                 |          v           v
                 +---- INTERRUPTED <----+          (barge-in while thinking or speaking)
    any active state -> TRANSFERRING -> ENDED
    any state -> ENDED

Transitions are synchronous (no awaits) so they are atomic on the event loop. Listeners are
called synchronously too; they must only schedule work (e.g. enqueue a Redis mirror write),
never block.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from enum import StrEnum

from app.core.exceptions import InvalidStateTransition

logger = logging.getLogger(__name__)


class CallState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    TRANSFERRING = "transferring"
    ENDED = "ended"


_ALLOWED: dict[CallState, frozenset[CallState]] = {
    CallState.IDLE: frozenset({CallState.LISTENING, CallState.SPEAKING, CallState.ENDED}),
    CallState.LISTENING: frozenset({CallState.THINKING, CallState.SPEAKING, CallState.TRANSFERRING, CallState.ENDED}),
    CallState.THINKING: frozenset(
        {CallState.SPEAKING, CallState.LISTENING, CallState.INTERRUPTED, CallState.TRANSFERRING, CallState.ENDED}
    ),
    CallState.SPEAKING: frozenset(
        {CallState.LISTENING, CallState.THINKING, CallState.INTERRUPTED, CallState.TRANSFERRING, CallState.ENDED}
    ),
    CallState.INTERRUPTED: frozenset(
        {CallState.LISTENING, CallState.THINKING, CallState.TRANSFERRING, CallState.ENDED}
    ),
    # A failed transfer returns the caller to the agent.
    CallState.TRANSFERRING: frozenset({CallState.LISTENING, CallState.SPEAKING, CallState.ENDED}),
    CallState.ENDED: frozenset(),
}

Listener = Callable[[CallState, CallState, str], None]


class CallStateMachine:
    def __init__(self, initial: CallState = CallState.IDLE) -> None:
        self._state = initial
        self._entered_at = time.monotonic()
        self._listeners: list[Listener] = []
        self.history: list[tuple[float, CallState, CallState, str]] = []

    @property
    def state(self) -> CallState:
        return self._state

    @property
    def seconds_in_state(self) -> float:
        return time.monotonic() - self._entered_at

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def can(self, target: CallState) -> bool:
        return target in _ALLOWED[self._state]

    def transition(self, target: CallState, reason: str = "") -> bool:
        """Move to ``target``. Returns False for a no-op (already there); raises if invalid."""
        current = self._state
        if target is current:
            return False
        if target not in _ALLOWED[current]:
            raise InvalidStateTransition(f"{current} -> {target} not allowed ({reason})")
        self._state = target
        self._entered_at = time.monotonic()
        self.history.append((time.time(), current, target, reason))
        if len(self.history) > 500:
            del self.history[:100]
        for listener in self._listeners:
            try:
                listener(current, target, reason)
            except Exception:  # a broken listener must not break the call
                logger.exception("state listener failed")
        return True

    def try_transition(self, target: CallState, reason: str = "") -> bool:
        """Transition if allowed; returns False (and logs) instead of raising."""
        if target is self._state or not self.can(target):
            if target is not self._state:
                logger.debug(
                    "transition ignored", extra={"from": str(self._state), "to": str(target), "reason": reason}
                )
            return False
        return self.transition(target, reason)
