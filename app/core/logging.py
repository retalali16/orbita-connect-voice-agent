"""Structured JSON logging with per-call correlation and PII redaction.

``call_context`` binds ``call_id`` / ``correlation_id`` to a contextvar so every log line emitted
inside a session's tasks carries them automatically (asyncio copies the context into tasks).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from app.core.security import redact_pii

_call_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("call_id", default=None)
_correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("correlation_id", default=None)

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


@contextlib.contextmanager
def call_context(call_id: str | None, correlation_id: str | None = None) -> Iterator[None]:
    t1 = _call_id.set(call_id)
    t2 = _correlation_id.set(correlation_id)
    try:
        yield
    finally:
        _call_id.reset(t1)
        _correlation_id.reset(t2)


def bind_call(call_id: str | None, correlation_id: str | None = None) -> None:
    """Bind ids for the remainder of the current task (tasks inherit a copy of the context)."""
    _call_id.set(call_id)
    _correlation_id.set(correlation_id)


def current_call_id() -> str | None:
    return _call_id.get()


class JsonFormatter(logging.Formatter):
    def __init__(self, redact: bool) -> None:
        super().__init__()
        self._redact = redact

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if self._redact:
            message = redact_pii(message)
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": message,
        }
        call_id = _call_id.get()
        if call_id:
            payload["call_id"] = call_id
        corr = _correlation_id.get()
        if corr:
            payload["correlation_id"] = corr
        for key, raw_value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = redact_pii(raw_value) if isinstance(raw_value, str) and self._redact else raw_value
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            payload["exc"] = redact_pii(exc_text) if self._redact else exc_text
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    def __init__(self, redact: bool) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s [%(call)s] %(message)s")
        self._redact = redact

    def format(self, record: logging.LogRecord) -> str:
        record.call = _call_id.get() or "-"
        text = super().format(record)
        return redact_pii(text) if self._redact else text


def configure_logging(level: str = "INFO", json_format: bool = True, redact: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(redact) if json_format else TextFormatter(redact))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # Azure SDK HTTP logging prints full URLs/headers at INFO; keep it at WARNING.
    for noisy in ("azure.core.pipeline.policies.http_logging_policy", "azure", "uamqp", "httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
