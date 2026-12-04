"""Structured exception hierarchy and central error classification.

Every error raised by an integration is mapped to an :class:`AppError` subclass carrying:

* ``retryable`` – whether repeating the *same* request may succeed (timeouts, throttling, 5xx).
* ``component`` – which dependency failed (for metrics, circuit breakers and logs).

``classify_exception`` turns third-party SDK exceptions into this taxonomy so retry policies and
degradation logic never need to know about SDK-specific exception types.
"""

from __future__ import annotations

from enum import StrEnum


class Component(StrEnum):
    ACS = "acs"
    WEBSOCKET = "websocket"
    REDIS = "redis"
    SPEECH_STT = "speech_stt"
    SPEECH_TTS = "speech_tts"
    LLM = "llm"
    EMBEDDINGS = "embeddings"
    SEARCH = "search"
    BLOB = "blob"
    SQL = "sql"
    EVENTGRID = "eventgrid"
    SERVICEBUS = "servicebus"
    TOOL = "tool"
    INTERNAL = "internal"


class AppError(Exception):
    """Base class for all application errors."""

    retryable: bool = False

    def __init__(self, message: str, *, component: Component = Component.INTERNAL, retryable: bool | None = None):
        super().__init__(message)
        self.component = component
        if retryable is not None:
            self.retryable = retryable

    def __str__(self) -> str:
        return f"[{self.component}] {super().__str__()}"


class ConfigurationError(AppError):
    """A required setting is missing or invalid. Never retryable."""


class TransientError(AppError):
    retryable = True


class DependencyTimeout(TransientError):
    pass


class ThrottledError(TransientError):
    def __init__(self, message: str, *, component: Component, retry_after_s: float | None = None):
        super().__init__(message, component=component)
        self.retry_after_s = retry_after_s


class DependencyUnavailable(TransientError):
    """Circuit open or dependency returned 5xx."""


class PermanentError(AppError):
    retryable = False


class ValidationFailed(PermanentError):
    pass


class NotFound(PermanentError):
    pass


class DuplicateOperation(PermanentError):
    """An idempotency key was already used; the caller should load the existing result."""


class InvalidStateTransition(PermanentError):
    pass


class AudioFormatError(PermanentError):
    pass


class TransferFailed(PermanentError):
    def __init__(self, message: str, *, result_code: int | None = None, sub_code: int | None = None):
        super().__init__(message, component=Component.ACS)
        self.result_code = result_code
        self.sub_code = sub_code


class CallEnded(AppError):
    """The call is over; in-flight work should stop quietly."""


_RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


def _status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    for key in ("retry-after-ms", "x-ms-retry-after-ms"):
        if key in headers:
            try:
                return float(headers[key]) / 1000.0
            except (TypeError, ValueError):
                return None
    if "retry-after" in headers:
        try:
            return float(headers["retry-after"])
        except (TypeError, ValueError):
            return None
    return None


def classify_exception(exc: BaseException, component: Component) -> AppError:
    """Map any exception to the application taxonomy without losing the original (``__cause__``)."""
    if isinstance(exc, AppError):
        return exc
    if isinstance(exc, TimeoutError):
        err: AppError = DependencyTimeout(f"timeout: {exc!r}", component=component)
    elif isinstance(exc, (ConnectionError, OSError)):
        err = DependencyUnavailable(f"connection error: {exc!r}", component=component)
    else:
        status = _status_code(exc)
        name = type(exc).__name__
        if status == 429 or "RateLimit" in name:
            err = ThrottledError(f"throttled: {name}", component=component, retry_after_s=_retry_after(exc))
        elif status in _RETRYABLE_STATUS or name in {
            "ServiceRequestError",
            "ServiceResponseError",
            "APIConnectionError",
            "APITimeoutError",
            "InternalServerError",
            "ServiceBusConnectionError",
            "OperationTimeoutError",
            "ServerBusyError",
        }:
            err = DependencyUnavailable(f"{name} (status={status})", component=component)
        elif status in {400, 404, 409, 422} or name in {"ResourceNotFoundError", "ResourceExistsError"}:
            err = PermanentError(f"{name} (status={status}): {exc}", component=component)
        elif status in {401, 403} or name in {"ClientAuthenticationError", "AuthenticationError"}:
            err = ConfigurationError(f"authentication/authorization failed: {name}", component=component)
        else:
            err = PermanentError(f"unexpected {name}: {exc}", component=component)
    err.__cause__ = exc
    return err
