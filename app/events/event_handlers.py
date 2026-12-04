"""Parsing of ACS mid-call callbacks and Event Grid deliveries.

ACS posts mid-call events to the callback URL as a JSON array of CloudEvents. Event ``type``
values are matched after stripping the ``Microsoft.Communication.`` prefix, so both the
prefixed and bare names are accepted. ``data`` fields used: ``callConnectionId``,
``serverCallId``, ``correlationId``, ``operationContext`` and ``resultInformation``
(``code``, ``subCode``, ``message``). Unknown fields are ignored; unknown event types are
logged and acknowledged.

Event Grid (IncomingCall) supports both the Event Grid schema (with the
``SubscriptionValidationEvent`` handshake) and the CloudEvents schema (with the HTTP OPTIONS
abuse-protection handshake, handled in the route).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.core.exceptions import Component, ValidationFailed

_PREFIX = "Microsoft.Communication."


@dataclass(frozen=True, slots=True)
class AcsCallbackEvent:
    id: str
    type: str  # without the Microsoft.Communication. prefix
    call_connection_id: str | None
    server_call_id: str | None
    correlation_id: str | None
    operation_context: str | None
    result_code: int | None
    result_sub_code: int | None
    result_message: str | None
    data: dict[str, Any] = field(default_factory=dict)


def _events_array(body: bytes | str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValidationFailed("callback body is not JSON", component=Component.ACS) from exc
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValidationFailed("callback body must be an event or an array of events", component=Component.ACS)
    return [e for e in payload if isinstance(e, dict)]


def parse_acs_callbacks(body: bytes | str) -> list[AcsCallbackEvent]:
    out: list[AcsCallbackEvent] = []
    for raw in _events_array(body):
        etype = str(raw.get("type") or raw.get("eventType") or "")
        data = raw.get("data") or {}
        if not isinstance(data, dict):
            data = {}
        result = data.get("resultInformation") or {}
        out.append(
            AcsCallbackEvent(
                id=str(raw.get("id") or ""),
                type=etype.removeprefix(_PREFIX),
                call_connection_id=data.get("callConnectionId"),
                server_call_id=data.get("serverCallId"),
                correlation_id=data.get("correlationId"),
                operation_context=data.get("operationContext"),
                result_code=_int(result.get("code")),
                result_sub_code=_int(result.get("subCode")),
                result_message=result.get("message"),
                data=data,
            )
        )
    return out


def _int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class IncomingCall:
    event_id: str
    incoming_call_context: str
    caller_raw_id: str | None
    caller_phone: str | None
    callee_raw_id: str | None
    server_call_id: str | None
    correlation_id: str | None
    caller_display_name: str | None


@dataclass(frozen=True, slots=True)
class EventGridDelivery:
    validation_code: str | None
    incoming_calls: list[IncomingCall]
    other_types: list[str]


def _identifier(obj: Any) -> tuple[str | None, str | None]:
    """(rawId, phone) from an ACS CommunicationIdentifierModel."""
    if not isinstance(obj, dict):
        return None, None
    raw = obj.get("rawId")
    phone = (obj.get("phoneNumber") or {}).get("value") if isinstance(obj.get("phoneNumber"), dict) else None
    if phone is None and isinstance(raw, str) and raw.startswith("4:"):
        phone = raw[2:]
    return raw, phone


def parse_event_grid(body: bytes | str) -> EventGridDelivery:
    validation_code: str | None = None
    calls: list[IncomingCall] = []
    others: list[str] = []
    for raw in _events_array(body):
        etype = str(raw.get("eventType") or raw.get("type") or "")
        data = raw.get("data") or {}
        if etype == "Microsoft.EventGrid.SubscriptionValidationEvent":
            validation_code = data.get("validationCode")
        elif etype == "Microsoft.Communication.IncomingCall":
            context = data.get("incomingCallContext")
            if not context:
                raise ValidationFailed("IncomingCall without incomingCallContext", component=Component.ACS)
            caller_raw, caller_phone = _identifier(data.get("from"))
            callee_raw, _ = _identifier(data.get("to"))
            calls.append(
                IncomingCall(
                    event_id=str(raw.get("id") or ""),
                    incoming_call_context=context,
                    caller_raw_id=caller_raw,
                    caller_phone=caller_phone,
                    callee_raw_id=callee_raw,
                    server_call_id=data.get("serverCallId"),
                    correlation_id=data.get("correlationId"),
                    caller_display_name=data.get("callerDisplayName"),
                )
            )
        else:
            others.append(etype)
    return EventGridDelivery(validation_code, calls, others)
