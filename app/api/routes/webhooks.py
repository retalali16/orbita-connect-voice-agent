"""Event Grid webhook: ACS IncomingCall (Event Grid schema or CloudEvents schema)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from app.api.dependencies import require_eventgrid_key
from app.core.exceptions import AppError, ValidationFailed
from app.events.event_handlers import parse_event_grid

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/events", tags=["event-grid"])


@router.options("/incoming-call", dependencies=[Depends(require_eventgrid_key)])
async def cloud_events_handshake(request: Request) -> Response:
    """CloudEvents v1.0 abuse-protection handshake used by Event Grid."""
    origin = request.headers.get("WebHook-Request-Origin", "")
    return Response(status_code=200, headers={"WebHook-Allowed-Origin": origin, "WebHook-Allowed-Rate": "*"})


@router.post("/incoming-call", dependencies=[Depends(require_eventgrid_key)])
async def incoming_call(request: Request) -> Response:
    body = await request.body()
    try:
        delivery = parse_event_grid(body)
    except ValidationFailed as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    if delivery.validation_code:
        logger.info("event grid subscription validation")
        return JSONResponse({"validationResponse": delivery.validation_code})
    control = request.app.state.call_control
    for call in delivery.incoming_calls:
        try:
            await control.answer_incoming(call)
        except AppError as exc:
            # 5xx makes Event Grid retry delivery (the dedupe claim was released).
            logger.error("incoming call not answered", extra={"error": str(exc)})
            if exc.retryable:
                raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "answer failed; retry") from exc
    if delivery.other_types:
        logger.debug("ignored event grid events", extra={"types": delivery.other_types})
    return Response(status_code=200)
