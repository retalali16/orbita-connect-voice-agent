"""ACS mid-call callbacks and the bidirectional media WebSocket."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Header, HTTPException, Query, Request, Response, WebSocket, status

from app.api.dependencies import get_container, is_local_dev_request, verify_acs_request, ws_container
from app.core.exceptions import AppError, ValidationFailed
from app.core.logging import call_context
from app.events.event_handlers import parse_acs_callbacks

logger = logging.getLogger(__name__)
router = APIRouter(tags=["acs"])


@router.post("/api/callbacks/{call_id}")
async def acs_callback(
    call_id: str,
    request: Request,
    token: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
) -> Response:
    container = get_container(request)
    try:
        await verify_acs_request(container, call_id, token, authorization)
    except PermissionError as exc:
        logger.warning("rejected ACS callback: %s", exc)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unauthorized") from exc
    try:
        events = parse_acs_callbacks(await request.body())
    except ValidationFailed as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    control = request.app.state.call_control
    with call_context(call_id):
        for event in events:
            try:
                await control.handle_callback(call_id, event)
            except AppError as exc:
                logger.error("callback handling failed", extra={"event_type": event.type, "error": str(exc)})
                if exc.retryable:
                    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "retry") from exc
    return Response(status_code=200)


@router.websocket("/ws/media/{call_id}")
async def media_stream(websocket: WebSocket, call_id: str, token: str | None = Query(default=None)) -> None:
    container = ws_container(websocket)
    # The voice console (development, this machine, not via the tunnel) has no ACS JWT.
    local_dev = is_local_dev_request(container, websocket.client.host if websocket.client else None, websocket.headers)
    try:
        await verify_acs_request(container, call_id, token, websocket.headers.get("authorization"), local_dev=local_dev)
    except PermissionError as exc:
        logger.warning("rejected media websocket: %s", exc)
        await websocket.close(code=1008)  # policy violation
        return
    sessions = container.sessions
    if sessions is None or sessions.at_capacity:
        await websocket.close(code=1013)  # try again later (another replica)
        return
    await websocket.accept()
    with call_context(call_id, websocket.headers.get("x-ms-call-correlation-id")):
        logger.info(
            "media websocket connected", extra={"call_connection_id": websocket.headers.get("x-ms-call-connection-id")}
        )
        try:
            await sessions.run_session(call_id, websocket)
        except AppError as exc:
            logger.error("media session could not run", extra={"error": str(exc)})
            await websocket.close(code=1011)
