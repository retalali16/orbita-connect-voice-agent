"""Development-only web call page: talk to the agent through real ACS from a browser.

Why: this subscription cannot acquire PSTN numbers ("Phone Numbers is not available to your azure
tenant"; new ACS customers cannot acquire numbers after 2026-10-23, see docs/deployment.md). A
browser call to an ACS user identity raises the same ``Microsoft.Communication.IncomingCall``
event as a phone call, so the whole real path is exercised: Event Grid -> answer_call ->
bidirectional media WebSocket -> STT / LLM / TTS -> audio back into the call.

* ``GET  /dev/webcall``            the page (``app/static/webcall/index.html``)
* ``GET  /dev/webcall/calling.js`` the ACS Calling SDK bundle (built by ``tools/webcall``)
* ``POST /dev/webcall/session``    a short-lived VoIP token for a new test-caller identity and the
                                   agent identity to call

Every route answers 404 unless the request is local development traffic (``ENVIRONMENT=
development``, from this machine, not relayed by the dev tunnel): tokens are never handed out
over the public tunnel URL.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from app.api.dependencies import get_container, is_local_dev_request
from app.core.lifecycle import Container

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/dev/webcall", tags=["dev"], include_in_schema=False)

_STATIC = Path(__file__).resolve().parents[2] / "static" / "webcall"
_agent_lock = asyncio.Lock()
_agent_identity: str | None = None  # ACS user the browser calls; created once per process


def _iso(expires_on: object) -> str:
    # azure-core types AccessToken.expires_on as epoch seconds; the identity SDK returns a datetime.
    # Live (azure-communication-identity 1.5.0) it is already an ISO-8601 string.
    if isinstance(expires_on, datetime):
        return expires_on.isoformat()
    if isinstance(expires_on, str):
        return expires_on
    return datetime.fromtimestamp(float(expires_on), UTC).isoformat()  # type: ignore[arg-type]


def _local_only(request: Request) -> Container:
    container = get_container(request)
    if not is_local_dev_request(container, request.client.host if request.client else None, request.headers):
        raise HTTPException(status.HTTP_404_NOT_FOUND)
    return container


@router.get("")
async def page(request: Request) -> FileResponse:
    _local_only(request)
    return FileResponse(_STATIC / "index.html", media_type="text/html; charset=utf-8")


@router.get("/calling.js")
async def calling_bundle(request: Request) -> FileResponse:
    _local_only(request)
    bundle = _STATIC / "calling.js"
    if not bundle.exists():
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "build it first: cd tools/webcall; npm ci; npm run build"
        )
    return FileResponse(bundle, media_type="text/javascript; charset=utf-8")


@router.post("/session")
async def session(request: Request) -> dict[str, Any]:
    container = _local_only(request)
    acs = container.settings.acs
    if acs.connection_string is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "ACS_CONNECTION_STRING is not set in .env")
    missing = container.missing.get("acs") or []
    if missing:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"missing settings: {', '.join(missing)}")
    from azure.communication.identity import CommunicationTokenScope
    from azure.communication.identity.aio import CommunicationIdentityClient

    global _agent_identity  # noqa: PLW0603 - one agent identity per process (dev tool)
    async with CommunicationIdentityClient.from_connection_string(acs.connection_string.get_secret_value()) as client:
        async with _agent_lock:
            if _agent_identity is None:
                agent = await client.create_user()
                _agent_identity = agent.properties["id"]
                logger.info("web call agent identity created")
        user, token = await client.create_user_and_token(scopes=[CommunicationTokenScope.VOIP])
    return {
        "user_id": user.properties["id"],
        "token": token.token,
        "expires_on": _iso(token.expires_on),
        "agent_id": _agent_identity,
    }
