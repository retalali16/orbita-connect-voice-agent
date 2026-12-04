"""Public demo web-call page: anyone with the link can talk to the agent from a browser.

Same flow as the development page (``webcall.py``, untouched) but reachable from the internet,
so everything is behind ``DEMO_WEBCALL_ENABLED`` (default false -> 404 on every route) and
limited: tokens per IP per minute, answered calls per day, call duration (see demo_guard).
Limits fail closed: if Redis is unavailable no token is issued. The ACS connection string stays
on the server; the browser only receives a short-lived VoIP token.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse

from app.api.dependencies import get_container
from app.api.routes.webcall import _iso
from app.core.lifecycle import Container
from app.telephony.demo_guard import day_key

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/call", tags=["demo"], include_in_schema=False)

_STATIC = Path(__file__).resolve().parents[2] / "static" / "webcall"
_agent_lock = asyncio.Lock()
_agent_identity: str | None = None

_MSG_RATE = "طلبات كتير في وقت قصير. جرّب بعد شوية."
_MSG_DAILY = "وصلنا للحد الأقصى للمكالمات النهاردة. جرّب بكرة."
_MSG_UNAVAILABLE = "الخدمة مش متاحة دلوقتي. جرّب بعد شوية."


_NO_STORE = {"Cache-Control": "no-store"}


def _enabled(request: Request) -> Container:
    container = get_container(request)
    if not container.settings.demo_webcall_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND)
    return container


def _client_ip(request: Request) -> str:
    """The last X-Forwarded-For entry is the one the Azure front end appended (the caller cannot
    forge it). Azure may add the port."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        candidate = forwarded.split(",")[-1].strip()
        if candidate.startswith("["):
            candidate = candidate[1:].split("]", 1)[0]
        elif candidate.count(":") == 1:
            candidate = candidate.rsplit(":", 1)[0]
        if candidate:
            return candidate[:64]
    return request.client.host if request.client else "unknown"


@lru_cache(maxsize=1)
def _page_html() -> str:
    return (
        (_STATIC / "index.html")
        .read_text(encoding="utf-8")
        .replace("/dev/webcall/", "/call/")
    )

async def _issue_identity(connection_string: str) -> tuple[str, str, str, str]:
    """(user_id, token, expires_on, agent_id): a new browser identity + the agent identity to call."""
    from azure.communication.identity import CommunicationTokenScope
    from azure.communication.identity.aio import CommunicationIdentityClient

    global _agent_identity  # noqa: PLW0603 - one agent identity per process
    async with CommunicationIdentityClient.from_connection_string(connection_string) as client:
        async with _agent_lock:
            if _agent_identity is None:
                agent = await client.create_user()
                _agent_identity = agent.properties["id"]
                logger.info("demo call agent identity created")
        scopes = [CommunicationTokenScope.VOIP]
        try:
            user, token = await client.create_user_and_token(scopes=scopes, token_expires_in=timedelta(hours=1))
        except TypeError:  # older SDK without token_expires_in: default lifetime
            user, token = await client.create_user_and_token(scopes=scopes)
    return user.properties["id"], token.token, _iso(token.expires_on), _agent_identity


@router.get("")
async def page(request: Request) -> HTMLResponse:
    _enabled(request)
    return HTMLResponse(_page_html(), headers=_NO_STORE)


@router.get("/calling.js")
async def calling_bundle(request: Request) -> FileResponse:
    _enabled(request)
    bundle = _STATIC / "calling.js"
    if not bundle.exists():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _MSG_UNAVAILABLE)
    return FileResponse(bundle, media_type="text/javascript; charset=utf-8", headers=_NO_STORE)


@router.post("/session")
async def session(request: Request) -> dict[str, Any]:
    container = _enabled(request)
    s = container.settings
    if s.acs.connection_string is None or container.missing.get("acs"):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _MSG_UNAVAILABLE)
    store = container.store
    try:
        if not await store.hit_rate_limit("demo-token", _client_ip(request), s.demo_token_rate_per_min, 60):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, _MSG_RATE, headers={"Retry-After": "60"})
        if await store.counter_get(day_key()) >= s.demo_max_calls_per_day:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, _MSG_DAILY, headers={"Retry-After": "3600"})
        user_id, token, expires_on, agent_id = await _issue_identity(s.acs.connection_string.get_secret_value())
        await store.register_demo_identity(user_id, 3700)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - fail closed, no internal details to the visitor
        logger.exception("demo session unavailable")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _MSG_UNAVAILABLE) from None
    logger.info("demo token issued")
    return {
        "user_id": user_id,
        "token": token,
        "expires_on": expires_on,
        "agent_id": agent_id,
        "max_duration_s": s.max_call_duration_s,
    }