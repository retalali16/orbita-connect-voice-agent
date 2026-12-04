"""HTTP/WebSocket API: Event Grid handshake, IncomingCall answering, callbacks, auth, media WebSocket."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.routes import acs, admin, health, webhooks
from app.core.lifecycle import Container
from app.core.security import sign_token
from app.orchestrator.engine import SessionDeps
from app.orchestrator.session_manager import SessionManager
from app.telephony.call_automation import AnswerResult
from app.telephony.call_control import CallControl
from app.telephony.call_transfer import TransferCoordinator, TransferWaiters
from app.tools import build_default_registry
from tests.conftest import make_settings
from tests.fixtures.fakes import METADATA_MESSAGE, FakeTts, ScriptedLlm, ScriptedStt

pytestmark = pytest.mark.integration
KEY = b"signing-key"


class FakeAcs:
    def __init__(self) -> None:
        self.answered: list[str] = []
        self.hung_up: list[str] = []

    async def answer(self, context: str, call_id: str) -> AnswerResult:
        self.answered.append(call_id)
        return AnswerResult("conn-1", "server-1", "corr-1")

    async def hang_up(self, connection_id: str) -> None:
        self.hung_up.append(connection_id)


@pytest.fixture
def api() -> Any:
    """App + Redis built inside the TestClient's own event loop (via lifespan)."""
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    from app.cache.redis_client import build_redis
    from app.cache.session_store import SessionStore
    from app.core.config import RedisSettings
    from tests.integration.conftest import _port_open

    if not _port_open(6379):
        pytest.skip("Redis not running on localhost:6379 (docker compose up -d redis)")
    settings = make_settings()
    settings.security.url_signing_key = SecretStr(KEY.decode())
    settings.security.eventgrid_webhook_key = SecretStr("eg-key")
    settings.security.admin_api_key = SecretStr("admin")
    settings.security.phone_hash_pepper = SecretStr("pepper")
    settings.acs.validate_callback_jwt = False
    acs_fake = FakeAcs()
    holder: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        redis_client = build_redis(RedisSettings(url="redis://127.0.0.1:6379/14"))
        await redis_client.flushdb()
        store = SessionStore(redis_client, 600, 600)
        deps = SessionDeps(
            settings=settings,
            store=store,
            stt_factory=lambda: ScriptedStt([]),
            tts_factory=FakeTts,
            llm=ScriptedLlm([]),
            tools=build_default_registry(),
            transfer=TransferCoordinator(None, TransferWaiters(), 1),
        )
        container = Container(settings=settings, redis=redis_client, store=store, acs=acs_fake)  # type: ignore[arg-type]
        container.sessions = SessionManager(deps, TransferWaiters(), capacity=2)
        container.missing = {k: [] for k in ("redis", "acs", "speech", "llm")}
        app.state.container = container
        app.state.call_control = CallControl(container)
        holder.update(container=container, store=store)
        yield
        await app.state.call_control.close()
        await redis_client.flushdb()
        await redis_client.aclose()

    app = FastAPI(lifespan=lifespan)
    for r in (health.router, webhooks.router, acs.router, admin.router):
        app.include_router(r)
    with TestClient(app) as client:
        yield client, holder["container"], acs_fake, holder["store"]


def _incoming(event_id: str = "evt-1") -> str:
    return json.dumps(
        [
            {
                "id": event_id,
                "eventType": "Microsoft.Communication.IncomingCall",
                "data": {
                    "from": {"rawId": "4:+201001234567", "phoneNumber": {"value": "+201001234567"}},
                    "to": {"rawId": "4:+18005550100"},
                    "incomingCallContext": "ctx",
                    "serverCallId": "srv",
                    "correlationId": "corr",
                },
            }
        ]
    )


def test_event_grid_validation_and_key(api) -> None:
    client, *_ = api
    body = json.dumps(
        [{"eventType": "Microsoft.EventGrid.SubscriptionValidationEvent", "data": {"validationCode": "v1"}}]
    )
    assert client.post("/api/events/incoming-call", content=body).status_code == 401
    r = client.post("/api/events/incoming-call?key=eg-key", content=body)
    assert r.json() == {"validationResponse": "v1"}
    r = client.options(
        "/api/events/incoming-call?key=eg-key", headers={"WebHook-Request-Origin": "eventgrid.azure.net"}
    )
    assert r.headers["WebHook-Allowed-Origin"] == "eventgrid.azure.net"


def test_incoming_call_answered_once_and_session_created(api) -> None:
    client, container, acs_fake, store = api
    assert client.post("/api/events/incoming-call?key=eg-key", content=_incoming()).status_code == 200
    assert client.post("/api/events/incoming-call?key=eg-key", content=_incoming()).status_code == 200  # retry
    assert len(acs_fake.answered) == 1
    session = client.portal.call(store.get_session, acs_fake.answered[0])
    assert session["call_connection_id"] == "conn-1" and session["caller_phone_masked"] == "+***4567"
    assert "201001234567" not in json.dumps(session)  # raw number never stored
    assert client.portal.call(store.call_id_for_connection, "conn-1") == acs_fake.answered[0]


def test_callback_requires_valid_token(api) -> None:
    client, *_ = api
    body = json.dumps([{"id": "x", "type": "Microsoft.Communication.CallConnected", "data": {}}])
    assert client.post("/api/callbacks/call-9", content=body).status_code == 401
    bad = sign_token(KEY, "other-call", 60)
    assert client.post(f"/api/callbacks/call-9?token={bad}", content=body).status_code == 401
    good = sign_token(KEY, "call-9", 60)
    assert client.post(f"/api/callbacks/call-9?token={good}", content=body).status_code == 200


def test_admin_requires_key(api) -> None:
    client, *_ = api
    assert client.get("/admin/metrics").status_code == 401
    assert client.get("/admin/metrics", headers={"X-Admin-Key": "admin"}).status_code == 200


def test_media_websocket_auth_and_session(api) -> None:
    client, container, _, store = api
    with pytest.raises(Exception):  # noqa: B017 - closed with policy violation before accept
        with client.websocket_connect("/ws/media/call-ws?token=bad") as ws:
            ws.receive_text()

    token = sign_token(KEY, "call-ws", 60)
    client.portal.call(
        store.create_session,
        "call-ws",
        {"state": "idle", "started_at": datetime.now(UTC).isoformat(), "call_connection_id": "conn-ws"},
    )
    with client.websocket_connect(f"/ws/media/call-ws?token={token}") as ws:
        ws.send_text(METADATA_MESSAGE)
        first = ws.receive_json()  # greeting audio starts streaming back immediately
        assert first["Kind"] == "AudioData"
        assert container.sessions.active == 1
        owner = client.portal.call(store.get_session, "call-ws")
        assert owner["media"] == "connected"
        ws.close()
        deadline = time.monotonic() + 10
        while container.sessions.active and time.monotonic() < deadline:  # session finalizes after close
            time.sleep(0.05)
        assert container.sessions.active == 0
    final = client.portal.call(store.get_session, "call-ws")
    assert final["state"] == "ended" and final["end_reason"] == "media_disconnected"


def test_readiness_reports_missing_configuration(api) -> None:
    client, container, *_ = api
    container.missing["speech"] = ["SPEECH_REGION or SPEECH_ENDPOINT"]
    r = client.get("/health/ready")
    assert r.status_code == 503 and any("speech not configured" in p for p in r.json()["problems"])
    assert client.get("/health/live").status_code == 200
