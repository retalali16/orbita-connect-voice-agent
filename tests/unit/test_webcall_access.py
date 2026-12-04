"""The dev web-call page and the JWT exemption are only for local development traffic."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.api.dependencies import is_local_dev_request, verify_acs_request
from app.core.config import AcsSettings, Environment, Settings


def _container(environment: Environment, **acs: object) -> SimpleNamespace:
    settings = Settings(_env_file=None, environment=environment, acs=AcsSettings(**acs))  # type: ignore[call-arg]
    return SimpleNamespace(settings=settings)


def test_only_direct_loopback_traffic_in_development_counts_as_local() -> None:
    dev = _container(Environment.DEVELOPMENT)
    assert is_local_dev_request(dev, "127.0.0.1", {})  # type: ignore[arg-type]
    assert is_local_dev_request(dev, "::1", {"Host": "localhost:8000"})  # type: ignore[arg-type]
    # Dev tunnels deliver public traffic from loopback too, but add forwarding headers.
    assert not is_local_dev_request(dev, "127.0.0.1", {"X-Forwarded-For": "203.0.113.7"})  # type: ignore[arg-type]
    assert not is_local_dev_request(dev, "127.0.0.1", {"x-forwarded-host": "abc.devtunnels.ms"})  # type: ignore[arg-type]
    assert not is_local_dev_request(dev, "10.0.0.5", {})  # type: ignore[arg-type]
    staging = _container(Environment.STAGING, validate_callback_jwt=True, resource_id="r")
    assert not is_local_dev_request(staging, "127.0.0.1", {})  # type: ignore[arg-type]


async def test_jwt_is_skipped_only_for_local_dev_and_hmac_still_applies() -> None:
    from pydantic import SecretStr

    from app.core.config import SecuritySettings
    from app.core.security import sign_token

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        environment=Environment.DEVELOPMENT,
        acs=AcsSettings(validate_callback_jwt=True, resource_id="00000000-0000-0000-0000-000000000000"),
        security=SecuritySettings(url_signing_key=SecretStr("k" * 32)),
    )
    c = SimpleNamespace(settings=settings)
    good = sign_token(b"k" * 32, "call-1", 60)
    await verify_acs_request(c, "call-1", good, None, local_dev=True)  # type: ignore[arg-type]  # console: no JWT
    with pytest.raises(PermissionError):
        await verify_acs_request(c, "call-1", "forged", None, local_dev=True)  # type: ignore[arg-type]
    with pytest.raises(Exception):  # noqa: B017 - real traffic without an ACS JWT is rejected
        await verify_acs_request(c, "call-1", good, None, local_dev=False)  # type: ignore[arg-type]


def test_token_expiry_accepts_every_shape_the_sdk_returns() -> None:
    from datetime import UTC, datetime

    from app.api.routes.webcall import _iso

    # Live 2026-11-09: the identity SDK returned an ISO string, and float() of it crashed /session.
    assert _iso("2026-11-10T07:43:45.9495052+00:00") == "2026-11-10T07:43:45.9495052+00:00"
    assert _iso(datetime(2026, 11, 10, tzinfo=UTC)).startswith("2026-11-10T00:00:00")
    assert _iso(1_794_297_600).startswith("2026-11-")


async def test_webcall_routes_are_hidden_from_tunnel_traffic(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from app.api.routes import webcall

    container = _container(Environment.DEVELOPMENT)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(container=container)),
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"X-Forwarded-For": "203.0.113.7"},
    )
    for route in (webcall.page, webcall.calling_bundle, webcall.session):
        with pytest.raises(HTTPException) as exc:
            await route(request)  # type: ignore[arg-type]
        assert exc.value.status_code == 404
