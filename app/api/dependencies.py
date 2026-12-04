"""FastAPI dependencies: container access and endpoint authentication."""

from __future__ import annotations

from collections.abc import Mapping

from fastapi import Header, HTTPException, Request, WebSocket, status

from app.core.config import Environment
from app.core.lifecycle import Container
from app.core.security import AcsJwtValidator, constant_time_equals, verify_token


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def ws_container(websocket: WebSocket) -> Container:
    container: Container = websocket.app.state.container
    return container


def require_admin(request: Request, x_admin_key: str | None = Header(default=None)) -> None:
    key = get_container(request).settings.security.admin_api_key
    if key is None or not constant_time_equals(x_admin_key, key.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid admin key")


def require_eventgrid_key(request: Request) -> None:
    """Event Grid webhook subscriptions are created with ``?key=<secret>`` in the endpoint URL."""
    settings = get_container(request).settings
    expected = settings.security.eventgrid_webhook_key
    if expected is None:
        if settings.is_production:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "event grid key not configured")
        return
    if not constant_time_equals(request.query_params.get("key"), expected.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid event grid key")


_validators: dict[str, AcsJwtValidator] = {}

_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})
_PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "forwarded", "x-original-url")


def is_local_dev_request(container: Container, client_host: str | None, headers: Mapping[str, str]) -> bool:
    """A request made on this machine in development, not relayed by a tunnel or proxy.

    Dev tunnels deliver public traffic from the loopback address too, but always add forwarding
    headers - so loopback alone is not enough. Never true outside the development environment.
    """
    if container.settings.environment is not Environment.DEVELOPMENT:
        return False
    if client_host not in _LOOPBACK:
        return False
    lowered = {k.lower() for k in headers}
    return not any(h in lowered for h in _PROXY_HEADERS)


async def verify_acs_request(
    container: Container, call_id: str, token: str | None, authorization: str | None, local_dev: bool = False
) -> None:
    """Two independent checks: our HMAC URL token (bound to the call id, expiring) and, when
    enabled, the ACS-signed JWT (issuer + audience = ACS resource id).

    ``local_dev`` (see :func:`is_local_dev_request`): the voice console on this machine has no
    ACS JWT; it still needs the HMAC token. Real ACS traffic (via the tunnel) is always JWT-checked.
    """
    s = container.settings
    if s.security.url_signing_key is not None:
        if not token or not verify_token(s.security.url_signing_key.get_secret_value().encode(), call_id, token):
            raise PermissionError("invalid or expired URL token")
    elif s.is_production:
        raise PermissionError("URL signing key not configured")
    if local_dev:
        return
    if s.acs.validate_callback_jwt and s.acs.resource_id:
        validator = _validators.get(s.acs.resource_id)
        if validator is None:
            validator = _validators.setdefault(s.acs.resource_id, AcsJwtValidator(s.acs.resource_id))
        await validator.validate(authorization)
    elif s.acs.validate_callback_jwt and s.is_production:
        raise PermissionError("ACS_RESOURCE_ID required for JWT validation")
