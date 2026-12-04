"""Liveness, readiness and dependency health.

* ``/health/live``  – the process and event loop respond (no dependency checks).
* ``/health/ready`` – this replica should receive new calls: Redis reachable, configuration
  complete for live calls, embedding/index verification passed (when search is configured),
  and not at call capacity. Results of remote checks are cached for 10 s.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.api.dependencies import get_container
from app.core.lifecycle import REQUIRED_FOR_CALLS, Container

router = APIRouter(prefix="/health", tags=["health"])
_cache: dict[str, tuple[float, dict[str, Any]]] = {}


@router.get("/live")
async def live() -> dict[str, str]:
    return {"status": "alive"}


async def _check(name: str, coro: Any) -> tuple[str, str]:
    try:
        # SQL's own ping timeout is 5s; the shorter health-check wrapper canceled
        # cold Azure SQL logins before they could finish, creating false negatives.
        async with asyncio.timeout(7.0):
            await coro
        return name, "ok"
    except Exception as exc:  # noqa: BLE001 - health check reports any failure
        return name, f"error: {type(exc).__name__}"


async def dependency_status(c: Container) -> dict[str, Any]:
    cached = _cache.get("deps")
    if cached and time.monotonic() - cached[0] < 10:
        return cached[1]
    checks = []
    if c.store is not None:
        checks.append(_check("redis", c.store.ping()))
    if c.db is not None:
        checks.append(_check("sql", c.db.ping()))
    if c.blob is not None:
        checks.append(_check("blob", c.blob.ping()))
    results = dict(await asyncio.gather(*checks))
    _cache["deps"] = (time.monotonic(), results)
    return results


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    c = get_container(request)
    deps = await dependency_status(c)
    missing = {k: v for k, v in c.missing.items() if v and k in REQUIRED_FOR_CALLS}
    problems = [f"{name}: {state}" for name, state in deps.items() if state != "ok"]
    problems += [f"{k} not configured ({', '.join(v)})" for k, v in missing.items()]
    for key in ("embeddings", "analyzers"):
        value = c.verification.get(key)
        if value and value.startswith("FAILED"):
            problems.append(f"{key}: {value}")
    if c.sessions is not None and c.sessions.at_capacity:
        problems.append("at call capacity")
    body = {
        "status": "ready" if not problems else "not_ready",
        "problems": problems,
        "dependencies": deps,
        "active_calls": c.sessions.active if c.sessions else 0,
        "verification": c.verification,
    }
    return JSONResponse(body, status_code=200 if not problems else 503)
