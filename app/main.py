"""FastAPI application entry point.

Production: ``uvicorn app.main:app --host 0.0.0.0 --port 8000 --ws websockets --timeout-graceful-shutdown 30``
"""

from __future__ import annotations

import os
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import acs, admin, demo_call, health, webcall, webhooks
from app.core.config import get_settings
from app.core.lifecycle import build_container, close_container
from app.core.logging import configure_logging
from app.telephony.call_control import CallControl

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json, settings.security.redact_logs)
    container = await build_container(settings)
    app.state.container = container
    app.state.call_control = CallControl(container)
    missing = {k: v for k, v in container.missing.items() if v}
    logger.info(
        "service started",
        extra={"environment": settings.environment.value, "missing": missing, "verification": container.verification},
    )
    try:
        yield
    finally:
        await app.state.call_control.close()
        await close_container(container)
        logger.info("service stopped")


def create_app() -> FastAPI:
    # API docs are for development only: the platform sets ENVIRONMENT=staging/production.
    public = os.environ.get("ENVIRONMENT", "development").strip().lower() in {"staging", "production"}
    app = FastAPI(
        title="AI Voice Call Center",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None if public else "/docs",
        redoc_url=None,
        openapi_url=None if public else "/openapi.json",
    )
    app.include_router(health.router)
    app.include_router(webhooks.router)
    app.include_router(acs.router)
    app.include_router(admin.router)
    app.include_router(demo_call.router)
    app.include_router(webcall.router)  # dev web-call page: 404 unless local development traffic
    return app


app = create_app()
