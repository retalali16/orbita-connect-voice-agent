"""Function-calling tools exposed to the LLM."""

from __future__ import annotations

from app.tools.registry import ToolRegistry


def build_default_registry() -> ToolRegistry:
    from app.tools import (
        create_ticket,
        handoff,
        identity,
        match_ticket,
        request_callback,
        resolve_ticket,
        search_kb,
    )

    registry = ToolRegistry()
    for spec in (
        search_kb.SPEC,
        identity.VERIFY_SPEC,
        identity.REGISTER_SPEC,
        match_ticket.SPEC,
        create_ticket.SPEC,
        resolve_ticket.SPEC,
        request_callback.SPEC,
        handoff.SPEC,
    ):
        registry.register(spec)
    return registry
