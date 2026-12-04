"""create_ticket: idempotent ticket creation in Azure SQL.

Idempotency layers:

1. Same call, same issue (fingerprint) -> the UNIQUE (call_id, issue_fingerprint) constraint
   returns the existing ticket instead of inserting a duplicate (also covers retries racing).
2. Same call, re-worded description of an issue already ticketed in this call (same category,
   keyword similarity >= 0.5) -> returns the ticket created earlier in the call.
3. The caller already has an OPEN ticket for what looks like the same issue (match_ticket score
   >= GREY against their open tickets) -> ``open_ticket_exists``; a new ticket only after the
   caller confirms it is a different problem (``confirmed_new_issue=true``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.core.security import redact_pii
from app.database.repositories.tickets import TICKET_CATEGORIES, keyword_similarity
from app.tools.context import ToolContext
from app.tools.match_ticket import GREY, score_ticket
from app.tools.registry import ToolSpec


class CreateTicketParams(BaseModel):
    category: str = Field(..., description=f"One of: {', '.join(TICKET_CATEGORIES)}")
    issue_summary: str = Field(
        ...,
        min_length=5,
        max_length=800,
        description="Concise description of the issue, written in Arabic (tickets are stored in Arabic)",
    )
    priority: Literal["normal", "high"] = "normal"
    confirmed_new_issue: bool = Field(
        False,
        description="true only after the caller confirmed this is a different problem from an open ticket "
        "returned as 'open_ticket_exists'",
    )

    @field_validator("category")
    @classmethod
    def _known_category(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in TICKET_CATEGORIES else "other"


async def create_ticket(params: CreateTicketParams, ctx: ToolContext) -> dict[str, Any]:
    gate = ctx.identity_gate()
    if gate is not None:
        return gate
    if ctx.tickets is None:
        decision = ctx.escalation.observe_tool_failure()
        return {"status": "failed", "reason": "ticket system unavailable", "suggest_handoff": decision.escalate}
    summary = redact_pii(params.issue_summary)
    if not params.confirmed_new_issue:
        # Live call 2026-11-08: the model opened a second billing ticket for a suspension that already
        # had an open ticket, without calling match_ticket. Enforced here, not left to the prompt.
        open_tickets = [t for t in ctx.known_tickets if t.status in ("open", "in_progress")]
        scored = sorted(
            ((score_ticket(summary, params.category, t, None), t) for t in open_tickets),
            key=lambda s: s[0],
            reverse=True,
        )
        if scored and scored[0][0] >= GREY:
            ticket = scored[0][1]
            ctx.validator.register_ticket(ticket.ticket_ref)
            return {
                "status": "open_ticket_exists",
                "ticket_ref": ticket.ticket_ref,
                "ticket_status": ticket.status,
                "summary": ticket.summary[:200],
                "instruction": "The caller already has this open ticket for what looks like the same issue. Tell "
                "them it is already registered and its status; do not open another. Only if the caller says it is "
                "a different problem, call create_ticket again with confirmed_new_issue=true.",
            }
    for existing in ctx.created_tickets:
        if existing.category == params.category and keyword_similarity(summary, existing.summary) >= 0.5:
            ctx.validator.register_ticket(existing.ticket_ref)
            return {
                "status": "already_created",
                "ticket_ref": existing.ticket_ref,
                "instruction": "Tell the caller this issue is already registered under this reference.",
            }
    result = await ctx.tickets.create_idempotent(
        call_id=ctx.call_id,
        customer_id=ctx.customer_id,
        category=params.category,
        summary=summary,
        priority=params.priority,
    )
    if result.created:
        ctx.created_tickets.append(result.ticket)
    ctx.validator.register_ticket(result.ticket.ticket_ref)
    ctx.validator.ticket_created_this_turn = True
    return {
        "status": "created" if result.created else "already_created",
        "ticket_ref": result.ticket.ticket_ref,
        "instruction": "Confirm to the caller that the ticket is registered and give the reference slowly.",
    }


SPEC = ToolSpec(
    name="create_ticket",
    description="Create a support ticket for a new issue (only after match_ticket returned 'none' or the caller "
    "confirmed it is a new issue).",
    params=CreateTicketParams,
    handler=create_ticket,  # type: ignore[arg-type]
    timeout_s=4.0,
    side_effect=True,
)
