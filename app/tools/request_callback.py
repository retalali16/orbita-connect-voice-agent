"""request_callback: log that a colleague must call the customer back (no human reachable now).

Live 2026-11-09 (angry-caller test): no human was available, the agent offered a call-back, the caller
said "أيوة، سجل" and "ماشي" - and nothing was recorded: the model called handoff again instead.

* About an issue that already has an open ticket -> the call-back request is added to THAT ticket
  (note with the call id and reason); no duplicate ticket.
* Otherwise -> one new high-priority ticket "طلب معاودة اتصال" (idempotent within the call).
* Only for a verified caller (a call-back needs a customer record to call).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.core.security import neutralize_untrusted, redact_pii
from app.tools.context import ToolContext
from app.tools.registry import ToolSpec


class RequestCallbackParams(BaseModel):
    reason: str = Field(
        ..., min_length=3, max_length=300, description="Why a colleague should call back, in Arabic, one sentence"
    )
    ticket_ref: str | None = Field(
        None,
        max_length=40,
        description="The caller's open ticket this call-back is about, or 'new' if it is about none of them",
    )


async def request_callback(params: RequestCallbackParams, ctx: ToolContext) -> dict[str, Any]:
    gate = ctx.identity_gate()
    if gate is not None:
        return gate
    if ctx.tickets is None:
        return {"status": "failed", "reason": "ticket system unavailable"}
    reason = neutralize_untrusted(redact_pii(params.reason), 240)
    if ctx.callback_ticket_ref is not None:
        ctx.validator.register_ticket(ctx.callback_ticket_ref)
        return {
            "status": "already_logged",
            "ticket_ref": ctx.callback_ticket_ref,
            "instruction": "The call-back is already logged in this call. Tell the caller, do not log it again.",
        }

    ref = (params.ticket_ref or "").strip().upper()
    open_tickets = [t for t in [*ctx.known_tickets, *ctx.created_tickets] if t.status in ("open", "in_progress")]
    ticket = next((t for t in open_tickets if t.ticket_ref.upper() == ref), None) if ref else None
    if ticket is None and len(open_tickets) == 1 and not ref:
        ticket = open_tickets[0]  # the only open request: the call-back is about it
    if ticket is None and open_tickets and ref != "NEW":
        # Live 2026-11-09: a call-back about the open outage ticket opened a second ticket because the
        # model gave no ticket_ref. With several open tickets the model must say which one (or "new").
        for t in open_tickets:
            ctx.validator.register_ticket(t.ticket_ref)
        return {
            "status": "choose_ticket",
            "open_tickets": [
                {"ticket_ref": t.ticket_ref, "category": t.category, "summary": neutralize_untrusted(t.summary, 160)}
                for t in open_tickets
            ],
            "instruction": "Call request_callback again with the ticket_ref of the open ticket this call-back is "
            "about, or ticket_ref='new' if it is about something else. Do not ask the caller; nothing is logged yet.",
        }

    if ticket is not None:
        note = f"Call-back requested on call {ctx.call_id}: {reason}"
        if not await ctx.tickets.touch(ticket.ticket_ref, ctx.call_id, note=note):
            return {"status": "failed", "reason": "ticket not found in the ticket system"}
        logged_ref = ticket.ticket_ref
    else:
        result = await ctx.tickets.create_idempotent(
            call_id=ctx.call_id,
            customer_id=ctx.customer_id,
            category="complaint",
            summary=f"طلب معاودة اتصال: {reason}",
            priority="high",
        )
        if result.created:
            ctx.created_tickets.append(result.ticket)
        ctx.validator.ticket_created_this_turn = True
        logged_ref = result.ticket.ticket_ref
    ctx.callback_ticket_ref = logged_ref
    ctx.validator.register_ticket(logged_ref)
    return {
        "status": "callback_logged",
        "ticket_ref": logged_ref,
        "added_to_existing_ticket": ticket is not None,
        "instruction": "Tell the caller a colleague will call them back about it (no time promise - not even "
        "'قريباً' or 'النهارده'), and give the "
        "reference slowly. Then ask if they need anything else.",
    }


SPEC = ToolSpec(
    name="request_callback",
    description="Log a call-back request when no human colleague is available and the caller accepts a call-back. "
    "Adds it to their open ticket about the issue, or opens one call-back ticket.",
    params=RequestCallbackParams,
    handler=request_callback,  # type: ignore[arg-type]
    timeout_s=4.0,
    side_effect=True,
)
