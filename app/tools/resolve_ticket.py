"""resolve_ticket: close one of the caller's tickets when the caller confirms the problem is solved.

Business rule (decided 2026-11-09): when the caller and the agent agree that the caller's problem is
solved, the ticket is updated to ``resolved`` - also tickets opened in earlier calls ("the internet
is back now").

Safeguards, enforced here rather than left to the model:

* Only a verified caller's own open / in-progress tickets (the ones loaded after verification or
  created in this call) can be resolved.
* Two steps: ``confirmed=false`` returns what to ask; ``confirmed=true`` is accepted only for the
  same ticket asked about, and only if the caller's latest words are a confirmation ("أيوه رجع
  يشتغل") with no "لسه / مش / لأ" in them.
* The ticket keeps an audit note: the call id and the caller's own (redacted) words.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.core.security import neutralize_untrusted, redact_pii
from app.intelligence import lexicon
from app.tools.context import ToolContext
from app.tools.registry import ToolSpec

# Words that, in the caller's own reply, say the problem is solved.
_SOLVED = lexicon.norm_set(
    {
        "رجع",
        "رجعت",
        "اشتغل",
        "اشتغلت",
        "شغال",
        "شغاله",
        "شغالة",
        "اتحل",
        "اتحلت",
        "اتصلح",
        "اتصلحت",
        "دفعت",
        "وصل",
        "وصلت",
        "استلمت",
        "تمام",
        "fixed",
        "solved",
        "working",
        "works",
        "received",
        "resolved",
    }
)
# Any of these in the reply means it is NOT (fully) solved.
_NOT_YET = lexicon.norm_set({"لسه", "لسا", "مش", "مازال", "ماشتغلش", "مارجعش", "مفيش", "not", "still", "no"})


def caller_confirms_solved(text: str | None) -> bool:
    tokens = lexicon.normalize_text(text or "").split()
    if not tokens or any(t in _NOT_YET for t in tokens) or lexicon.is_negation(text or ""):
        return False
    stems = set(tokens) | {t[1:] for t in tokens if len(t) > 3 and t[0] in "وفب"}
    return lexicon.is_affirmation(text or "") or bool(stems & _SOLVED)


class ResolveTicketParams(BaseModel):
    ticket_ref: str = Field(..., max_length=40, description="Reference of the caller's ticket that is now solved")
    confirmed: bool = Field(
        False,
        description="false: get the confirmation question. true: only after the caller clearly said it is solved.",
    )


async def resolve_ticket(params: ResolveTicketParams, ctx: ToolContext) -> dict[str, Any]:
    gate = ctx.identity_gate()
    if gate is not None:
        return gate
    if ctx.tickets is None:
        return {"status": "failed", "reason": "ticket system unavailable"}
    ref = params.ticket_ref.strip().upper()
    ticket = next((t for t in [*ctx.known_tickets, *ctx.created_tickets] if t.ticket_ref.upper() == ref), None)
    if ticket is None:
        return {
            "status": "not_found",
            "instruction": "That reference is not one of this caller's tickets. Use a ticket_ref from their tickets.",
        }
    if ticket.status not in ("open", "in_progress"):
        return {"status": "already_closed", "ticket_status": ticket.status}

    if not params.confirmed or ctx.pending_resolution != ticket.ticket_ref:
        ctx.pending_resolution = ticket.ticket_ref
        return {
            "status": "confirm_with_caller",
            "ticket": {"ticket_ref": ticket.ticket_ref, "summary": neutralize_untrusted(ticket.summary, 200)},
            "instruction": "Ask the caller in one short sentence to confirm this problem is solved now (e.g. "
            '"يعني النت رجع يشتغل تمام؟"). Call resolve_ticket again with confirmed=true only if they clearly '
            "say it is solved.",
        }
    caller_text = ctx.last_caller_text
    if not caller_confirms_solved(caller_text):
        ctx.pending_resolution = None
        return {
            "status": "not_confirmed",
            "instruction": "The caller did not clearly confirm the problem is solved. Keep the ticket open and "
            "continue helping them.",
        }

    note = (
        f'Resolved on call {ctx.call_id}: caller confirmed "{neutralize_untrusted(redact_pii(caller_text or ""), 160)}"'
    )
    updated = await ctx.tickets.touch(ticket.ticket_ref, ctx.call_id, note=note, status="resolved")
    ctx.pending_resolution = None
    if not updated:
        return {"status": "failed", "reason": "ticket not found in the ticket system"}
    ctx.known_tickets = [
        t if t.ticket_ref != ticket.ticket_ref else _with_status(t, "resolved") for t in ctx.known_tickets
    ]
    ctx.created_tickets = [
        t if t.ticket_ref != ticket.ticket_ref else _with_status(t, "resolved") for t in ctx.created_tickets
    ]
    ctx.validator.register_ticket(ticket.ticket_ref)
    return {
        "status": "resolved",
        "ticket_ref": ticket.ticket_ref,
        "instruction": "Tell the caller the request is now closed as solved, and ask if they need anything else.",
    }


def _with_status(ticket: Any, status: str) -> Any:
    from dataclasses import replace

    return replace(ticket, status=status)


SPEC = ToolSpec(
    name="resolve_ticket",
    description="Close one of the caller's open tickets as solved, when the caller says the problem is solved "
    "(e.g. the internet works again, the order arrived, the bill is paid). Two steps: confirmed=false first, then "
    "confirmed=true after the caller clearly confirms.",
    params=ResolveTicketParams,
    handler=resolve_ticket,  # type: ignore[arg-type]
    timeout_s=4.0,
    side_effect=True,
)
