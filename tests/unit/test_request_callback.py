"""request_callback: the call-back is really recorded, on the right ticket, once."""

from __future__ import annotations

from typing import Any

from app.database.repositories.tickets import CreateResult, TicketView
from tests.unit.test_identity import HANI, NOW, make_ctx, run

OUTAGE = TicketView("SYN-TCK-100066", "technical", "النت المنزلي قاطع تمامًا من 23 ساعة", "open", NOW, NOW, "c-old")
COMPLAINT = TicketView("SYN-TCK-100063", "complaint", "شكوى إن محدش تابع", "in_progress", NOW, NOW, "c-old")


class Tickets:
    def __init__(self) -> None:
        self.touched: list[tuple[str, str | None]] = []
        self.created: list[dict[str, Any]] = []

    async def touch(self, ref: str, call_id: str, note: str | None = None, status: str | None = None) -> bool:
        self.touched.append((ref, note))
        return True

    async def create_idempotent(self, **kw: Any) -> CreateResult:
        self.created.append(kw)
        return CreateResult(
            TicketView("TCK-5000001", kw["category"], kw["summary"], "open", NOW, NOW, kw["call_id"]), created=True
        )


def _ctx(known: list[TicketView]):  # type: ignore[no-untyped-def]
    ctx, _ = make_ctx(caller=HANI)
    tickets = Tickets()
    ctx.identity_verified, ctx.tickets, ctx.known_tickets = True, tickets, known  # type: ignore[assignment]
    return ctx, tickets


async def test_callback_is_added_to_the_open_ticket_it_is_about() -> None:
    ctx, tickets = _ctx([OUTAGE, COMPLAINT])
    out = await run(ctx, "request_callback", reason="العميل عايز حد يكلمه بخصوص قطع النت", ticket_ref="SYN-TCK-100066")
    assert out["status"] == "callback_logged" and out["ticket_ref"] == "SYN-TCK-100066"
    assert tickets.created == [] and tickets.touched[0][0] == "SYN-TCK-100066"
    assert "Call-back requested on call call-1" in (tickets.touched[0][1] or "")
    # The caller says "ماشي" again: no second note, no new ticket.
    again = await run(ctx, "request_callback", reason="معاودة اتصال", ticket_ref="SYN-TCK-100066")
    assert again["status"] == "already_logged" and len(tickets.touched) == 1


async def test_with_several_open_tickets_the_model_must_say_which_one() -> None:
    # Live 2026-11-09: no ticket_ref -> a second ticket was opened next to the open outage ticket.
    ctx, tickets = _ctx([OUTAGE, COMPLAINT])
    ask = await run(ctx, "request_callback", reason="العميل عايز حد يكلمه بخصوص فصل النت")
    assert ask["status"] == "choose_ticket" and tickets.created == [] and tickets.touched == []
    assert [t["ticket_ref"] for t in ask["open_tickets"]] == ["SYN-TCK-100066", "SYN-TCK-100063"]
    done = await run(ctx, "request_callback", reason="بخصوص فصل النت", ticket_ref="SYN-TCK-100066")
    assert done["status"] == "callback_logged" and tickets.touched[0][0] == "SYN-TCK-100066"
    # About something else entirely: "new" opens the call-back ticket.
    other, other_tickets = _ctx([OUTAGE, COMPLAINT])
    new = await run(other, "request_callback", reason="عايز حد يكلمني عن عرض جديد", ticket_ref="new")
    assert new["status"] == "callback_logged" and len(other_tickets.created) == 1


async def test_callback_without_an_open_ticket_opens_one_high_priority_ticket() -> None:
    ctx, tickets = _ctx([])
    out = await run(ctx, "request_callback", reason="العميل عايز يكلم موظف")
    assert out["status"] == "callback_logged" and out["ticket_ref"] == "TCK-5000001"
    assert tickets.created[0]["priority"] == "high" and tickets.created[0]["summary"].startswith("طلب معاودة اتصال")


async def test_callback_needs_a_verified_caller() -> None:
    ctx, _ = make_ctx(caller=HANI)
    ctx.tickets = Tickets()  # type: ignore[assignment]
    assert (await run(ctx, "request_callback", reason="عايز حد يكلمني"))["status"] == "identity_required"
