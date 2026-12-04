"""resolve_ticket: a ticket is closed only when the verified caller confirms the problem is solved."""

from __future__ import annotations

from app.database.repositories.tickets import TicketView
from app.tools.resolve_ticket import caller_confirms_solved
from tests.unit.test_identity import HANI, NOW, make_ctx, run

OUTAGE = TicketView("SYN-TCK-100020", "technical", "النت فاصل عند العميل من امبارح", "open", NOW, NOW, "c-old")
CLOSED = TicketView("SYN-TCK-100011", "billing", "اعتراض على فاتورة", "resolved", NOW, NOW, "c0")


class Tickets:
    def __init__(self) -> None:
        self.touched: list[tuple[str, str, str | None, str | None]] = []

    async def touch(self, ref: str, call_id: str, note: str | None = None, status: str | None = None) -> bool:
        self.touched.append((ref, call_id, note, status))
        return True


def _verified_ctx():  # type: ignore[no-untyped-def]
    ctx, _ = make_ctx(caller=HANI)
    tickets = Tickets()
    ctx.identity_verified, ctx.tickets, ctx.known_tickets = True, tickets, [OUTAGE, CLOSED]  # type: ignore[assignment]
    return ctx, tickets


async def test_old_ticket_is_resolved_after_the_caller_confirms() -> None:
    # The ticket was opened in an earlier call ("c-old"); the caller now says the internet is back.
    ctx, tickets = _verified_ctx()
    ctx.last_caller_text = "النت رجع يشتغل خلاص"
    ask = await run(ctx, "resolve_ticket", ticket_ref="SYN-TCK-100020")
    assert ask["status"] == "confirm_with_caller" and tickets.touched == []
    ctx.last_caller_text = "أيوه رجع يشتغل تمام"
    done = await run(ctx, "resolve_ticket", ticket_ref="SYN-TCK-100020", confirmed=True)
    assert done["status"] == "resolved"
    ref, call_id, note, status = tickets.touched[0]
    assert (ref, call_id, status) == ("SYN-TCK-100020", "call-1", "resolved")
    assert note is not None and "call-1" in note and "أيوه رجع يشتغل تمام" in note  # audit trail
    assert next(t for t in ctx.known_tickets if t.ticket_ref == "SYN-TCK-100020").status == "resolved"


async def test_no_resolution_without_a_clear_yes_or_the_read_back() -> None:
    ctx, tickets = _verified_ctx()
    # The model cannot skip the confirmation question.
    ctx.last_caller_text = "أيوه"
    skipped = await run(ctx, "resolve_ticket", ticket_ref="SYN-TCK-100020", confirmed=True)
    assert skipped["status"] == "confirm_with_caller" and tickets.touched == []
    # "Still not working" is not a confirmation, even though it contains "يشتغل".
    ctx.last_caller_text = "لا لسه مش بيشتغل"
    no = await run(ctx, "resolve_ticket", ticket_ref="SYN-TCK-100020", confirmed=True)
    assert no["status"] == "not_confirmed" and tickets.touched == []


async def test_only_the_verified_callers_open_tickets() -> None:
    ctx, tickets = _verified_ctx()
    assert (await run(ctx, "resolve_ticket", ticket_ref="SYN-TCK-999999"))["status"] == "not_found"
    assert (await run(ctx, "resolve_ticket", ticket_ref="SYN-TCK-100011"))["status"] == "already_closed"
    unverified, _ = make_ctx(caller=HANI)
    unverified.known_tickets = [OUTAGE]
    assert (await run(unverified, "resolve_ticket", ticket_ref="SYN-TCK-100020"))["status"] == "identity_required"
    assert tickets.touched == []


def test_goodbye_that_ends_the_call() -> None:
    from app.orchestrator.conversation_manager import is_closing

    for bye in ("مع السلامة", "شكرا، مع السلامة", "لأ، شكر ا. مع السلامة.", "لا خلاص شكرا يا فندم مع السلامة"):
        assert is_closing(bye), bye
    assert not is_closing("مع السلامة بس عندي سؤال كمان عن الفاتورة")


def test_caller_confirmation_wording() -> None:
    # STT punctuation (live 2026-11-09: "آه، إتحلت؟") must not hide the words.
    for yes in ("أيوه", "تمام", "اه النت رجع", "الطلب وصلني ووصل تمام", "دفعت الفاتورة", "it works now", "آه، إتحلت؟"):
        assert caller_confirms_solved(yes), yes
    for no in ("لا", "لسه", "مش شغال", "لسه مارجعش", "no it is still down", "", None):
        assert not caller_confirms_solved(no), no
