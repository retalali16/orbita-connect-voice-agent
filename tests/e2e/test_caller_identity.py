"""Caller identification on the real session pipeline (scripted Azure services)."""

from __future__ import annotations

import json

from tests.conftest import wait_for
from tests.fixtures import audio_synth as synth
from tests.fixtures.fakes import tool_call, user_messages
from tests.unit.test_identity import CANCEL, HANI, OLD, FakeCustomers


class FakeTickets:
    def __init__(self) -> None:
        self.requested: list[str] = []

    async def for_customer(self, customer_id: str, **_: object) -> list:
        self.requested.append(customer_id)
        return [CANCEL, OLD] if customer_id == HANI.id else []


def _context(prompt: list[dict]) -> str:
    return next(str(m["content"]) for m in prompt if m["role"] == "system" and "CALL CONTEXT" in str(m["content"]))


THANKS = "شكرا يا هاني، أنا شايف طلب إلغاء النت بتاعك وهو مفتوح."


async def test_known_caller_is_verified_before_tickets_are_used(harness_factory) -> None:
    tickets = FakeTickets()
    known = HANI.__class__(HANI.id, HANI.display_name, HANI.account_number, "h" * 64)  # harness caller ID hash
    h = await harness_factory(
        ["عايز ألغي النت", "صفر صفر صفر ستة"],
        [
            "عشان أقدر أساعد حضرتك، ممكن آخر 4 أرقام من رقم الحساب؟",
            [tool_call("verify_customer", "v1", account_digits="0006")],
            THANKS,
        ],
        deps_overrides={"customers": FakeCustomers(known), "tickets": tickets},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: len(h.llm.prompts) >= 1, 4)
    first = _context(h.llm.prompts[0])
    # Caller ID matched, but nothing of the account is visible before verification.
    assert "NOT VERIFIED - the caller ID matches a customer record" in first
    assert "SYN-TCK-100014" not in json.dumps(h.llm.prompts[0], ensure_ascii=False)
    assert tickets.requested == []
    await wait_for(lambda: "ممكن آخر 4 أرقام من رقم الحساب؟" in h.tts.requests, 6)  # the agent asked
    await h.wait_listening(timeout=10)

    await h.caller.say_and_wait(synth.speech(1.0, seed=3))
    # Speech is synthesized clause by clause ("شكرا يا هاني،" / "أنا شايف ...").
    await wait_for(lambda: "أنا شايف طلب إلغاء النت بتاعك وهو مفتوح." in h.tts.requests, 8)
    final = next(p for p in h.llm.prompts if any(m["role"] == "tool" and m.get("tool_call_id") == "v1" for m in p))
    # The agent asked for a number: the dictated digits are converted by code for the model.
    assert user_messages(final)[-1] == "صفر صفر صفر ستة (digits heard: 0006)"
    result = json.loads(next(m["content"] for m in final if m.get("tool_call_id") == "v1"))
    assert result["status"] == "verified" and result["customer_name"] == "هاني"
    assert [t["ticket_ref"] for t in result["open_tickets"]] == ["SYN-TCK-100014"]
    assert "VERIFIED (caller_id+account_last4), name: هاني" in _context(final)
    assert "SYN-TCK-100014" in _context(final)  # <ticket> block filled after verification
    assert tickets.requested == [HANI.id]
    assert h.session.customer_id == HANI.id
    assert any(e["type"] == "caller_verified" for e in h.session.events)
    await h.hang_up()


class ResolvableTickets(FakeTickets):
    def __init__(self) -> None:
        super().__init__()
        self.touched: list[tuple[str, str | None]] = []

    async def touch(self, ref: str, call_id: str, note: str | None = None, status: str | None = None) -> bool:
        self.touched.append((ref, status))
        return True


async def test_confirmed_fix_closes_the_ticket_even_if_the_model_forgets_the_tool(harness_factory) -> None:
    # Live 2026-11-09: after "يعني النت رجع يشتغل تمام؟" the caller said "آه، إتحلت؟" and the model only
    # SAID "هسجل إن المشكلة اتحلت" - the ticket stayed open. The orchestrator now runs the second step.
    tickets = ResolvableTickets()
    known = HANI.__class__(HANI.id, HANI.display_name, HANI.account_number, "h" * 64)
    h = await harness_factory(
        ["صفر صفر صفر ستة", "النت رجع خلاص", "آه، إتحلت؟"],
        [
            [tool_call("verify_customer", "v1", account_digits="0006")],
            THANKS,
            [tool_call("resolve_ticket", "r1", ticket_ref="SYN-TCK-100014")],
            "يعني النت رجع يشتغل تمام؟",
            "تمام يا هاني، هسجل إن المشكلة اتحلت.",  # no tool call: the model forgot step two
        ],
        deps_overrides={"customers": FakeCustomers(known), "tickets": tickets},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: "أنا شايف طلب إلغاء النت بتاعك وهو مفتوح." in h.tts.requests, 8)
    await h.wait_listening(timeout=10)
    await h.caller.say_and_wait(synth.speech(1.0, seed=3))
    await wait_for(lambda: "يعني النت رجع يشتغل تمام؟" in h.tts.requests, 8)
    assert tickets.touched == []  # asking is not closing
    await h.wait_listening(timeout=10)
    await h.caller.say_and_wait(synth.speech(1.0, seed=5))
    await wait_for(lambda: tickets.touched == [("SYN-TCK-100014", "resolved")], 8)
    assert any(e["type"] == "ticket_resolution_enforced" for e in h.session.events)
    last = h.llm.prompts[-1]
    result = json.loads(next(m["content"] for m in last if str(m.get("tool_call_id", "")).startswith("resolve_auto_")))
    assert result["status"] == "resolved"  # the model answers knowing it is really closed
    await h.hang_up()


async def test_web_call_without_caller_id_asks_for_a_spoken_mobile(harness_factory) -> None:
    # A browser call has no phone number: the model must not offer "the number you are calling from".
    h = await harness_factory([], [], deps_overrides={"customers": FakeCustomers(), "tickets": FakeTickets()})
    assert "the caller ID is not registered" in h.session.identity_status()
    h.session.tool_ctx.caller_phone_hash = None
    status = h.session.identity_status()
    assert status.startswith("NOT VERIFIED - no caller ID (web call)") and "contact mobile" in status
    await h.hang_up()


async def test_general_policy_question_needs_no_identification(harness_factory) -> None:
    h = await harness_factory(
        ["مواعيد خدمة العملاء إيه"],
        ["خدمة العملاء متاحة طول اليوم."],
        deps_overrides={"customers": FakeCustomers(), "tickets": FakeTickets()},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: "خدمة العملاء متاحة طول اليوم." in h.tts.requests, 6)
    assert "NOT VERIFIED - the caller ID is not registered" in _context(h.llm.prompts[0])
    assert not any(e["type"] == "caller_verified" for e in h.session.events)
    await h.hang_up()
