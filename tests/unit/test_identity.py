"""Caller identification: verify_customer / register_customer and the ticket-tool gate."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.core.security import SecureVault
from app.database.repositories.calls import only_digits, spoken_name
from app.database.repositories.tickets import TicketView
from app.intelligence.escalation import EscalationPolicy
from app.llm.output_validator import OutputValidator
from app.llm.streaming import ToolCallRequest
from app.tools import build_default_registry
from app.tools.context import ToolContext

NOW = datetime(2026, 11, 1, tzinfo=UTC)


@dataclass
class Cust:
    id: str
    display_name: str | None
    account_number: str | None
    phone_hash: str
    preferred_language: str | None = None


class FakeCustomers:
    def __init__(self, *customers: Cust) -> None:
        self.rows = list(customers)
        self.registered: list[Cust] = []
        self.details: list[dict[str, Any]] = []  # encrypted contact fields passed to register()

    async def find_by_phone_hash(self, phone_hash: str) -> Cust | None:
        return next((c for c in self.rows if c.phone_hash == phone_hash), None)

    async def find_by_account_digits(self, digits: str) -> Cust | None:
        digits = only_digits(digits)
        if len(digits) < 6:
            return None
        hits = [c for c in self.rows if c.account_number and only_digits(c.account_number) == digits]
        return hits[0] if len(hits) == 1 else None

    async def register(
        self, phone_hash: str, masked: str, name: str, language: str | None, **details: Any
    ) -> tuple[Cust, bool]:
        existing = await self.find_by_phone_hash(phone_hash)
        if existing:
            return existing, False
        c = Cust(f"new-{len(self.registered) + 1}", name, None, phone_hash)
        self.rows.append(c)
        self.registered.append(c)
        self.details.append(details)
        return c, True


HANI = Cust("SYN-CUST-0006", "Synthetic Customer 0006 (هاني)", "OC-ACC-9000006", "hash-hani")
MONA = Cust("SYN-CUST-0001", "Synthetic Customer 0001 (منى)", "OC-ACC-9000001", "hash-mona")
CANCEL = TicketView(
    "SYN-TCK-100014", "cancellation", "العميل عايز يلغي النت المنزلي وفاضل 9 شهر في العقد", "open", NOW, NOW, "c0"
)
OLD = TicketView("SYN-TCK-100011", "billing", "اعتراض على فاتورة", "resolved", NOW, NOW, "c0")


def make_ctx(caller: Cust | None = None, caller_hash: str | None = None, **kw: Any) -> tuple[ToolContext, list[str]]:
    loaded: list[str] = []

    async def handoff(reason: str, summary: str) -> dict[str, Any]:
        return {"status": "transfer_initiated"}

    async def on_identified(customer: Any, method: str) -> list[TicketView]:
        loaded.append(f"{customer.id}:{method}")
        return [CANCEL, OLD] if customer.id == HANI.id else []

    ctx = ToolContext(
        call_id="call-1",
        customer_id=None,
        language="ar-EG",
        vault=SecureVault(),
        validator=OutputValidator(),
        escalation=EscalationPolicy(),
        retriever=None,
        tickets=None,
        embeddings=None,
        request_handoff=handoff,
        identity_required=True,
        caller_record=caller,
        caller_phone_hash=caller_hash if caller_hash is not None else (caller.phone_hash if caller else None),
        caller_phone_masked="+***0006",
        customers=kw.pop("customers", FakeCustomers(HANI, MONA)),  # type: ignore[arg-type]
        hash_phone=lambda p: {"999000000006": "hash-hani"}.get(only_digits(p), "hash-unknown"),
        on_identified=on_identified,
        **kw,
    )
    return ctx, loaded


async def run(ctx: ToolContext, tool: str, /, **args: Any) -> dict[str, Any]:
    call = ToolCallRequest(id="t", name=tool, arguments=args, raw_arguments=json.dumps(args, ensure_ascii=False))
    result = await build_default_registry().execute(call, ctx)
    return result.payload


async def test_ticket_tools_wait_for_identification() -> None:
    ctx, _ = make_ctx(caller=HANI)
    for name, args in (
        ("match_ticket", {"issue_summary": "عايز ألغي النت", "category": "cancellation"}),
        ("create_ticket", {"issue_summary": "عايز ألغي النت", "category": "cancellation"}),
    ):
        payload = await run(ctx, name, **args)
        assert payload["status"] == "identity_required"
        assert "last 4 digits" in payload["instruction"]
    unknown, _ = make_ctx(caller=None, caller_hash="hash-new")
    payload = await run(unknown, "match_ticket", issue_summary="النت قاطع", category="technical")
    assert "account number" in payload["instruction"] and "register_customer" in payload["instruction"]


async def test_caller_id_plus_last4_verifies_and_returns_open_tickets() -> None:
    ctx, loaded = make_ctx(caller=HANI)
    payload = await run(ctx, "verify_customer", account_digits="٠٠٠٦")  # Arabic-Indic digits from STT
    assert payload["status"] == "verified" and payload["customer_name"] == "هاني"
    assert [t["ticket_ref"] for t in payload["open_tickets"]] == ["SYN-TCK-100014"]  # resolved one omitted
    assert "9 شهر" in payload["open_tickets"][0]["summary"]
    assert loaded == ["SYN-CUST-0006:caller_id+account_last4"]
    assert ctx.identity_verified and ctx.customer_id == HANI.id
    assert "SYNTCK100014" in ctx.validator.known_ticket_refs  # the agent may now say the reference
    assert ctx.identity_gate() is None


async def test_wrong_digits_are_limited_then_locked() -> None:
    ctx, loaded = make_ctx(caller=HANI)
    first = await run(ctx, "verify_customer", account_digits="1234")
    assert first["status"] == "not_matched" and first["attempts_left"] == 2
    await run(ctx, "verify_customer", account_digits="4321")
    third = await run(ctx, "verify_customer", account_digits="9999")
    assert third["attempts_left"] == 0 and "colleague" in third["instruction"]
    locked = await run(ctx, "verify_customer", account_digits="0006")  # even the right digits now
    assert locked["status"] == "locked"
    assert not ctx.identity_verified and loaded == []


async def test_last4_alone_does_not_identify_an_unknown_caller() -> None:
    ctx, _ = make_ctx(caller=None, caller_hash="hash-new")
    payload = await run(ctx, "verify_customer", account_digits="0006")
    # Still not identified; 4 digits are not an account number (7), so no attempt is used either.
    assert payload["status"] == "wrong_length" and not ctx.identity_verified and ctx.verify_attempts == 0


async def test_the_number_the_caller_said_wins_over_digits_typed_by_the_model() -> None:
    # Live 2026-11-09: the code heard 9000028 but the model sent "0028" twice - two attempts lost.
    ctx, loaded = make_ctx(caller=None, caller_hash="hash-new")
    ctx.heard_number = "9000006"
    payload = await run(ctx, "verify_customer", account_digits="0006")
    assert payload["status"] == "verified" and loaded == ["SYN-CUST-0006:account_number"]


async def test_misheard_numbers_are_read_back_without_using_attempts() -> None:
    ctx, _ = make_ctx(caller=None, caller_hash="hash-new")
    ctx.heard_number = "94028"  # live STT result for "9 أربع أصفار 28"
    short = await run(ctx, "verify_customer", account_digits="94028")
    assert short["status"] == "wrong_length" and short["number_heard"] == "94028" and ctx.verify_attempts == 0
    ctx.heard_number = "9000123"  # a well-formed number that is not ours: a real attempt
    miss = await run(ctx, "verify_customer", account_digits="9000123")
    assert miss["status"] == "not_matched" and ctx.verify_attempts == 1 and "9000123" in miss["instruction"]


async def test_a_registered_mobile_given_as_account_digits_is_checked_as_a_phone() -> None:
    ctx, loaded = make_ctx(caller=None, caller_hash="hash-new")
    payload = await run(ctx, "verify_customer", account_digits="999000000006")
    assert payload["status"] == "verified" and loaded == ["SYN-CUST-0006:registered_phone"]


async def test_unknown_caller_full_account_number_or_registered_phone() -> None:
    by_account, loaded = make_ctx(caller=None, caller_hash="hash-new")
    payload = await run(by_account, "verify_customer", account_digits="9 0 0 0 0 0 6")
    assert payload["status"] == "verified" and loaded == ["SYN-CUST-0006:account_number"]

    by_phone, loaded = make_ctx(caller=None, caller_hash="hash-new")
    by_phone.vault.capture("رقمي 999000000006")  # the turn's raw text; the LLM only sees [REDACTED_...]
    payload = await run(by_phone, "verify_customer", use_spoken_phone=True)
    assert payload["status"] == "verified" and loaded == ["SYN-CUST-0006:registered_phone"]


SARA: dict[str, Any] = {
    "full_name": "سارة أحمد",
    "governorate": "القاهرة",
    "area": "مدينة نصر",
    "request": "home_internet",
    "address": "شارع عباس العقاد عمارة 12 الدور الرابع",
}


async def register(ctx: ToolContext, **overrides: Any) -> dict[str, Any]:
    """Read-back call, then the confirmed call with the same details."""
    args = {**SARA, **overrides}
    first = await run(ctx, "register_customer", **args, confirmed=False)
    if first["status"] != "confirm_details":
        return first
    return await run(ctx, "register_customer", **args, confirmed=True)


async def test_new_customer_registration_rules() -> None:
    customers = FakeCustomers(HANI)
    ctx, loaded = make_ctx(caller=None, caller_hash="hash-new", customers=customers)
    payload = await register(ctx)
    assert payload["status"] == "registered" and payload["customer_name"] == "سارة"
    assert customers.registered[0].phone_hash == "hash-new" and loaded == ["new-1:new"]
    assert ctx.identity_verified and ctx.identity_method == "new"
    assert "create_ticket" in payload["instruction"]
    assert customers.details[0]["governorate"] == "القاهرة" and customers.details[0]["area"] == "مدينة نصر"

    known, _ = make_ctx(caller=HANI)  # an existing customer's number cannot be re-registered
    assert (await register(known, full_name="حد تاني خالص"))["status"] == "number_belongs_to_customer"

    anonymous, _ = make_ctx(caller=None, caller_hash="")
    assert (await register(anonymous, phone_source="spoken"))["status"] == "need_phone"
    anonymous.vault.capture("رقمي 999000000006")  # belongs to هاني
    assert (await register(anonymous, phone_source="spoken"))["status"] == "number_belongs_to_customer"
    assert customers.registered[1:] == []


async def test_registration_requires_read_back_and_unchanged_details() -> None:
    customers = FakeCustomers(HANI)
    ctx, _ = make_ctx(caller=None, caller_hash="hash-new", customers=customers)
    # The model cannot skip the read-back by sending confirmed=true straight away.
    skipped = await run(ctx, "register_customer", **SARA, confirmed=True)
    assert skipped["status"] == "confirm_details" and customers.registered == []
    read_back = skipped["read_back"]
    assert read_back["full_name"] == "سارة أحمد" and read_back["phone_ending"] == "0006"
    # Details changed after the read-back (e.g. the caller corrected the area) -> read back again.
    changed = await run(ctx, "register_customer", **{**SARA, "area": "مصر الجديدة"}, confirmed=True)
    assert changed["status"] == "details_changed_confirm_again" and customers.registered == []
    done = await run(ctx, "register_customer", **{**SARA, "area": "مصر الجديدة"}, confirmed=True)
    assert done["status"] == "registered" and customers.details[0]["area"] == "مصر الجديدة"


async def test_registration_needs_full_name_and_address_for_installation() -> None:
    ctx, _ = make_ctx(caller=None, caller_hash="hash-new", customers=FakeCustomers())
    assert (await register(ctx, full_name="سارة"))["status"] == "need_full_name"
    assert (await register(ctx, address=None))["status"] == "need_address"
    # A mobile line needs no address.
    assert (await register(ctx, request="mobile_line", address=None))["status"] == "registered"


async def test_existing_customer_who_fails_verification_is_not_registered_again() -> None:
    customers = FakeCustomers(HANI)
    ctx, _ = make_ctx(caller=None, caller_hash="hash-other", customers=customers)
    miss = await run(ctx, "verify_customer", account_digits="9000123")  # an account number that does not match
    assert miss["status"] == "not_matched" and "register_customer" not in miss["instruction"]
    blocked = await register(ctx)
    assert blocked["status"] == "existing_customer_unverified" and "colleague" in blocked["instruction"]
    assert customers.registered == []


async def test_unregistered_mobile_may_still_register_as_new() -> None:
    # "Your number?" -> not on file: that is what a genuinely new caller looks like.
    customers = FakeCustomers(HANI)
    ctx, _ = make_ctx(caller=None, caller_hash="hash-other", customers=customers)
    ctx.vault.capture("رقمي 01012345678")
    miss = await run(ctx, "verify_customer", use_spoken_phone=True)
    assert miss["status"] == "not_matched" and "register_customer" in miss["instruction"]
    assert (await register(ctx))["status"] == "registered"


async def test_spoken_contact_number_is_validated_normalized_and_encrypted() -> None:
    from app.core.pii_crypto import PiiCipher
    from app.tools.identity import normalize_mobile

    assert normalize_mobile("٠١٠ ١٢٣٤ ٥٦٧٨") == "+201012345678"
    assert normalize_mobile("00201512345678") == "+201512345678"
    assert normalize_mobile("0101234567") is None  # one digit short (misheard)
    assert normalize_mobile("01312345678") is None  # not a mobile prefix

    cipher = PiiCipher(b"k" * 32)
    customers = FakeCustomers()
    hashed: list[str] = []
    ctx, _ = make_ctx(caller=None, caller_hash="", customers=customers, encrypt_pii=cipher.encrypt)
    ctx.hash_phone = lambda p: hashed.append(p) or f"hash-{p}"  # type: ignore[func-returns-value]
    ctx.vault.capture("رقمي 0101234567")
    assert (await register(ctx, phone_source="spoken"))["status"] == "need_phone"
    ctx.vault.capture("لا رقمي 01012345678")
    assert (await register(ctx, phone_source="spoken"))["status"] == "registered"
    assert hashed[-1] == "+201012345678"  # same form as the ACS caller ID, so a later call matches
    stored = customers.details[0]
    assert "01012345678" not in json.dumps(stored) and "عمارة" not in json.dumps(stored, ensure_ascii=False)
    assert cipher.decrypt(stored["contact_phone_enc"], "contact_phone") == "+201012345678"
    assert cipher.decrypt(stored["address_enc"], "address") == SARA["address"]


async def test_caller_id_registration_keeps_the_answer_time_ciphertext() -> None:
    customers = FakeCustomers()
    ctx, _ = make_ctx(caller=None, caller_hash="hash-new", customers=customers, caller_phone_enc="v1:sealed")
    assert (await register(ctx, request="mobile_line", address=None))["status"] == "registered"
    assert customers.details[0]["contact_phone_enc"] == "v1:sealed" and customers.details[0]["address_enc"] is None


async def test_identity_not_required_without_customer_database() -> None:
    ctx, _ = make_ctx(caller=None)
    ctx.identity_required = False
    assert ctx.identity_gate() is None
    assert (await run(ctx, "verify_customer", account_digits="0006"))["status"] == "not_required"


def test_spoken_name() -> None:
    assert spoken_name("Synthetic Customer 0006 (هاني)") == "هاني"
    assert spoken_name("سارة أحمد") == "سارة"
    assert spoken_name(None) == ""
