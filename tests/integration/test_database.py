"""Repositories on the production SQLAlchemy models (SQLite engine; Azure SQL not available locally)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from app.database.models import Call
from app.database.repositories.calls import CallRepository, CustomerRepository, hash_phone
from app.database.repositories.post_call import PostCallRepository
from app.database.repositories.tickets import TicketRepository, issue_fingerprint

pytestmark = pytest.mark.integration


async def _call(db, call_id: str = "call-1") -> None:
    await CallRepository(db).create(Call(id=call_id, started_at=datetime.now(UTC)))


async def test_ticket_creation_is_idempotent_under_concurrent_retries(database) -> None:
    await _call(database)
    repo = TicketRepository(database)
    results = await asyncio.gather(
        *(
            repo.create_idempotent(
                call_id="call-1",
                customer_id=None,
                category="technical",
                summary="Internet down since yesterday evening",
            )
            for _ in range(8)
        )
    )
    refs = {r.ticket.ticket_ref for r in results}
    assert len(refs) == 1
    assert sum(r.created for r in results) == 1
    assert len(await repo.for_call("call-1")) == 1


def test_fingerprint_is_order_and_filler_insensitive() -> None:
    a = issue_fingerprint("technical", "النت قاطع من امبارح في البيت")
    b = issue_fingerprint("Technical", "في البيت النت قاطع من امبارح يعني")
    c = issue_fingerprint("billing", "النت قاطع من امبارح في البيت")
    assert a == b and a != c


async def test_customer_get_or_create_race(database) -> None:
    repo = CustomerRepository(database)
    phone_hash = hash_phone("+201001234567", b"pepper")
    results = await asyncio.gather(*(repo.get_or_create(phone_hash, "+***4567", "ar-EG") for _ in range(5)))
    assert len({c.id for c, _ in results}) == 1


async def test_customer_lookup_by_account_digits_and_registration(database) -> None:
    from app.database.models import Customer

    repo = CustomerRepository(database)
    async with database.transaction() as session:
        session.add_all(
            [
                Customer(id="c-6", phone_hash="h6", phone_masked="+***0006", account_number="OC-ACC-9000006"),
                Customer(id="c-16", phone_hash="h16", phone_masked="+***0016", account_number="OC-ACC-9000016"),
                Customer(id="c-n1", phone_hash="hn1", phone_masked="+***1111"),  # no account (NULLs may repeat)
                Customer(id="c-n2", phone_hash="hn2", phone_masked="+***2222"),
            ]
        )
    assert (await repo.find_by_account_digits("9000006")).id == "c-6"  # type: ignore[union-attr]
    assert (await repo.find_by_account_digits("OC ACC ٩٠٠٠٠١٦")).id == "c-16"  # type: ignore[union-attr]
    assert await repo.find_by_account_digits("000006") is None  # suffix only, not the whole number
    assert await repo.find_by_account_digits("0006") is None  # too short to identify anyone
    created = await asyncio.gather(*(repo.register("h-new", "+***9999", "سارة", "ar-EG") for _ in range(4)))
    assert len({c.id for c, _ in created}) == 1 and sum(flag for _, flag in created) == 1
    existing, was_created = await repo.register("h6", "+***0006", "حد تاني", "ar-EG")
    assert existing.id == "c-6" and not was_created


async def test_registration_details_are_stored_encrypted(database) -> None:
    from app.core.pii_crypto import PiiCipher

    cipher = PiiCipher(b"\x03" * 32)
    repo = CustomerRepository(database)
    customer, created = await repo.register(
        "h-reg",
        "+***5678",
        "سارة أحمد",
        "ar-EG",
        contact_phone_enc=cipher.encrypt("+201012345678", "contact_phone"),
        address_enc=cipher.encrypt("شارع عباس العقاد عمارة 12", "address"),
        governorate="القاهرة",
        area="مدينة نصر",
    )
    assert created
    row = await repo.find_by_phone_hash("h-reg")
    assert row is not None and row.governorate == "القاهرة" and row.area == "مدينة نصر"
    assert "201012345678" not in (row.contact_phone_enc or "")
    assert cipher.decrypt(row.contact_phone_enc or "", "contact_phone") == "+201012345678"
    assert cipher.decrypt(row.address_enc or "", "address") == "شارع عباس العقاد عمارة 12"


async def test_transcript_messages_idempotent(database) -> None:
    await _call(database, "call-2")
    repo = CallRepository(database)
    msgs = [{"seq": i, "role": "user", "text": f"نص {i}"} for i in range(1, 4)]
    assert await repo.save_messages("call-2", msgs) == 3
    assert await repo.save_messages("call-2", msgs + [{"seq": 4, "role": "assistant", "text": "رد"}]) == 1


async def test_processed_event_ledger_exactly_once(database) -> None:
    ledger = PostCallRepository(database)
    results = await asyncio.gather(*(ledger.mark_processed("post-call-v1", "evt-1") for _ in range(6)))
    assert sum(results) == 1
    assert await ledger.already_processed("post-call-v1", "evt-1")


async def test_mark_ended_computes_duration_once(database) -> None:
    await _call(database, "call-3")
    repo = CallRepository(database)
    await repo.mark_ended("call-3", "caller_hung_up")
    first = await repo.get("call-3")
    await repo.mark_ended("call-3", "other")
    second = await repo.get("call-3")
    assert first and second and second.end_reason == "caller_hung_up" and second.duration_s is not None
