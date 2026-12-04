"""Historical-ticket import into the real SQL models (SQLite engine) and the agent's real lookup
path: caller phone -> phone hash -> customer -> tickets -> match_ticket tool."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select

from app.core.security import SecureVault
from app.database.models import Customer, Ticket
from app.database.repositories.calls import CustomerRepository, hash_phone
from app.database.repositories.tickets import TicketRepository, describe_tickets
from app.database.seed_import import Dataset, import_dataset, purge_synthetic
from app.intelligence.escalation import EscalationPolicy
from app.llm.output_validator import OutputValidator
from app.tools import build_default_registry
from app.tools.context import ToolContext
from tests.fixtures.fakes import tool_call

pytestmark = pytest.mark.integration
DATA = Path(__file__).resolve().parents[2] / "data" / "seed" / "historical_tickets"
PEPPER = b"test-only-pepper"


@pytest.fixture
def ds() -> Dataset:
    if not (DATA / "tickets.jsonl").exists():
        pytest.skip("seed data not generated (python -m scripts.generate_ticket_dataset)")
    return Dataset.load(DATA)


async def _count(db: Any, model: Any) -> int:
    async with db.session() as s:
        return int(await s.scalar(select(func.count()).select_from(model)))


async def test_import_is_idempotent(database, ds: Dataset) -> None:
    first = await import_dataset(database, ds, PEPPER)
    assert first.inserted == {"customers": len(ds.customers), "calls": len(ds.calls), "tickets": len(ds.tickets)}
    second = await import_dataset(database, ds, PEPPER)
    assert not second.inserted and not second.updated
    assert second.unchanged == {"customers": len(ds.customers), "calls": len(ds.calls), "tickets": len(ds.tickets)}
    changed = copy.deepcopy(ds)
    reopened = next(t for t in changed.tickets if t["status"] == "resolved")
    reopened["status"], reopened["resolved_at"] = "in_progress", None  # a source-file update is applied
    third = await import_dataset(database, changed, PEPPER)
    assert third.updated == {"tickets": 1} and await _count(database, Ticket) == len(ds.tickets)


async def test_seeded_caller_is_recognised_and_ticket_history_matched(database, ds: Dataset) -> None:
    await import_dataset(database, ds, PEPPER)
    # A customer with an open internet-outage ticket, as the live call path would see it.
    target = next(
        t for t in ds.tickets if t["subcategory"] == "internet_outage" and t["status"] in ("open", "in_progress")
    )
    customer = next(c for c in ds.customers if c["id"] == target["customer_id"])
    found = await CustomerRepository(database).find_by_phone_hash(hash_phone(customer["synthetic_test_phone"], PEPPER))
    assert found is not None and found.id == customer["id"]
    history = await TicketRepository(database).for_customer(found.id)
    refs = {t.ticket_ref for t in history}
    assert target["ticket_ref"] in refs
    n_open = sum(t.status in ("open", "in_progress") for t in history)
    assert all(t.status in ("open", "in_progress") for t in history[:n_open])  # open tickets first
    text = describe_tickets(history)
    assert target["ticket_ref"] in text and "last action:" in text

    ctx = ToolContext(
        "call-live",
        found.id,
        "ar-EG",
        SecureVault(),
        OutputValidator(),
        EscalationPolicy(),
        None,
        TicketRepository(database),
        None,
        _no_handoff,
        known_tickets=history,
    )
    reg = build_default_registry()
    open_outages = {
        t["ticket_ref"]
        for t in ds.tickets
        if t["customer_id"] == found.id
        and t["subcategory"] == "internet_outage"
        and t["status"] in ("open", "in_progress")
    }
    # Colloquial Egyptian Arabic and formal Arabic both resume the open outage ticket.
    for i, wording in enumerate(["النت عندي قاطع خالص من امبارح", "انقطاع خدمة الإنترنت المنزلي"]):
        result = await reg.execute(tool_call("match_ticket", f"m{i}", category="technical", issue_summary=wording), ctx)
        assert result.payload["match"] == "high", wording
        assert result.payload["ticket"]["ticket_ref"] in open_outages
    # A different issue of the same customer is not matched to the outage ticket as "high".
    other = await reg.execute(
        tool_call("match_ticket", "m9", category="billing", issue_summary="الكارت اتخصم مرتين على الفاتورة"), ctx
    )
    assert other.payload["match"] != "high" or other.payload["ticket"]["ticket_ref"] not in open_outages


async def _no_handoff(reason: str, summary: str) -> dict[str, Any]:
    return {"status": "unavailable"}


async def test_customers_without_tickets_and_unknown_callers(database, ds: Dataset) -> None:
    await import_dataset(database, ds, PEPPER)
    with_tickets = {t["customer_id"] for t in ds.tickets}
    empty = next(c for c in ds.customers if c["id"] not in with_tickets)
    repo = CustomerRepository(database)
    row = await repo.find_by_phone_hash(hash_phone(empty["synthetic_test_phone"], PEPPER))
    assert row is not None and await TicketRepository(database).for_customer(row.id) == []
    assert await repo.find_by_phone_hash(hash_phone("+999000999999", PEPPER)) is None
    # A different pepper (another deployment) must not match: hashes are deployment-specific.
    assert await repo.find_by_phone_hash(hash_phone(empty["synthetic_test_phone"], b"other")) is None


async def test_bind_test_phone_and_never_touch_real_customers(database, ds: Dataset) -> None:
    tester = "+201000000777"
    victim = ds.customers[1]
    real_hash = hash_phone(victim["synthetic_test_phone"], PEPPER)
    async with database.transaction() as s:  # a non-synthetic customer already owns that hash
        s.add(Customer(id="real-customer-1", phone_hash=real_hash, phone_masked="+***0002", display_name="Real"))
    report = await import_dataset(database, ds, PEPPER, bind_phones={ds.customers[0]["id"]: tester})
    assert report.bound_test_phones == 1 and any(victim["id"] in s for s in report.skipped)
    async with database.session() as s:
        real = await s.get(Customer, "real-customer-1")
        assert real is not None and real.display_name == "Real"
        assert await s.get(Customer, victim["id"]) is None
    row = await CustomerRepository(database).find_by_phone_hash(hash_phone(tester, PEPPER))
    assert row is not None and row.id == ds.customers[0]["id"] and "0777" in row.phone_masked
    stored = json.dumps([c for c in ds.customers])
    assert tester not in stored


async def test_guards_and_purge(database, ds: Dataset) -> None:
    with pytest.raises(PermissionError):
        await import_dataset(database, ds, PEPPER, is_production=True)
    with pytest.raises(ValueError, match="PEPPER"):
        await import_dataset(database, ds, b"")
    await import_dataset(database, ds, PEPPER)
    tickets = TicketRepository(database)
    live = await tickets.create_idempotent(
        call_id=ds.calls[0]["id"], customer_id=None, category="other", summary="a real ticket created by a live call"
    )
    purged = await purge_synthetic(database)
    assert purged["tickets"] == len(ds.tickets)  # only SYN- tickets
    assert purged["calls"] == len(ds.calls) - 1  # the call referenced by the live ticket is kept (FK)
    assert await tickets.get_by_ref(live.ticket.ticket_ref) is not None  # non-synthetic ticket kept


def test_date_shift_keeps_relative_ages(ds: Dataset) -> None:
    shifted = ds.shifted(timedelta(days=30))
    a = datetime.fromisoformat(ds.tickets[0]["created_at"].replace("Z", "+00:00"))
    b = datetime.fromisoformat(shifted.tickets[0]["created_at"].replace("Z", "+00:00"))
    assert b - a == timedelta(days=30) and b.tzinfo == UTC
