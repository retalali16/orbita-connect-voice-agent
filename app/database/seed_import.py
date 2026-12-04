"""Validation and idempotent import of the synthetic historical-ticket dataset into SQL.

Uploading the dataset files to Blob Storage archives them; it does *not* make tickets visible
to the agent. The agent reads tickets from SQL (``TicketRepository.for_customer``) after looking
the caller up by phone hash (``CustomerRepository.find_by_phone_hash``). This module writes the
dataset into exactly those tables so the real lookup path - caller -> customer -> tickets ->
``match_ticket`` - works for seeded records.

Safety rules:

* only identifiers with the ``SYN-`` prefix are written, updated or purged;
* an existing non-synthetic customer that already owns a computed phone hash is never touched
  (the synthetic customer is skipped and reported);
* phone hashes are computed with the configured pepper at import time and never written to
  files or logs; the importer refuses to run without a pepper;
* production / staging environments require an explicit ``allow_production=True``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from app.database.connection import Database
from app.database.models import Call, Customer, Ticket
from app.database.repositories.calls import hash_phone, mask_phone
from app.database.repositories.tickets import (
    TICKET_CATEGORIES,
    TICKET_PRIORITIES,
    TICKET_STATUSES,
    issue_fingerprint,
)

PREFIX = "SYN-"
_TICKET_COLUMNS = (
    "customer_id",
    "call_id",
    "last_call_id",
    "issue_fingerprint",
    "category",
    "summary",
    "status",
    "priority",
    "created_at",
    "updated_at",
    "resolved_at",
    "notes",
)


def _dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class Dataset:
    customers: list[dict[str, Any]]
    calls: list[dict[str, Any]]
    tickets: list[dict[str, Any]]

    @classmethod
    def load(cls, directory: Path) -> Dataset:
        return cls(
            load_jsonl(directory / "customers.jsonl"),
            load_jsonl(directory / "calls.jsonl"),
            load_jsonl(directory / "tickets.jsonl"),
        )

    def shifted(self, delta: timedelta) -> Dataset:
        """Same dataset with every timestamp moved by ``delta`` (keeps relative ages realistic)."""

        def shift(row: dict[str, Any], keys: Iterable[str]) -> dict[str, Any]:
            out = dict(row)
            for k in keys:
                value = _dt(out.get(k))
                if value is not None:
                    out[k] = (value + delta).isoformat()
            return out

        return Dataset(
            [shift(c, ("created_at",)) for c in self.customers],
            [shift(c, ("started_at", "ended_at")) for c in self.calls],
            [shift(t, ("created_at", "updated_at", "resolved_at", "last_activity_at")) for t in self.tickets],
        )


def validate(ds: Dataset, now: datetime | None = None) -> list[str]:
    """Schema and integrity checks; returns a list of problems (empty = valid)."""
    now = now or datetime.now(UTC) + timedelta(days=1)
    errors: list[str] = []
    cust_ids = [c.get("id", "") for c in ds.customers]
    call_ids = [c.get("id", "") for c in ds.calls]
    refs = [t.get("ticket_ref", "") for t in ds.tickets]
    for kind, ids in (("customer", cust_ids), ("call", call_ids), ("ticket", refs)):
        dupes = [i for i, n in Counter(ids).items() if n > 1]
        if dupes:
            errors.append(f"duplicate {kind} ids: {dupes[:5]}")
        bad = [i for i in ids if not str(i).startswith(PREFIX)]
        if bad:
            errors.append(f"{kind} ids without the {PREFIX} prefix: {bad[:5]}")
    phones = [c.get("synthetic_test_phone", "") for c in ds.customers]
    if any(not str(p).startswith("+999") for p in phones):
        errors.append("synthetic_test_phone must use the unassigned +999 country code")
    if len(set(phones)) != len(phones):
        errors.append("duplicate synthetic_test_phone values")
    for c in ds.customers:
        if not c.get("synthetic"):
            errors.append(f"customer {c.get('id')} is not marked synthetic")
        if len(c.get("id", "")) > 36:
            errors.append(f"customer id too long for customers.id: {c.get('id')}")
        if c.get("preferred_language") not in ("ar-EG", "en-US"):
            errors.append(f"customer {c.get('id')}: unsupported preferred_language")
    known_customers, known_calls = set(cust_ids), set(call_ids)
    call_owner = {c["id"]: c.get("customer_id") for c in ds.calls}
    for c in ds.calls:
        if c.get("customer_id") not in known_customers:
            errors.append(f"call {c['id']} references unknown customer {c.get('customer_id')}")
        started, ended = _dt(c.get("started_at")), _dt(c.get("ended_at"))
        if started is None or (ended is not None and ended < started):
            errors.append(f"call {c['id']}: inconsistent start/end")
    fingerprints = Counter((t.get("call_id"), t.get("issue_fingerprint")) for t in ds.tickets)
    if any(n > 1 for n in fingerprints.values()):
        errors.append("UNIQUE(call_id, issue_fingerprint) would be violated")
    for t in ds.tickets:
        ref = t.get("ticket_ref", "?")
        if not t.get("synthetic"):
            errors.append(f"{ref}: not marked synthetic")
        if len(ref) > 20:
            errors.append(f"{ref}: ticket_ref longer than 20 characters")
        for key in (
            "customer_id",
            "call_id",
            "category",
            "summary",
            "status",
            "priority",
            "created_at",
            "updated_at",
            "issue_fingerprint",
        ):
            if not t.get(key):
                errors.append(f"{ref}: missing {key}")
        if t.get("category") not in TICKET_CATEGORIES:
            errors.append(f"{ref}: invalid category {t.get('category')}")
        if t.get("status") not in TICKET_STATUSES:
            errors.append(f"{ref}: invalid status {t.get('status')}")
        if t.get("priority") not in TICKET_PRIORITIES:
            errors.append(f"{ref}: invalid priority {t.get('priority')}")
        if t.get("customer_id") not in known_customers:
            errors.append(f"{ref}: unknown customer {t.get('customer_id')}")
        for key in ("call_id", "last_call_id"):
            if t.get(key) and t[key] not in known_calls:
                errors.append(f"{ref}: {key} {t[key]} not in calls.jsonl")
            elif t.get(key) and call_owner.get(t[key]) != t.get("customer_id"):
                errors.append(f"{ref}: {key} belongs to another customer")
        if (
            t.get("category")
            and t.get("summary")
            and t.get("issue_fingerprint") != issue_fingerprint(t["category"], t["summary"])
        ):
            errors.append(f"{ref}: issue_fingerprint does not match the application's fingerprint function")
        created, updated, resolved = _dt(t.get("created_at")), _dt(t.get("updated_at")), _dt(t.get("resolved_at"))
        if created and updated and updated < created:
            errors.append(f"{ref}: updated_at before created_at")
        if created and created > now:
            errors.append(f"{ref}: created_at in the future")
        if t.get("status") in ("resolved", "closed") and resolved is None:
            errors.append(f"{ref}: {t['status']} ticket without resolved_at")
        if t.get("status") in ("open", "in_progress") and resolved is not None:
            errors.append(f"{ref}: open ticket with resolved_at")
        if resolved and created and resolved < created:
            errors.append(f"{ref}: resolved_at before created_at")
        if resolved and updated and resolved > updated:
            errors.append(f"{ref}: resolved_at after updated_at")
    statuses = {t.get("status") for t in ds.tickets}
    if not statuses & {"open", "in_progress"} or not statuses & {"resolved", "closed"}:
        errors.append("dataset must contain both open and resolved tickets")
    return errors


@dataclass
class ImportReport:
    inserted: Counter[str] = field(default_factory=Counter)
    updated: Counter[str] = field(default_factory=Counter)
    unchanged: Counter[str] = field(default_factory=Counter)
    skipped: list[str] = field(default_factory=list)
    bound_test_phones: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "inserted": dict(self.inserted),
            "updated": dict(self.updated),
            "unchanged": dict(self.unchanged),
            "skipped": self.skipped,
            "bound_test_phones": self.bound_test_phones,
        }


def _assign(row: Any, values: dict[str, Any]) -> bool:
    changed = False
    for key, value in values.items():
        current = getattr(row, key)
        if isinstance(current, datetime) and isinstance(value, datetime):
            same = current.replace(tzinfo=current.tzinfo or UTC) == value
        else:
            same = current == value
        if not same:
            setattr(row, key, value)
            changed = True
    return changed


async def import_dataset(
    db: Database,
    ds: Dataset,
    pepper: bytes,
    *,
    bind_phones: dict[str, str] | None = None,
    allow_production: bool = False,
    is_production: bool = False,
) -> ImportReport:
    """Upsert synthetic customers, calls and tickets. Running it twice changes nothing."""
    if is_production and not allow_production:
        raise PermissionError("refusing to seed synthetic data into a production/staging database")
    if not pepper:
        raise ValueError("SECURITY_PHONE_HASH_PEPPER is required: phone hashes must match the app's lookup")
    problems = validate(ds)
    if problems:
        raise ValueError(f"dataset invalid ({len(problems)} problems), first: {problems[:3]}")
    bind_phones = bind_phones or {}
    unknown = set(bind_phones) - {c["id"] for c in ds.customers}
    if unknown:
        raise ValueError(f"--bind-test-phone refers to unknown customers: {sorted(unknown)}")
    report = ImportReport()
    skipped_customers: set[str] = set()
    async with db.transaction() as session:
        for c in ds.customers:
            phone = bind_phones.get(c["id"], c["synthetic_test_phone"])
            phone_hash = hash_phone(phone, pepper)
            owner = await session.scalar(select(Customer).where(Customer.phone_hash == phone_hash))
            if owner is not None and not owner.id.startswith(PREFIX):
                report.skipped.append(f"{c['id']}: phone hash already belongs to a non-synthetic customer")
                skipped_customers.add(c["id"])
                continue
            if owner is not None and owner.id != c["id"]:
                report.skipped.append(f"{c['id']}: phone hash already used by {owner.id}")
                skipped_customers.add(c["id"])
                continue
            if c["id"] in bind_phones:
                report.bound_test_phones += 1
            values = {
                "phone_hash": phone_hash,
                "phone_masked": mask_phone(phone),
                "display_name": c["display_name"],
                "preferred_language": c["preferred_language"],
                "account_number": c.get("account_number"),
            }
            row = await session.get(Customer, c["id"])
            if row is None:
                session.add(Customer(id=c["id"], created_at=_dt(c.get("created_at")) or datetime.now(UTC), **values))
                report.inserted["customers"] += 1
            elif _assign(row, values):
                report.updated["customers"] += 1
            else:
                report.unchanged["customers"] += 1
        await session.flush()
        for c in ds.calls:
            if c["customer_id"] in skipped_customers:
                continue
            values = {
                "customer_id": c["customer_id"],
                "caller_phone_masked": c.get("caller_phone_masked"),
                "status": c["status"],
                "language": c.get("language"),
                "started_at": _dt(c["started_at"]),
                "ended_at": _dt(c.get("ended_at")),
                "duration_s": c.get("duration_s"),
                "end_reason": c.get("end_reason"),
            }
            call_row = await session.get(Call, c["id"])
            if call_row is None:
                session.add(Call(id=c["id"], **values))
                report.inserted["calls"] += 1
            elif _assign(call_row, values):
                report.updated["calls"] += 1
            else:
                report.unchanged["calls"] += 1
        await session.flush()
        for t in ds.tickets:
            if t["customer_id"] in skipped_customers:
                continue
            values = {k: t.get(k) for k in _TICKET_COLUMNS}
            for k in ("created_at", "updated_at", "resolved_at"):
                values[k] = _dt(values[k])
            ticket_row = await session.scalar(select(Ticket).where(Ticket.ticket_ref == t["ticket_ref"]))
            if ticket_row is None:
                session.add(Ticket(ticket_ref=t["ticket_ref"], **values))
                report.inserted["tickets"] += 1
            elif _assign(ticket_row, values):
                report.updated["tickets"] += 1
            else:
                report.unchanged["tickets"] += 1
    return report


async def purge_synthetic(db: Database) -> dict[str, int]:
    """Delete only ``SYN-`` rows (tickets, then calls, then customers no longer referenced)."""
    async with db.transaction() as session:
        tickets = _rowcount(await session.execute(delete(Ticket).where(Ticket.ticket_ref.startswith(PREFIX))))
        # Live tickets created during test calls may still reference a synthetic call (FK): keep those.
        still_used = set((await session.scalars(select(Ticket.call_id).where(Ticket.call_id.startswith(PREFIX)))).all())
        call_stmt = delete(Call).where(Call.id.startswith(PREFIX))
        if still_used:
            call_stmt = call_stmt.where(Call.id.not_in(still_used))
        calls = _rowcount(await session.execute(call_stmt))
        referenced = set(
            (await session.scalars(select(Ticket.customer_id).where(Ticket.customer_id.startswith(PREFIX)))).all()
        ) | set((await session.scalars(select(Call.customer_id).where(Call.customer_id.startswith(PREFIX)))).all())
        stmt = delete(Customer).where(Customer.id.startswith(PREFIX))
        if referenced:
            stmt = stmt.where(Customer.id.not_in(referenced))
        customers = _rowcount(await session.execute(stmt))
    return {"tickets": tickets, "calls": calls, "customers": customers}


def _rowcount(result: Any) -> int:
    """Rows affected by a DML statement (CursorResult.rowcount; not on the generic Result type)."""
    return int(getattr(result, "rowcount", 0) or 0)
