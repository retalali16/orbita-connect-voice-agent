"""Customers, calls, sessions, transcript messages, tool executions and transfers."""

from __future__ import annotations

import hashlib
import hmac
import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.database.connection import Database
from app.database.models import (
    Call,
    CallSession,
    CallTransfer,
    ConversationMessage,
    Customer,
    ToolExecution,
)

logger = logging.getLogger(__name__)


def hash_phone(phone: str, pepper: bytes) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    return hmac.new(pepper, digits.encode(), hashlib.sha256).hexdigest()


def hash_identifier(value: str, pepper: bytes) -> str:
    """HMAC of an opaque identifier (e.g. an ACS participant raw id, which embeds the phone number)."""
    return hmac.new(pepper, value.encode(), hashlib.sha256).hexdigest()


def only_digits(text: str) -> str:
    from app.core.security import normalize_digits

    return "".join(ch for ch in normalize_digits(text) if ch.isdigit())


def spoken_name(display_name: str | None) -> str:
    """Name to address the caller by. Synthetic records look like "Synthetic Customer 0006 (هاني)"."""
    if not display_name:
        return ""
    if "(" in display_name and display_name.rstrip().endswith(")"):
        return display_name.rsplit("(", 1)[1].rstrip(") ").strip()
    return display_name.split()[0]


def mask_phone(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    return f"+***{digits[-4:]}" if len(digits) >= 4 else "***"


class CustomerRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def find_by_phone_hash(self, phone_hash: str) -> Customer | None:
        async with self._db.session() as session:
            result: Customer | None = await session.scalar(select(Customer).where(Customer.phone_hash == phone_hash))
            return result

    async def get_or_create(self, phone_hash: str, phone_masked: str, language: str | None) -> tuple[Customer, bool]:
        existing = await self.find_by_phone_hash(phone_hash)
        if existing is not None:
            return existing, False
        customer = Customer(
            id=str(uuid.uuid4()), phone_hash=phone_hash, phone_masked=phone_masked, preferred_language=language
        )
        try:
            async with self._db.transaction() as session:
                session.add(customer)
            return customer, True
        except IntegrityError:
            raced = await self.find_by_phone_hash(phone_hash)
            if raced is None:
                raise
            return raced, False

    async def find_by_account_digits(self, digits: str) -> Customer | None:
        """Customer whose account number has exactly these digits (prefix letters ignored:
        callers read "OC-ACC-9000006" as "9000006"). Requires at least 6 digits."""
        digits = only_digits(digits)
        if len(digits) < 6:
            return None
        async with self._db.session() as session:
            rows = (await session.scalars(select(Customer).where(Customer.account_number.like(f"%{digits}")))).all()
        matches = [c for c in rows if only_digits(c.account_number or "") == digits]
        return matches[0] if len(matches) == 1 else None

    async def register(
        self,
        phone_hash: str,
        phone_masked: str,
        display_name: str,
        language: str | None,
        *,
        contact_phone_enc: str | None = None,
        address_enc: str | None = None,
        governorate: str | None = None,
        area: str | None = None,
    ) -> tuple[Customer, bool]:
        """New customer registered by the agent. Returns (customer, created); an existing
        customer with the same phone hash is returned unchanged (created=False). Contact phone
        and address arrive already encrypted."""
        existing = await self.find_by_phone_hash(phone_hash)
        if existing is not None:
            return existing, False
        customer = Customer(
            id=str(uuid.uuid4()),
            phone_hash=phone_hash,
            phone_masked=phone_masked,
            display_name=display_name,
            preferred_language=language,
            contact_phone_enc=contact_phone_enc,
            address_enc=address_enc,
            governorate=governorate,
            area=area,
        )
        try:
            async with self._db.transaction() as session:
                session.add(customer)
            return customer, True
        except IntegrityError:
            raced = await self.find_by_phone_hash(phone_hash)
            if raced is None:
                raise
            return raced, False

    async def set_language(self, customer_id: str, language: str) -> None:
        async with self._db.transaction() as session:
            customer = await session.get(Customer, customer_id)
            if customer is not None:
                customer.preferred_language = language


class CallRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create(self, call: Call) -> bool:
        """Insert; returns False if the call already exists (duplicate IncomingCall delivery)."""
        try:
            async with self._db.transaction() as session:
                session.add(call)
            return True
        except IntegrityError:
            return False

    async def get(self, call_id: str) -> Call | None:
        async with self._db.session() as session:
            result: Call | None = await session.get(Call, call_id)
            return result

    async def find_by_server_call_id(self, server_call_id: str) -> Call | None:
        async with self._db.session() as session:
            result: Call | None = await session.scalar(select(Call).where(Call.server_call_id == server_call_id))
            return result

    async def update(self, call_id: str, **fields: Any) -> None:
        async with self._db.transaction() as session:
            call = await session.get(Call, call_id)
            if call is None:
                raise LookupError(f"call {call_id} not found")
            for key, value in fields.items():
                setattr(call, key, value)

    async def mark_ended(self, call_id: str, reason: str, status: str = "ended") -> None:
        async with self._db.transaction() as session:
            call = await session.get(Call, call_id)
            if call is None or call.ended_at is not None:
                return
            now = datetime.now(UTC)
            call.ended_at = now
            call.end_reason = reason
            if call.status == "active":
                call.status = status
            started = call.started_at if call.started_at.tzinfo else call.started_at.replace(tzinfo=UTC)
            call.duration_s = (now - started).total_seconds()

    async def record_session(self, session_row: CallSession) -> None:
        async with self._db.transaction() as session:
            session.add(session_row)

    async def save_messages(self, call_id: str, messages: Sequence[dict[str, Any]]) -> int:
        """Idempotent bulk insert keyed by (call_id, seq): re-delivery inserts nothing new."""
        if not messages:
            return 0
        rows = [
            {
                "call_id": call_id,
                "seq": int(m["seq"]),
                "role": m["role"],
                "text": m["text"],
                "language": m.get("language"),
                "offset_ms": m.get("offset_ms"),
                "duration_ms": m.get("duration_ms"),
                "interrupted": bool(m.get("interrupted", False)),
                "created_at": datetime.now(UTC),
            }
            for m in messages
        ]
        async with self._db.transaction() as session:
            existing = set(
                (
                    await session.scalars(select(ConversationMessage.seq).where(ConversationMessage.call_id == call_id))
                ).all()
            )
            new_rows = [r for r in rows if r["seq"] not in existing]
            if new_rows:
                session.add_all(ConversationMessage(**r) for r in new_rows)
        return len(new_rows)

    async def record_tool_execution(self, row: ToolExecution) -> None:
        try:
            async with self._db.transaction() as session:
                session.add(row)
        except IntegrityError:
            logger.debug("tool execution already recorded", extra={"tool_call_id": row.tool_call_id})

    async def create_transfer(self, row: CallTransfer) -> None:
        async with self._db.transaction() as session:
            session.add(row)

    async def complete_transfer(
        self,
        operation_context: str,
        status: str,
        result_code: int | None = None,
        sub_code: int | None = None,
        message: str | None = None,
    ) -> bool:
        async with self._db.transaction() as session:
            row = await session.scalar(select(CallTransfer).where(CallTransfer.operation_context == operation_context))
            if row is None or row.status != "requested":
                return False
            row.status = status
            row.result_code, row.sub_code, row.message = result_code, sub_code, message
            row.completed_at = datetime.now(UTC)
        return True
