"""SQLAlchemy 2.0 models for Azure SQL (portable to SQLite for local tests).

All human-language text uses ``Unicode``/``UnicodeText`` so SQL Server stores it as
``NVARCHAR`` (Arabic would be corrupted in ``VARCHAR`` columns with a non-UTF-8 collation).
Stored text is always PII-redacted; phone numbers are stored as salted SHA-256 hashes plus a
masked display form.

Idempotency keys (unique constraints):

* ``tickets (call_id, issue_fingerprint)`` – a retried ``create_ticket`` cannot duplicate.
* ``conversation_messages (call_id, seq)`` – transcript re-delivery is harmless.
* ``tool_executions (call_id, tool_call_id)``.
* ``call_transfers (operation_context)``.
* ``post_call_analyses (call_id)``.
* ``processed_events (consumer, event_id)`` – exactly-once effects for at-least-once delivery.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Unicode,
    UnicodeText,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    phone_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    phone_masked: Mapped[str] = mapped_column(String(32))
    display_name: Mapped[str | None] = mapped_column(Unicode(200))
    preferred_language: Mapped[str | None] = mapped_column(String(10))
    # Billing account number as printed on invoices (e.g. OC-ACC-9000006). Used to verify the
    # caller's identity by voice; None for customers registered by the agent (no account yet).
    account_number: Mapped[str | None] = mapped_column(String(32))
    # Registration details collected by the agent for a caller who is not a customer yet.
    # Contact phone and address are AES-GCM ciphertexts (app/core/pii_crypto.py), never plaintext.
    contact_phone_enc: Mapped[str | None] = mapped_column(String(512))
    address_enc: Mapped[str | None] = mapped_column(String(1024))
    governorate: Mapped[str | None] = mapped_column(Unicode(80))
    area: Mapped[str | None] = mapped_column(Unicode(120))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    __table_args__ = (
        # Filtered: SQL Server treats NULLs as equal in a plain unique index.
        Index(
            "ix_customers_account_number",
            "account_number",
            unique=True,
            mssql_where=text("account_number IS NOT NULL"),
            sqlite_where=text("account_number IS NOT NULL"),
        ),
    )


class Call(Base):
    __tablename__ = "calls"
    __table_args__ = (
        Index(
            "ix_calls_call_connection_id",
            "call_connection_id",
            unique=True,
            mssql_where=text("call_connection_id IS NOT NULL"),
            sqlite_where=text("call_connection_id IS NOT NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    call_connection_id: Mapped[str | None] = mapped_column(String(100))
    server_call_id: Mapped[str | None] = mapped_column(String(500))
    correlation_id: Mapped[str | None] = mapped_column(String(100), index=True)
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("customers.id"), index=True)
    caller_phone_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    caller_phone_masked: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(20), default="active")  # active|ended|transferred|failed
    language: Mapped[str | None] = mapped_column(String(10))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_reason: Mapped[str | None] = mapped_column(String(100))
    duration_s: Mapped[float | None] = mapped_column(Float)
    recording_id: Mapped[str | None] = mapped_column(String(200))
    recording_blob: Mapped[str | None] = mapped_column(String(500))
    transcript_blob: Mapped[str | None] = mapped_column(String(500))
    summary_blob: Mapped[str | None] = mapped_column(String(500))


class CallSession(Base):
    """One media-streaming session (WebSocket) of a call, with its real-time statistics."""

    __tablename__ = "call_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    replica: Mapped[str] = mapped_column(String(200))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_reason: Mapped[str | None] = mapped_column(String(100))
    frames_in: Mapped[int] = mapped_column(Integer, default=0)
    frames_out: Mapped[int] = mapped_column(Integer, default=0)
    barge_ins: Mapped[int] = mapped_column(Integer, default=0)
    turns: Mapped[int] = mapped_column(Integer, default=0)
    latency: Mapped[dict[str, Any] | None] = mapped_column(JSON)


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"
    __table_args__ = (UniqueConstraint("call_id", "seq", name="uq_message_call_seq"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(16))  # user|assistant|tool|system
    text: Mapped[str] = mapped_column(UnicodeText)  # redacted
    language: Mapped[str | None] = mapped_column(String(10))
    offset_ms: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    interrupted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        UniqueConstraint("call_id", "issue_fingerprint", name="uq_ticket_call_fingerprint"),
        Index("ix_ticket_customer_status", "customer_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_ref: Mapped[str] = mapped_column(String(20), unique=True)
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("customers.id"))
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    issue_fingerprint: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(50))
    summary: Mapped[str] = mapped_column(UnicodeText)  # redacted
    status: Mapped[str] = mapped_column(String(20), default="open")  # open|in_progress|resolved|closed
    priority: Mapped[str] = mapped_column(String(10), default="normal")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_call_id: Mapped[str | None] = mapped_column(String(36))
    notes: Mapped[str | None] = mapped_column(UnicodeText)


class ToolExecution(Base):
    __tablename__ = "tool_executions"
    __table_args__ = (UniqueConstraint("call_id", "tool_call_id", name="uq_tool_call"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    tool_call_id: Mapped[str] = mapped_column(String(100))
    tool_name: Mapped[str] = mapped_column(String(50))
    arguments: Mapped[dict[str, Any] | None] = mapped_column(JSON)  # redacted
    status: Mapped[str] = mapped_column(String(20))  # success|error|timeout|cancelled
    result_summary: Mapped[str | None] = mapped_column(UnicodeText)
    error: Mapped[str | None] = mapped_column(Unicode(1000))
    latency_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CallTransfer(Base):
    __tablename__ = "call_transfers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    operation_context: Mapped[str] = mapped_column(String(100), unique=True)
    target_masked: Mapped[str] = mapped_column(String(100))
    reason: Mapped[str] = mapped_column(String(100))
    summary: Mapped[str | None] = mapped_column(UnicodeText)
    status: Mapped[str] = mapped_column(String(20), default="requested")  # requested|accepted|failed|timeout
    result_code: Mapped[int | None] = mapped_column(Integer)
    sub_code: Mapped[int | None] = mapped_column(Integer)
    message: Mapped[str | None] = mapped_column(Unicode(1000))
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PostCallAnalysis(Base):
    __tablename__ = "post_call_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), unique=True)
    summary: Mapped[str] = mapped_column(UnicodeText)
    issues: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    resolution: Mapped[str] = mapped_column(String(20))
    sentiment: Mapped[str] = mapped_column(String(10))
    follow_up_required: Mapped[bool] = mapped_column(Boolean, default=False)
    follow_up_reason: Mapped[str | None] = mapped_column(UnicodeText)
    analytics: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    model: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ProcessedEvent(Base):
    __tablename__ = "processed_events"

    consumer: Mapped[str] = mapped_column(String(50), primary_key=True)
    event_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DeadLetter(Base):
    __tablename__ = "dead_letters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(100))
    message_id: Mapped[str | None] = mapped_column(String(200))
    reason: Mapped[str | None] = mapped_column(Unicode(1000))
    body: Mapped[str] = mapped_column(UnicodeText)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    replayed: Mapped[bool] = mapped_column(Boolean, default=False)
