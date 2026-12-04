"""Initial schema: customers, calls, sessions, messages, tickets, tools, transfers, analyses, ledger.

Revision ID: 0001
Revises:
Create Date: 2026-11-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "customers",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("phone_hash", sa.String(64), nullable=False),
        sa.Column("phone_masked", sa.String(32), nullable=False),
        sa.Column("display_name", sa.Unicode(200), nullable=True),
        sa.Column("preferred_language", sa.String(10), nullable=True),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("updated_at", TS, nullable=False),
    )
    op.create_index("ix_customers_phone_hash", "customers", ["phone_hash"], unique=True)

    op.create_table(
        "calls",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("call_connection_id", sa.String(100), nullable=True, unique=True),
        sa.Column("server_call_id", sa.String(500), nullable=True),
        sa.Column("correlation_id", sa.String(100), nullable=True),
        sa.Column("customer_id", sa.String(36), sa.ForeignKey("customers.id"), nullable=True),
        sa.Column("caller_phone_hash", sa.String(64), nullable=True),
        sa.Column("caller_phone_masked", sa.String(32), nullable=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("language", sa.String(10), nullable=True),
        sa.Column("started_at", TS, nullable=False),
        sa.Column("ended_at", TS, nullable=True),
        sa.Column("end_reason", sa.String(100), nullable=True),
        sa.Column("duration_s", sa.Float, nullable=True),
        sa.Column("recording_id", sa.String(200), nullable=True),
        sa.Column("recording_blob", sa.String(500), nullable=True),
        sa.Column("transcript_blob", sa.String(500), nullable=True),
        sa.Column("summary_blob", sa.String(500), nullable=True),
    )
    op.create_index("ix_calls_correlation_id", "calls", ["correlation_id"])
    op.create_index("ix_calls_customer_id", "calls", ["customer_id"])
    op.create_index("ix_calls_caller_phone_hash", "calls", ["caller_phone_hash"])

    op.create_table(
        "call_sessions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("call_id", sa.String(36), sa.ForeignKey("calls.id"), nullable=False),
        sa.Column("replica", sa.String(200), nullable=False),
        sa.Column("started_at", TS, nullable=False),
        sa.Column("ended_at", TS, nullable=True),
        sa.Column("end_reason", sa.String(100), nullable=True),
        sa.Column("frames_in", sa.Integer, nullable=False),
        sa.Column("frames_out", sa.Integer, nullable=False),
        sa.Column("barge_ins", sa.Integer, nullable=False),
        sa.Column("turns", sa.Integer, nullable=False),
        sa.Column("latency", sa.JSON, nullable=True),
    )
    op.create_index("ix_call_sessions_call_id", "call_sessions", ["call_id"])

    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("call_id", sa.String(36), sa.ForeignKey("calls.id"), nullable=False),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("text", sa.UnicodeText, nullable=False),
        sa.Column("language", sa.String(10), nullable=True),
        sa.Column("offset_ms", sa.Integer, nullable=True),
        sa.Column("duration_ms", sa.Integer, nullable=True),
        sa.Column("interrupted", sa.Boolean, nullable=False),
        sa.Column("created_at", TS, nullable=False),
        sa.UniqueConstraint("call_id", "seq", name="uq_message_call_seq"),
    )
    op.create_index("ix_conversation_messages_call_id", "conversation_messages", ["call_id"])

    op.create_table(
        "tickets",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("ticket_ref", sa.String(20), nullable=False, unique=True),
        sa.Column("customer_id", sa.String(36), sa.ForeignKey("customers.id"), nullable=True),
        sa.Column("call_id", sa.String(36), sa.ForeignKey("calls.id"), nullable=False),
        sa.Column("issue_fingerprint", sa.String(64), nullable=False),
        sa.Column("category", sa.String(50), nullable=False),
        sa.Column("summary", sa.UnicodeText, nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("priority", sa.String(10), nullable=False),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("updated_at", TS, nullable=False),
        sa.Column("resolved_at", TS, nullable=True),
        sa.Column("last_call_id", sa.String(36), nullable=True),
        sa.Column("notes", sa.UnicodeText, nullable=True),
        sa.UniqueConstraint("call_id", "issue_fingerprint", name="uq_ticket_call_fingerprint"),
    )
    op.create_index("ix_tickets_call_id", "tickets", ["call_id"])
    op.create_index("ix_ticket_customer_status", "tickets", ["customer_id", "status"])

    op.create_table(
        "tool_executions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("call_id", sa.String(36), sa.ForeignKey("calls.id"), nullable=False),
        sa.Column("tool_call_id", sa.String(100), nullable=False),
        sa.Column("tool_name", sa.String(50), nullable=False),
        sa.Column("arguments", sa.JSON, nullable=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("result_summary", sa.UnicodeText, nullable=True),
        sa.Column("error", sa.Unicode(1000), nullable=True),
        sa.Column("latency_ms", sa.Float, nullable=True),
        sa.Column("created_at", TS, nullable=False),
        sa.UniqueConstraint("call_id", "tool_call_id", name="uq_tool_call"),
    )
    op.create_index("ix_tool_executions_call_id", "tool_executions", ["call_id"])

    op.create_table(
        "call_transfers",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("call_id", sa.String(36), sa.ForeignKey("calls.id"), nullable=False),
        sa.Column("operation_context", sa.String(100), nullable=False, unique=True),
        sa.Column("target_masked", sa.String(100), nullable=False),
        sa.Column("reason", sa.String(100), nullable=False),
        sa.Column("summary", sa.UnicodeText, nullable=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("result_code", sa.Integer, nullable=True),
        sa.Column("sub_code", sa.Integer, nullable=True),
        sa.Column("message", sa.Unicode(1000), nullable=True),
        sa.Column("requested_at", TS, nullable=False),
        sa.Column("completed_at", TS, nullable=True),
    )
    op.create_index("ix_call_transfers_call_id", "call_transfers", ["call_id"])

    op.create_table(
        "post_call_analyses",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("call_id", sa.String(36), sa.ForeignKey("calls.id"), nullable=False, unique=True),
        sa.Column("summary", sa.UnicodeText, nullable=False),
        sa.Column("issues", sa.JSON, nullable=True),
        sa.Column("resolution", sa.String(20), nullable=False),
        sa.Column("sentiment", sa.String(10), nullable=False),
        sa.Column("follow_up_required", sa.Boolean, nullable=False),
        sa.Column("follow_up_reason", sa.UnicodeText, nullable=True),
        sa.Column("analytics", sa.JSON, nullable=True),
        sa.Column("model", sa.String(100), nullable=True),
        sa.Column("created_at", TS, nullable=False),
    )

    op.create_table(
        "processed_events",
        sa.Column("consumer", sa.String(50), primary_key=True),
        sa.Column("event_id", sa.String(200), primary_key=True),
        sa.Column("processed_at", TS, nullable=False),
    )

    op.create_table(
        "dead_letters",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("source", sa.String(100), nullable=False),
        sa.Column("message_id", sa.String(200), nullable=True),
        sa.Column("reason", sa.Unicode(1000), nullable=True),
        sa.Column("body", sa.UnicodeText, nullable=False),
        sa.Column("created_at", TS, nullable=False),
        sa.Column("replayed", sa.Boolean, nullable=False),
    )


def downgrade() -> None:
    for table in ("dead_letters", "processed_events", "post_call_analyses", "call_transfers", "tool_executions",
                  "tickets", "conversation_messages", "call_sessions", "calls", "customers"):
        op.drop_table(table)
