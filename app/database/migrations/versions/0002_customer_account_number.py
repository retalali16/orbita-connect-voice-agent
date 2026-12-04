"""Customer account number (voice identity verification).

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("customers") as batch:
        batch.add_column(sa.Column("account_number", sa.String(32), nullable=True))
    # Unique among non-null values on SQL Server only with a filtered index; NULLs (customers
    # registered by the agent) must not collide.
    op.create_index(
        "ix_customers_account_number",
        "customers",
        ["account_number"],
        unique=True,
        mssql_where=sa.text("account_number IS NOT NULL"),
        sqlite_where=sa.text("account_number IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_customers_account_number", table_name="customers")
    with op.batch_alter_table("customers") as batch:
        batch.drop_column("account_number")
