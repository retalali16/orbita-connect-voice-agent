"""Registration details for customers registered by the agent (encrypted contact phone/address).

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("customers") as batch:
        batch.add_column(sa.Column("contact_phone_enc", sa.String(512), nullable=True))
        batch.add_column(sa.Column("address_enc", sa.String(1024), nullable=True))
        batch.add_column(sa.Column("governorate", sa.Unicode(80), nullable=True))
        batch.add_column(sa.Column("area", sa.Unicode(120), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("customers") as batch:
        batch.drop_column("area")
        batch.drop_column("governorate")
        batch.drop_column("address_enc")
        batch.drop_column("contact_phone_enc")
