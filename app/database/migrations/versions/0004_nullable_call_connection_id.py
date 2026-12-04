"""Allow multiple calls without a provider connection ID.

Revision ID: 0004
Revises: 0003
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX_NAME = "ix_calls_call_connection_id"


def upgrade() -> None:
    bind = op.get_bind()

    if bind.dialect.name == "mssql":
        # SQL Server unique constraints treat NULL as a value, so only one row can
        # have a NULL call_connection_id. Replace the legacy constraint with a
        # filtered unique index that covers actual provider IDs only.
        constraint_names = bind.execute(
            sa.text(
                """
                SELECT kc.name
                FROM sys.key_constraints AS kc
                JOIN sys.tables AS t ON t.object_id = kc.parent_object_id
                JOIN sys.schemas AS s ON s.schema_id = t.schema_id
                JOIN sys.index_columns AS ic
                  ON ic.object_id = kc.parent_object_id
                 AND ic.index_id = kc.unique_index_id
                JOIN sys.columns AS c
                  ON c.object_id = ic.object_id
                 AND c.column_id = ic.column_id
                WHERE kc.type = 'UQ'
                  AND s.name = 'dbo'
                  AND t.name = 'calls'
                GROUP BY kc.name, kc.parent_object_id, kc.unique_index_id
                HAVING COUNT(*) = 1
                   AND MAX(CASE WHEN c.name = 'call_connection_id' THEN 1 ELSE 0 END) = 1
                """
            )
        ).scalars().all()
        for constraint_name in constraint_names:
            op.drop_constraint(constraint_name, "calls", type_="unique")

    index_exists = bind.execute(
        sa.text(
            """
            SELECT 1
            FROM sys.indexes AS i
            JOIN sys.tables AS t ON t.object_id = i.object_id
            JOIN sys.schemas AS s ON s.schema_id = t.schema_id
            WHERE s.name = 'dbo' AND t.name = 'calls' AND i.name = :index_name
            """
        ) if bind.dialect.name == "mssql" else sa.text(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = :index_name"
        ),
        {"index_name": INDEX_NAME},
    ).first()
    if index_exists is None:
        op.create_index(
            INDEX_NAME,
            "calls",
            ["call_connection_id"],
            unique=True,
            mssql_where=sa.text("call_connection_id IS NOT NULL"),
            sqlite_where=sa.text("call_connection_id IS NOT NULL"),
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "mssql":
        op.drop_index(INDEX_NAME, table_name="calls")
        op.create_unique_constraint(
            "uq_calls_call_connection_id_legacy", "calls", ["call_connection_id"]
        )
    else:
        op.drop_index(INDEX_NAME, table_name="calls")
