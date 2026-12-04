"""Post-call analysis, processed-event ledger (consumer idempotency) and dead letters."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.database.connection import Database
from app.database.models import DeadLetter, PostCallAnalysis, ProcessedEvent


class PostCallRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def already_processed(self, consumer: str, event_id: str) -> bool:
        async with self._db.session() as session:
            row = await session.get(ProcessedEvent, (consumer, event_id))
            return row is not None

    async def mark_processed(self, consumer: str, event_id: str) -> bool:
        """Insert the ledger row; False if another delivery already completed the event."""
        try:
            async with self._db.transaction() as session:
                session.add(ProcessedEvent(consumer=consumer, event_id=event_id))
            return True
        except IntegrityError:
            return False

    async def upsert_analysis(self, call_id: str, **fields: Any) -> None:
        async with self._db.transaction() as session:
            row = await session.scalar(select(PostCallAnalysis).where(PostCallAnalysis.call_id == call_id))
            if row is None:
                session.add(PostCallAnalysis(call_id=call_id, **fields))
            else:
                for key, value in fields.items():
                    setattr(row, key, value)

    async def get_analysis(self, call_id: str) -> PostCallAnalysis | None:
        async with self._db.session() as session:
            result: PostCallAnalysis | None = await session.scalar(
                select(PostCallAnalysis).where(PostCallAnalysis.call_id == call_id)
            )
            return result

    async def record_dead_letter(self, source: str, message_id: str | None, reason: str | None, body: str) -> None:
        async with self._db.transaction() as session:
            session.add(DeadLetter(source=source, message_id=message_id, reason=(reason or "")[:1000], body=body))
