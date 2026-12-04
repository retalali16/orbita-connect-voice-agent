"""Ticket persistence with idempotent creation keyed by ``(call_id, issue_fingerprint)``."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError

from app.database.connection import Database
from app.database.models import Ticket
from app.intelligence import lexicon

logger = logging.getLogger(__name__)

TICKET_CATEGORIES = ("billing", "technical", "account", "cancellation", "complaint", "delivery", "other")
_STOP = lexicon.CONTINUATION_WORDS | lexicon.FILLERS


_AR_PUNCT = re.compile("[" + "".join(map(chr, (0x060C, 0x061B, 0x061F, 0x06D4))) + "]")  # ، ؛ ؟ ۔
# Article + attached prepositions only ("الفلوس", "بالفلوس", "وال...", "للطلب" -> stem). Single-letter
# prefixes are NOT stripped: they are too often part of the word itself ("فلوس", "وصل", "بتاع").
_AR_CLITICS = ("وبال", "فبال", "وال", "بال", "فال", "كال", "لل", "ال")
# Egyptian / MSA function words that carry no issue meaning (normalized forms).
_AR_STOP = lexicon.norm_set(
    {
        "اللي",
        "لسه",
        "بتاع",
        "بتاعة",
        "بتاعت",
        "بتاعي",
        "على",
        "علي",
        "لم",
        "ما",
        "مش",
        "كان",
        "عايز",
        "عايزة",
        "بعد",
        "قبل",
        "عند",
        "عشان",
        "بس",
        "كمان",
        "هو",
        "هي",
        "انا",
        "حضرتك",
        "دلوقتي",
        "امبارح",
        "النهارده",
        # intensifiers / filler that callers add ("قاطع خالص", "بطيء جدا", "كل شوية")
        "عندي",
        "خالص",
        "جدا",
        "اوي",
        "شوية",
        "كل",
        "حاجة",
        "برضه",
        "دايما",
        "منذ",
        "امس",
        "مني",
        "ليه",
    }
)


# Domain synonyms (telecom + devices, Egyptian / MSA / English) mapped to one canonical keyword, so
# "النت قاطع" and "انقطاع الإنترنت" describe the same issue for match_ticket. Keys are normalized.
_SYNONYMS: dict[str, str] = {
    lexicon.normalize_text(k): v
    for v, keys in {
        "انترنت": ["نت", "انترنت", "انترنيت", "internet", "wifi", "الواي", "واي", "فاي", "wi-fi"],
        "انقطاع": ["قاطع", "مقطوع", "انقطاع", "اتقطع", "فاصل", "بيفصل", "فصل", "down", "outage", "disconnected"],
        "بطء": ["بطيء", "بطئ", "بطيئة", "بطء", "تقيل", "slow"],
        "راوتر": ["راوتر", "روتر", "مودم", "router", "modem"],
        "فاتورة": ["فاتورة", "فواتير", "invoice", "bill"],
        "خصم": ["خصم", "اتخصم", "مخصوم", "اتسحب", "charged", "charge"],
        "استرداد": ["استرداد", "استرجاع", "ريفند", "refund", "يرجع", "ترجع"],
        "الغاء": [
            "الغاء",
            "الغي",
            "الغى",
            "يلغي",
            "تلغي",
            "نلغي",
            "هلغي",
            "لغيت",
            "الغيت",
            "الغيه",
            "كنسل",
            "اكنسل",
            "cancel",
            "cancellation",
        ],
        "باقة": ["باقة", "باقات", "plan"],  # not "package": in delivery issues it means a parcel
        "شريحة": ["شريحة", "شريحه", "sim", "esim"],
        "فني": ["فني", "الفني", "technician"],
        "توصيل": ["توصيل", "شحن", "delivery", "shipping", "مندوب"],
        "موبايل": ["موبايل", "تليفون", "phone", "mobile"],
    }.items()
    for k in keys
}


def _keyword(word: str) -> str:
    if word in _SYNONYMS:
        return _SYNONYMS[word]
    if word.isascii():
        return word
    for clitic in _AR_CLITICS:
        if word.startswith(clitic) and len(word) - len(clitic) >= 2:
            stem = word[len(clitic) :]
            return _SYNONYMS.get(stem, stem)
    return word


def content_keywords(text: str, limit: int = 10) -> list[str]:
    seen: list[str] = []
    for raw in lexicon.words(_AR_PUNCT.sub(" ", text)):
        if raw in _STOP or raw in _AR_STOP:
            continue
        word = _keyword(raw)
        if len(word) > 2 and word not in _STOP and word not in _AR_STOP and word not in seen:
            seen.append(word)
    return seen[:limit]


def issue_fingerprint(category: str, summary: str) -> str:
    """Stable key for "the same issue": category + sorted content keywords.

    Word order and filler words do not change it, so a retried tool call or a slightly
    re-worded summary of the same issue maps to the same fingerprint.
    """
    keywords = sorted(content_keywords(summary, limit=8))
    basis = f"{category.strip().lower()}|{' '.join(keywords)}"
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:32]


def keyword_similarity(a: str, b: str) -> float:
    sa, sb = set(content_keywords(a, 30)), set(content_keywords(b, 30))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def issue_similarity(caller_issue: str, ticket_summary: str) -> float:
    """Similarity of a caller's (usually short) issue description to a (usually detailed) ticket.

    Jaccard alone penalises the ticket's extra details (package name, hours, order number), so a
    short "النت قاطع" scored low against "النت المنزلي قاطع من 30 ساعة على باقة Home 250". The
    containment term - share of the caller's keywords found in the ticket, damped by 0.8 - fixes
    that; a single shared word out of several still stays in the "ask the caller" range.
    """
    sa, sb = set(content_keywords(caller_issue, 30)), set(content_keywords(ticket_summary, 30))
    if not sa or not sb:
        return 0.0
    jaccard = len(sa & sb) / len(sa | sb)
    containment = len(sa & sb) / len(sa)
    return max(jaccard, 0.8 * containment)


TICKET_STATUSES = ("open", "in_progress", "resolved", "closed")
TICKET_PRIORITIES = ("normal", "high")


@dataclass(frozen=True, slots=True)
class TicketView:
    ticket_ref: str
    category: str
    summary: str
    status: str
    created_at: datetime
    updated_at: datetime
    call_id: str
    priority: str = "normal"
    notes: str | None = None

    @classmethod
    def of(cls, t: Ticket) -> TicketView:
        return cls(
            t.ticket_ref, t.category, t.summary, t.status, t.created_at, t.updated_at, t.call_id, t.priority, t.notes
        )

    def last_note(self, max_chars: int = 140) -> str:
        """Most recent line of the agent notes (notes are appended one line per action)."""
        if not self.notes:
            return ""
        lines = [line.strip() for line in self.notes.splitlines() if line.strip()]
        return lines[-1][:max_chars] if lines else ""


def describe_tickets(tickets: list[TicketView]) -> str:
    """Ticket history for the LLM context block (inside <ticket>, i.e. reference data)."""
    from app.core.security import neutralize_untrusted, redact_pii

    lines = []
    for t in tickets:
        line = (
            f"{t.ticket_ref} [{t.status}, {t.priority}] {t.category}: {t.summary[:160]} (updated {t.updated_at.date()})"
        )
        note = t.last_note()
        if note:
            line += f" | last action: {note}"
        lines.append(neutralize_untrusted(redact_pii(line), 400))
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CreateResult:
    ticket: TicketView
    created: bool  # False when an existing ticket was returned (idempotent replay)


class TicketRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    async def create_idempotent(
        self,
        *,
        call_id: str,
        customer_id: str | None,
        category: str,
        summary: str,
        priority: str = "normal",
        fingerprint: str | None = None,
    ) -> CreateResult:
        fp = fingerprint or issue_fingerprint(category, summary)
        existing = await self.get_by_fingerprint(call_id, fp)
        if existing is not None:
            return CreateResult(existing, created=False)
        for _ in range(5):  # ticket_ref collisions are astronomically rare; bounded retry
            ref = f"TCK-{secrets.randbelow(9_000_000) + 1_000_000}"
            try:
                async with self._db.transaction() as session:
                    ticket = Ticket(
                        ticket_ref=ref,
                        customer_id=customer_id,
                        call_id=call_id,
                        issue_fingerprint=fp,
                        category=category,
                        summary=summary,
                        priority=priority,
                        last_call_id=call_id,
                    )
                    session.add(ticket)
                return CreateResult(TicketView.of(ticket), created=True)
            except IntegrityError as exc:
                # Either the (call_id, fingerprint) key won a race with a concurrent retry, or
                # the random ticket_ref collided. Re-read to tell which.
                existing = await self.get_by_fingerprint(call_id, fp)
                if existing is not None:
                    return CreateResult(existing, created=False)
                logger.warning("ticket_ref collision; retrying", extra={"error": type(exc).__name__})
        raise RuntimeError("could not allocate a unique ticket reference")

    async def get_by_fingerprint(self, call_id: str, fingerprint: str) -> TicketView | None:
        async with self._db.session() as session:
            row = await session.scalar(
                select(Ticket).where(Ticket.call_id == call_id, Ticket.issue_fingerprint == fingerprint)
            )
            return TicketView.of(row) if row else None

    async def get_by_ref(self, ticket_ref: str) -> TicketView | None:
        async with self._db.session() as session:
            row = await session.scalar(select(Ticket).where(Ticket.ticket_ref == ticket_ref.upper()))
            return TicketView.of(row) if row else None

    async def for_customer(self, customer_id: str, open_limit: int = 10, resolved_limit: int = 5) -> list[TicketView]:
        """Open tickets plus the most recently resolved ones (context for match_ticket)."""
        async with self._db.session() as session:
            open_rows = (
                await session.scalars(
                    select(Ticket)
                    .where(Ticket.customer_id == customer_id, Ticket.status.in_(("open", "in_progress")))
                    .order_by(Ticket.updated_at.desc())
                    .limit(open_limit)
                )
            ).all()
            resolved_rows = (
                await session.scalars(
                    select(Ticket)
                    .where(
                        Ticket.customer_id == customer_id, or_(Ticket.status == "resolved", Ticket.status == "closed")
                    )
                    .order_by(Ticket.updated_at.desc())
                    .limit(resolved_limit)
                )
            ).all()
        return [TicketView.of(t) for t in [*open_rows, *resolved_rows]]

    async def for_call(self, call_id: str) -> list[TicketView]:
        async with self._db.session() as session:
            rows = (await session.scalars(select(Ticket).where(Ticket.call_id == call_id))).all()
        return [TicketView.of(t) for t in rows]

    async def touch(self, ticket_ref: str, call_id: str, note: str | None = None, status: str | None = None) -> bool:
        async with self._db.transaction() as session:
            ticket = await session.scalar(select(Ticket).where(Ticket.ticket_ref == ticket_ref))
            if ticket is None:
                return False
            ticket.last_call_id = call_id
            ticket.updated_at = datetime.now(UTC)
            if note:
                ticket.notes = f"{ticket.notes}\n{note}".strip() if ticket.notes else note
            if status:
                ticket.status = status
                if status in ("resolved", "closed"):
                    ticket.resolved_at = datetime.now(UTC)
        return True
