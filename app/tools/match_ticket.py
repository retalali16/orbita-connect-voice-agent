"""match_ticket: decide whether the caller's issue is an existing ticket (high / grey / none).

Score per candidate ticket (open tickets and recently resolved ones loaded at call start, plus
tickets created earlier in this call):

* semantic similarity – cosine of embeddings when the embedding deployment is available,
  rescaled so ~0.3 (unrelated) -> 0 and ~0.8 (paraphrase) -> 1;
* lexical similarity – ``issue_similarity``: keyword overlap (Arabic clitics and telecom synonyms
  normalized; Jaccard or damped containment of the caller's words) – works without embeddings;
* +0.2 when the categories match, -0.1 for resolved/closed tickets.

``score >= HIGH`` -> resume that ticket; ``GREY <= score < HIGH`` -> the agent must ask the
caller to confirm (never guess, e.g. when noisy audio garbled the description); below GREY ->
create a new ticket.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from app.core.exceptions import AppError
from app.database.repositories.tickets import TICKET_CATEGORIES, TicketView, issue_similarity
from app.tools.context import ToolContext
from app.tools.registry import ToolSpec

HIGH = 0.72
GREY = 0.42


class MatchTicketParams(BaseModel):
    issue_summary: str = Field(
        ...,
        min_length=3,
        max_length=600,
        description="Short description of the issue, written in Arabic (tickets are stored in Arabic)",
    )
    category: str = Field(..., description=f"One of: {', '.join(TICKET_CATEGORIES)}")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def score_ticket(summary: str, category: str, ticket: TicketView, semantic: float | None) -> float:
    lexical = issue_similarity(summary, ticket.summary)
    sem = max(0.0, min(1.0, (semantic - 0.3) / 0.5)) if semantic is not None else None
    base = max(lexical, sem) if sem is not None else lexical
    if category.lower() == ticket.category.lower():
        base += 0.2
    if ticket.status in ("resolved", "closed"):
        base -= 0.1
    return round(max(0.0, min(1.0, base)), 3)


async def match_ticket(params: MatchTicketParams, ctx: ToolContext) -> dict[str, Any]:
    gate = ctx.identity_gate()
    if gate is not None:
        return gate
    candidates = {t.ticket_ref: t for t in [*ctx.known_tickets, *ctx.created_tickets]}
    if not candidates:
        return {
            "match": "none",
            "reason": "caller has no open or recent tickets",
            "instruction": "Call create_ticket for this issue.",
        }
    query_vec: list[float] | None = None
    if ctx.embeddings is not None and ctx.ticket_vectors:
        try:
            query_vec = await ctx.embeddings.embed_query(params.issue_summary)
        except AppError:
            query_vec = None  # lexical scoring still works
    scored: list[tuple[float, TicketView]] = []
    for ref, ticket in candidates.items():
        semantic = _cosine(query_vec, ctx.ticket_vectors[ref]) if query_vec and ref in ctx.ticket_vectors else None
        scored.append((score_ticket(params.issue_summary, params.category, ticket, semantic), ticket))
    scored.sort(key=lambda s: s[0], reverse=True)
    best_score, best = scored[0]
    candidate = {
        "ticket_ref": best.ticket_ref,
        "status": best.status,
        "category": best.category,
        "summary": best.summary[:200],
        "last_updated": best.updated_at.date().isoformat(),
    }
    if best_score >= HIGH:
        ctx.validator.register_ticket(best.ticket_ref)
        return {
            "match": "high",
            "score": best_score,
            "ticket": candidate,
            "instruction": "Continue with this existing ticket and tell the caller its status.",
        }
    if best_score >= GREY:
        ctx.validator.register_ticket(best.ticket_ref)
        return {
            "match": "grey",
            "score": best_score,
            "ticket": candidate,
            "instruction": "Ask the caller to confirm whether this is the same issue before doing anything.",
        }
    return {"match": "none", "score": best_score, "instruction": "Call create_ticket for this issue."}


SPEC = ToolSpec(
    name="match_ticket",
    description="Check whether the caller's issue matches one of their open or recently resolved tickets. "
    "Call this before create_ticket.",
    params=MatchTicketParams,
    handler=match_ticket,  # type: ignore[arg-type]
    timeout_s=2.5,
)
