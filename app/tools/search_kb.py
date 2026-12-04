"""search_kb: grounded answers from Azure AI Search.

Evidence checks before anything is handed to the LLM:

* retrieval confidence above the configured threshold (reranker / RRF / BM25, see retriever);
* every passage has an identifiable source (document id + title or source);
* no conflict: the same policy identifier served by different documents with different
  versions is reported as a conflict instead of letting the model pick one;
* passages are neutralized (instruction-like text, wrapper tags) before entering the prompt.

Confident passages are registered with the call's :class:`~app.llm.grounding.GroundingGuard`
so the output validator can check numbers / identifiers of the spoken answer against them.
On a miss the KB-miss counter is updated (once per caller question); on the second unanswered
policy question in a call, a transfer to a human is requested deterministically.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.security import neutralize_untrusted
from app.tools.context import ToolContext
from app.tools.registry import ToolSpec

logger = logging.getLogger(__name__)

_NO_EVIDENCE = (
    "No company policy evidence is available for this question. Do NOT state any policy, price, fee, time "
    "limit, condition or procedure, and do not use general knowledge. Tell the caller briefly that you cannot "
    "confirm this information right now and offer to transfer them to a colleague. You may still help with "
    "tickets or other requests."
)


class SearchKbParams(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="What to look up, in the caller's words")
    language: Literal["ar", "en"] | None = Field(None, description="Language of the query")


async def _miss(ctx: ToolContext, params: SearchKbParams, reason: str) -> dict[str, Any]:
    decision = ctx.escalation.observe_kb_miss(ctx.current_question or params.query)
    payload: dict[str, Any] = {
        "found": False,
        "reason": reason,
        "instruction": _NO_EVIDENCE,
        "suggest_handoff": decision.escalate,
    }
    if decision.escalate:
        handoff = await ctx.request_handoff(
            "knowledge_gap", "Policy questions could not be answered from the knowledge base."
        )
        payload["handoff"] = handoff.get("status")
        if handoff.get("instruction"):
            payload["instruction"] = f"{_NO_EVIDENCE} {handoff['instruction']}"
    return payload


async def search_kb(params: SearchKbParams, ctx: ToolContext) -> dict[str, Any]:
    if ctx.retriever is None:
        return await _miss(ctx, params, "knowledge base unavailable")
    result = await ctx.retriever.retrieve(params.query, params.language)
    if not result.passages or not result.confident:
        return await _miss(ctx, params, "no sufficiently relevant policy found")
    if result.conflicts:
        logger.warning("conflicting policy passages", extra={"conflicts": result.conflicts})
        return await _miss(ctx, params, "conflicting policy versions: " + "; ".join(result.conflicts))
    passages = []
    for p in result.passages:
        text = neutralize_untrusted(p.content, 1500)
        ctx.validator.grounding.add_evidence(f"{p.section}\n{text}", p.reference)
        passages.append(
            {
                "source": p.title or p.document_id,
                "section": p.section,
                "reference": p.reference,
                "document": p.source,
                "version": p.version,
                "text": f"<kb>{text}</kb>",
            }
        )
    return {
        "found": True,
        "mode": result.mode,
        "semantic_reranker_applied": result.semantic_applied,
        "passages": passages,
        "instruction": "Answer only from these passages, briefly, in the caller's language. Use the same numbers "
        "and units as the passages, written as digits. If they answer only part of the question, say what is "
        "confirmed, then say clearly that the rest cannot be confirmed right now and offer a colleague.",
    }


SPEC = ToolSpec(
    name="search_kb",
    description="Search company policies, procedures, prices and troubleshooting steps. Use before answering any "
    "policy or how-to question.",
    params=SearchKbParams,
    handler=search_kb,  # type: ignore[arg-type]
    timeout_s=3.0,
)
