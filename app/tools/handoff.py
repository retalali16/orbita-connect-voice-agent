"""handoff: request a transfer to a human agent.

The tool only *initiates* the handoff; the orchestrator performs the real ACS transfer after the
current sentence has been spoken, and reports failures back into the conversation. The result
deliberately says "initiated", never "completed".
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.security import redact_pii
from app.tools.context import ToolContext
from app.tools.registry import ToolSpec


class HandoffParams(BaseModel):
    reason: Literal["caller_request", "complex_issue", "unresolved", "policy_exception", "complaint", "other"]
    summary: str = Field(
        ...,
        min_length=5,
        max_length=600,
        description="One or two sentences for the human agent: issue, what was tried, caller mood",
    )


async def handoff(params: HandoffParams, ctx: ToolContext) -> dict[str, Any]:
    return await ctx.request_handoff(params.reason, redact_pii(params.summary))


SPEC = ToolSpec(
    name="handoff",
    description="Transfer the caller to a human agent. Use when the caller asks for a person, or the issue needs "
    "a human decision, or you could not help after two attempts.",
    params=HandoffParams,
    handler=handoff,  # type: ignore[arg-type]
    timeout_s=2.0,
    side_effect=True,
)
