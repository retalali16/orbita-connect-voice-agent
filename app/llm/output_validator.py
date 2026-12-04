"""Deterministic checks on each sentence *before* it is spoken.

The LLM is not trusted to follow grounding rules on its own. Each chunk passes through
:meth:`OutputValidator.check` (called by ``ConversationManager._emit`` immediately before the
sentence is queued for TTS), which:

* strips markdown / symbols that TTS would read aloud;
* blocks ticket references that no tool returned in this call (hallucinated ticket numbers);
* blocks claims that a transfer or ticket creation succeeded when the orchestrator has no
  confirmation of it;
* blocks policy claims (prices, fees, time limits, eligibility, conditions) that are not
  supported by knowledge-base evidence retrieved in this call (see ``app.llm.grounding``);
* redacts PII the model might echo back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.security import redact_pii
from app.llm.grounding import GroundingGuard

# Optional "SYN-" prefix: synthetic seed tickets (data/seed/historical_tickets) are SYN-TCK-......
TICKET_REF = re.compile(r"\b(?:SYN[-\s]?)?(?:TCK|TKT|INC)[-\s]?\d{3,10}\b", re.IGNORECASE)
_MARKDOWN = re.compile(r"(\*\*|__|`|#{1,6}\s|^\s*[-*]\s+|\[(.*?)\]\((.*?)\))", re.MULTILINE)
_EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")

_TRANSFER_CLAIM = re.compile(
    r"(you (are|have been|'ve been|'re) (now )?(connected|transferred)|transfer (is )?complete|"
    r"تم (تحويل|التحويل)|اتحولت|حولتك)",
    re.IGNORECASE,
)
_TICKET_CLAIM = re.compile(
    r"(ticket (has been|was|is) (created|opened|logged)|تم (فتح|تسجيل|عمل) (التذكرة|تذكرة|الشكوى|شكوى))", re.IGNORECASE
)


@dataclass
class ValidationResult:
    text: str
    blocked: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def policy_blocked(self) -> bool:
        return any(r.startswith("ungrounded_policy") for r in self.reasons)


@dataclass
class OutputValidator:
    known_ticket_refs: set[str] = field(default_factory=set)
    ticket_created_this_turn: bool = False
    transfer_confirmed: bool = False
    grounding: GroundingGuard = field(default_factory=GroundingGuard)

    def register_ticket(self, ref: str) -> None:
        self.known_ticket_refs.add(_norm_ref(ref))
        self.grounding.register_context(ref)

    def check(self, sentence: str) -> ValidationResult:
        reasons: list[str] = []
        text = _MARKDOWN.sub(lambda m: m.group(2) or "", sentence)
        text = _EMOJI.sub("", text).strip()

        for ref in TICKET_REF.findall(text):
            if _norm_ref(ref) not in self.known_ticket_refs:
                reasons.append(f"ungrounded_ticket_ref:{ref}")
        if _TRANSFER_CLAIM.search(text) and not self.transfer_confirmed:
            reasons.append("unconfirmed_transfer_claim")
        if _TICKET_CLAIM.search(text) and not self.ticket_created_this_turn:
            reasons.append("unconfirmed_ticket_claim")
        verdict = self.grounding.check(TICKET_REF.sub(" ", text))  # ticket refs are checked above
        if not verdict.ok:
            reasons.extend(f"ungrounded_policy:{r}" for r in verdict.reasons)
        redacted = redact_pii(text)
        if redacted != text:
            reasons.append("pii_echo_redacted")
            text = redacted
        blocked = any(r.startswith(("ungrounded", "unconfirmed")) for r in reasons)
        return ValidationResult(text=text, blocked=blocked, reasons=reasons)


def _norm_ref(ref: str) -> str:
    return re.sub(r"[-\s]", "", ref).upper()
