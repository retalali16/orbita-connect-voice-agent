"""Per-call working memory: what the caller already told us, in masked form.

Used to (1) tell the LLM which facts it must not ask for again and (2) persist to Redis so the
handoff screen-pop and post-call processing see the same facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.intelligence.entity_extractor import Entity

_LABEL_TEXT = {
    "CARD_NUMBER": "card number",
    "NATIONAL_ID": "national ID",
    "PHONE_NUMBER": "phone number",
    "ACCOUNT_NUMBER": "account number",
    "EMAIL": "email address",
    "IBAN": "IBAN",
    "TICKET_REF": "ticket reference",
    "ORDER_ID": "order number",
}


@dataclass
class ConversationMemory:
    facts: dict[str, str] = field(default_factory=dict)  # label -> masked value
    issue_hint: str | None = None

    def remember(self, entities: list[Entity]) -> bool:
        changed = False
        for e in entities:
            if self.facts.get(e.label) != e.masked:
                self.facts[e.label] = e.masked
                changed = True
        return changed

    def describe(self) -> str:
        if not self.facts:
            return ""
        return "; ".join(f"{_LABEL_TEXT.get(k, k.lower())}: {v}" for k, v in sorted(self.facts.items()))

    def to_dict(self) -> dict[str, str]:
        return dict(self.facts)
