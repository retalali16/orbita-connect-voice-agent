"""Entity extraction from (raw) caller utterances.

Runs on the *raw* transcript inside the orchestrator so tool-relevant values can be captured
in the in-memory :class:`~app.core.security.SecureVault`. Only labels and masked forms leave
this module towards persistence and the LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.security import find_pii, normalize_digits
from app.llm.output_validator import TICKET_REF


@dataclass(frozen=True, slots=True)
class Entity:
    label: str
    value: str  # raw; never persisted
    masked: str


def _mask(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 4:
        return f"***{digits[-4:]}"
    return "***"


_ORDER = re.compile(r"\b(?:order|طلب|اوردر|أوردر)\s*(?:number|رقم)?\s*[:#]?\s*([A-Z0-9-]{4,20})\b", re.IGNORECASE)


def extract_entities(text: str) -> list[Entity]:
    text = normalize_digits(text)
    entities = [Entity(label, raw, "[EMAIL]" if label == "EMAIL" else _mask(raw)) for label, raw in find_pii(text)]
    entities.extend(Entity("TICKET_REF", m.group(0).upper(), m.group(0).upper()) for m in TICKET_REF.finditer(text))
    entities.extend(Entity("ORDER_ID", m.group(1), m.group(1)) for m in _ORDER.finditer(text))
    return entities
