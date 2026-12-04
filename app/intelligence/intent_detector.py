"""Fast, deterministic intent signals (Arabic + Egyptian Arabic + English).

These run on every partial and final transcript in microseconds and drive decisions that must
not wait for (or depend on) the LLM: early handoff detection, cancelling a pending action on
"no / stop", and expecting a short answer after a confirmation question. The LLM still does
the open-ended understanding; this module only covers high-precision patterns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from app.intelligence import lexicon


class Intent(StrEnum):
    HUMAN_AGENT = "human_agent"
    CANCEL_SERVICE = "cancel_service"
    COMPLAINT = "complaint"
    TICKET_STATUS = "ticket_status"
    BILLING = "billing"
    TECHNICAL_ISSUE = "technical_issue"
    AFFIRM = "affirm"
    DENY = "deny"
    STOP = "stop"
    GREETING = "greeting"
    GOODBYE = "goodbye"
    REPEAT = "repeat"
    UNKNOWN = "unknown"


_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (
        Intent.HUMAN_AGENT,
        re.compile(
            r"(حد من خدمه العملاء|موظف|بني ادم|بنى ادم|انسان|مشرف|حولني|حوّلني|عايز اكلم حد|اكلم حد|"
            r"human|real person|agent|representative|operator|supervisor|speak to someone|talk to someone)"
        ),
    ),
    (Intent.STOP, re.compile(r"^(استني|استنى|لحظه|ثانيه|بس بس|stop|wait|hold on|one sec)\b")),
    (Intent.CANCEL_SERVICE, re.compile(r"(الغي|الغاء|اكنسل|كنسل|cancel|terminate|unsubscribe)")),
    (Intent.COMPLAINT, re.compile(r"(شكوي|اشتكي|مش راضي|زهقت|complain|complaint|unacceptable|ridiculous)")),
    (Intent.TICKET_STATUS, re.compile(r"(تذكره|التذكره|الشكوي اللي|رقم الطلب|ticket|case number|status of my)")),
    (
        Intent.BILLING,
        re.compile(r"(فاتوره|الفاتوره|فلوس|اتخصم|خصم|رصيد|مبلغ|bill|billing|charge|charged|refund|payment|invoice)"),
    ),
    (
        Intent.TECHNICAL_ISSUE,
        re.compile(r"(النت|الانترنت|الراوتر|مش شغال|واقع|بطيء|بطئ|عطل|internet|router|not working|slow|outage|down)"),
    ),
    (Intent.REPEAT, re.compile(r"(ممكن تعيد|تاني|مسمعتش|مش سامع|repeat|say that again|didn't hear|pardon)")),
    (Intent.GOODBYE, re.compile(r"(مع السلامه|سلام|شكرا كده|bye|goodbye|that's all|thats all)")),
    (Intent.GREETING, re.compile(r"^(السلام عليكم|اهلا|صباح الخير|مساء الخير|hello|hi|good morning|good evening)")),
]


@dataclass(frozen=True, slots=True)
class IntentResult:
    intents: tuple[Intent, ...]

    @property
    def primary(self) -> Intent:
        return self.intents[0] if self.intents else Intent.UNKNOWN

    def has(self, intent: Intent) -> bool:
        return intent in self.intents


def detect_intents(text: str) -> IntentResult:
    norm = lexicon.normalize_text(text)
    if not norm:
        return IntentResult(())
    found: list[Intent] = []
    if lexicon.is_negation(text):
        found.append(Intent.DENY)
    elif lexicon.is_affirmation(text):
        found.append(Intent.AFFIRM)
    for intent, pattern in _PATTERNS:
        if pattern.search(norm) and intent not in found:
            found.append(intent)
    return IntentResult(tuple(found))
