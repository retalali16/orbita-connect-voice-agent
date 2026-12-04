"""Lightweight frustration / urgency tracking across the call.

Signals: negative lexicon (Arabic + English), repeated complaints, the caller repeating the
same request (the agent is not helping), interruptions of the agent, and explicit urgency
words. Scores decay per turn so one bad moment does not dominate a long call.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from app.intelligence import lexicon

_NEGATIVE = lexicon.norm_set(
    {
        "زهقت",
        "تعبت",
        "مش معقول",
        "حرام",
        "مهزله",
        "مهزلة",
        "مستفز",
        "كل مره",
        "كل مرة",
        "بقالي",
        "للمره",
        "ابدا",
        "وحش",
        "سيء",
        "سيئ",
        "اسوأ",
        "غلط",
        "مش مقبول",
        "نصب",
        "حرامي",
        # Everyday Egyptian anger (added after the 2026-11-09 angry-caller test).
        "زفت",
        "قرف",
        "اتقرفت",
        "قرفتوني",
        "حسبي الله",
        "زباله",
        "فاشلين",
        "فاشل",
        "استهتار",
        "اهمال",
        "هشتكي",
        "هعمل شكوى",
        "هقدم شكوى",
        "حماية المستهلك",
        "محدش بيرد",
        "محدش بيعمل",
        "مش هدفع",
        "انتو ايه",
        "ridiculous",
        "terrible",
        "awful",
        "worst",
        "unacceptable",
        "angry",
        "frustrated",
        "useless",
        "again",
        "every time",
        "never",
        "scam",
        "joke",
        "fed up",
    }
)
_URGENT = lexicon.norm_set(
    {
        "ضروري",
        "حالا",
        "فورا",
        "دلوقتي حالا",
        "مستعجل",
        "طوارئ",
        "urgent",
        "immediately",
        "right now",
        "emergency",
        "asap",
    }
)


@dataclass
class SentimentTracker:
    frustration: float = 0.0  # 0..1
    urgency: float = 0.0  # 0..1
    interruptions: int = 0
    _recent: deque[str] = field(default_factory=lambda: deque(maxlen=4))

    def observe_utterance(self, text: str) -> None:
        norm = lexicon.normalize_text(text)
        self.frustration *= 0.85
        self.urgency *= 0.8
        matched = [phrase for phrase in _NEGATIVE if phrase and phrase in norm]
        # "حرامي" also contains "حرام", "اتقرفت" contains "قرف": one word counts once.
        hits = sum(1 for p in matched if not any(p != q and p in q for q in matched))
        self.frustration = min(1.0, self.frustration + 0.25 * hits)
        if any(p and p in norm for p in _URGENT):
            self.urgency = min(1.0, self.urgency + 0.5)
        tokens = set(norm.split())
        for previous in self._recent:
            prev_tokens = set(previous.split())
            if len(tokens) >= 3 and prev_tokens and len(tokens & prev_tokens) / len(tokens | prev_tokens) > 0.6:
                self.frustration = min(1.0, self.frustration + 0.2)  # caller repeating themselves
                break
        self._recent.append(norm)

    def observe_interruption(self) -> None:
        self.interruptions += 1
        self.frustration = min(1.0, self.frustration + 0.08)

    def describe(self) -> str:
        """The "Caller mood" line given to the model."""
        return f"{self.label}, urgent" if self.urgency >= 0.4 else self.label

    @property
    def label(self) -> str:
        if self.frustration >= 0.6:
            return "frustrated"
        if self.frustration >= 0.3:
            return "annoyed"
        return "neutral"
