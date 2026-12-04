"""Deterministic escalation policy.

The LLM may call ``handoff`` on its own, but the orchestrator also escalates when:

* the caller explicitly asks for a human (twice, or once with high frustration);
* frustration stays high;
* the agent failed to help repeatedly (knowledge-base misses, tool failures, STT failures).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.intelligence import lexicon
from app.intelligence.intent_detector import Intent, IntentResult
from app.intelligence.sentiment import SentimentTracker


@dataclass(frozen=True, slots=True)
class EscalationDecision:
    escalate: bool
    reason: str = ""


@dataclass
class EscalationPolicy:
    human_requests: int = 0
    kb_misses: int = 0
    tool_failures: int = 0
    unintelligible_turns: int = 0
    max_kb_misses: int = 2
    max_tool_failures: int = 2
    max_unintelligible: int = 3
    frustration_threshold: float = 0.75
    _missed_questions: set[str] = field(default_factory=set)

    def observe_turn(self, intents: IntentResult, sentiment: SentimentTracker) -> EscalationDecision:
        if intents.has(Intent.HUMAN_AGENT):
            self.human_requests += 1
            # First request: the LLM handles it (it may resolve quickly or hand off itself).
            if self.human_requests >= 2 or sentiment.frustration >= 0.5:
                return EscalationDecision(True, "caller_requested_human")
        if sentiment.frustration >= self.frustration_threshold:
            return EscalationDecision(True, "high_frustration")
        return EscalationDecision(False)

    def observe_kb_miss(self, question: str | None = None) -> EscalationDecision:
        """Count an unanswered policy question. The same question looked up again (the forced
        lookup and a model-issued search_kb, or a re-run speculative turn) counts once."""
        if question is not None:
            key = lexicon.normalize_text(question)
            if key in self._missed_questions:
                return EscalationDecision(self.kb_misses >= self.max_kb_misses, "knowledge_gap")
            self._missed_questions.add(key)
        self.kb_misses += 1
        if self.kb_misses >= self.max_kb_misses:
            return EscalationDecision(True, "knowledge_gap")
        return EscalationDecision(False)

    def observe_tool_failure(self) -> EscalationDecision:
        self.tool_failures += 1
        if self.tool_failures >= self.max_tool_failures:
            return EscalationDecision(True, "repeated_tool_failures")
        return EscalationDecision(False)

    def observe_unintelligible(self) -> EscalationDecision:
        self.unintelligible_turns += 1
        if self.unintelligible_turns >= self.max_unintelligible:
            return EscalationDecision(True, "cannot_understand_caller")
        return EscalationDecision(False)

    def reset_unintelligible(self) -> None:
        self.unintelligible_turns = 0
