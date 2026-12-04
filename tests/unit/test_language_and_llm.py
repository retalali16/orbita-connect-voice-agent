"""Chunker, output validator, context manager, lexicon/intent/sentiment/escalation, language."""

from __future__ import annotations

from app.intelligence import lexicon
from app.intelligence.escalation import EscalationPolicy
from app.intelligence.intent_detector import Intent, detect_intents
from app.intelligence.language_detector import LanguageTracker, script_language
from app.intelligence.sentiment import SentimentTracker
from app.llm.context_manager import ConversationContext, estimate_tokens
from app.llm.output_validator import OutputValidator
from app.llm.response_chunker import SentenceChunker


def chunk(tokens: list[str], **kw) -> list[str]:
    c = SentenceChunker(**kw)
    out: list[str] = []
    for t in tokens:
        out += c.push(t)
    return out + c.flush()


def test_chunker_sentences_numbers_abbreviations() -> None:
    assert chunk(list("Your balance is 3.5 dollars. Dr. Smith will call, e.g. tomorrow. Bye")) == [
        "Your balance is 3.5 dollars.",
        "Dr. Smith will call, e.g. tomorrow.",
        "Bye",
    ]


def test_chunker_arabic_punctuation_and_eager_first_clause() -> None:
    out = chunk(["تمام يا فندم، أنا شايف إن عندك تذكرة مفتوحة بخصوص النت، ", "وهتابعها دلوقتي. ", "تحب حاجة تانية؟"])
    assert out[0].endswith("،")  # first chunk emitted early at a clause boundary
    assert out[-1] == "تحب حاجة تانية؟"


def test_chunker_never_splits_words_on_runaway_text() -> None:
    out = chunk(["word " * 120])
    assert all(len(c) <= 260 for c in out) and "".join(c.replace(" ", "") for c in out) == "word" * 120


def test_validator_blocks_ungrounded_ticket_and_unconfirmed_claims() -> None:
    v = OutputValidator()
    assert v.check("رقم التذكرة TCK-1234567.").blocked
    v.register_ticket("TCK-1234567")
    assert not v.check("رقم التذكرة TCK-1234567.").blocked
    assert v.check("You have been transferred to an agent.").blocked
    assert v.check("تم فتح التذكرة بنجاح.").blocked
    v.ticket_created_this_turn = True
    assert not v.check("تم فتح التذكرة بنجاح.").blocked


def test_validator_strips_markdown_and_redacts_echoed_pii() -> None:
    r = OutputValidator().check("**Sure**, your card 4111 1111 1111 1111 is noted 🎉")
    assert "**" not in r.text and "🎉" not in r.text and "[REDACTED_CARD_NUMBER]" in r.text
    assert not r.blocked


def test_context_trimming_keeps_tool_pairs_together() -> None:
    ctx = ConversationContext("Contoso", token_budget=400, keep_recent_units=2)
    for i in range(10):
        ctx.add_user(f"user message number {i} " * 5)
        ctx.add_assistant(
            "", tool_calls=[{"id": f"c{i}", "type": "function", "function": {"name": "search_kb", "arguments": "{}"}}]
        )
        ctx.add_tool_result(f"c{i}", '{"found": false}')
        ctx.add_assistant(f"answer {i}")
    msgs = ctx.build_messages()
    call_ids = [tc["id"] for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]]
    result_ids = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert call_ids == result_ids and len(call_ids) < 10
    old = ctx.units_to_summarize()
    assert old and old[0]["role"] == "user"


def test_context_merge_unanswered_user() -> None:
    ctx = ConversationContext("Contoso", 4000, 8)
    ctx.add_user("عايز أغير الباقة")
    assert ctx.last_user_unanswered() == "عايز أغير الباقة"
    ctx.replace_last_user("عايز أغير الباقة وكمان أعرف السعر")
    assert [m["content"] for m in ctx.build_messages() if m["role"] == "user"] == ["عايز أغير الباقة وكمان أعرف السعر"]


def test_token_estimate_is_conservative_for_arabic() -> None:
    assert estimate_tokens("مرحبا " * 100) > estimate_tokens("hello " * 100)


def test_lexicon_normalization_and_signals() -> None:
    assert lexicon.normalize_text("أَهْلاً   بِكَ!") == "اهلا بك"
    assert lexicon.is_backchannel("آه") and lexicon.is_backchannel("ok ok") and not lexicon.is_backchannel("استنى")
    assert lexicon.ends_with_continuation("I want to cancel because")
    assert lexicon.ends_with_continuation("أنا عايز")
    assert lexicon.is_affirmation("أيوه") and lexicon.is_negation("لا مش كده")


def test_intents_arabic_english() -> None:
    assert detect_intents("عايز أكلم موظف لو سمحت").has(Intent.HUMAN_AGENT)
    assert detect_intents("I need to speak to a real person").has(Intent.HUMAN_AGENT)
    assert detect_intents("الفاتورة اتخصم منها مبلغ غلط").has(Intent.BILLING)
    assert detect_intents("النت واقع من امبارح").has(Intent.TECHNICAL_ISSUE)
    assert detect_intents("لا").primary is Intent.DENY


def test_sentiment_and_escalation() -> None:
    s = SentimentTracker()
    policy = EscalationPolicy()
    s.observe_utterance("أنا زهقت بجد ده مش معقول كل مرة نفس المشكلة")
    assert s.frustration > 0.5
    first = policy.observe_turn(detect_intents("عايز أكلم موظف"), s)
    assert first.escalate and first.reason == "caller_requested_human"
    calm = SentimentTracker()
    p2 = EscalationPolicy()
    assert not p2.observe_turn(detect_intents("عايز أكلم موظف"), calm).escalate  # LLM handles first ask
    assert p2.observe_turn(detect_intents("حولني لموظف"), calm).escalate
    assert not EscalationPolicy().observe_kb_miss().escalate


def test_language_tracking_with_hysteresis() -> None:
    assert script_language("عايز أعرف رصيدي") == "ar-EG" and script_language("hello there") == "en-US"
    t = LanguageTracker("ar-EG")
    assert t.observe("ok", None) == "ar-EG"  # single English word does not flip the voice
    assert t.observe("I would like to check my balance", None) == "en-US"
    assert t.observe("تمام", "ar-EG") == "en-US"
    assert t.observe("طيب", "ar-EG") == "ar-EG"
