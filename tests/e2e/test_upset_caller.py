"""Upset callers on the real call pipeline (scripted STT / LLM / TTS)."""

from __future__ import annotations

from typing import Any

from app.intelligence.sentiment import SentimentTracker
from tests.conftest import make_settings, wait_for
from tests.fixtures import audio_synth as synth


def _context(prompt: list[dict[str, Any]]) -> str:
    return next(str(m["content"]) for m in prompt if m["role"] == "system" and "CALL CONTEXT" in str(m["content"]))


async def test_very_upset_caller_with_no_human_available_is_answered(harness_factory) -> None:
    # Live 2026-11-09: the policy escalated, no human was reachable, and the caller got SILENCE.
    answer = "حقك تزعل، وأنا آسف. مفيش زميل متاح دلوقتي، تحب أسجلك طلب إن حد يكلمك؟"
    h = await harness_factory(
        ["أنا زهقت والخدمة زفت ودي مهزلة"],
        [answer],
        settings=make_settings(acs__transfer_target=None),
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.2))
    await wait_for(lambda: any("مفيش زميل متاح دلوقتي" in r for r in h.tts.requests), 8)
    assert any(e["type"] == "escalation_unavailable" for e in h.session.events)
    prompt = h.llm.prompts[-1]
    assert "Caller mood: frustrated" in _context(prompt)
    assert any(m["role"] == "system" and "no colleague is reachable" in str(m["content"]) for m in prompt)
    await h.hang_up()


async def test_accepted_callback_is_logged_not_offered_again(harness_factory) -> None:
    # Live 2026-11-09: "أيوة، سجل" re-triggered the escalation, the agent offered the call-back AGAIN and
    # nothing was ever recorded. The second turn must reach the model normally so it can log it.
    from tests.fixtures.fakes import tool_call

    h = await harness_factory(
        ["أنا زهقت والخدمة زفت ودي مهزلة", "أيوة سجل"],
        [
            "حقك تزعل، وأنا آسف. مفيش زميل متاح دلوقتي، تحب أسجلك طلب إن حد يكلمك؟",
            [tool_call("request_callback", "cb1", reason="العميل عايز حد يكلمه")],
            "تمام، اتسجل طلبك وزميلنا هيكلمك.",
        ],
        settings=make_settings(acs__transfer_target=None),
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.2))
    await wait_for(lambda: any("مفيش زميل متاح دلوقتي" in r for r in h.tts.requests), 8)
    await h.wait_listening(timeout=10)
    await h.caller.say_and_wait(synth.speech(1.0, seed=4))
    await wait_for(lambda: any(m.get("tool_call_id") == "cb1" for m in h.llm.prompts[-1]), 8)
    escalations = [e for e in h.session.events if e["type"] == "escalation_unavailable"]
    assert len(escalations) == 1  # explained once; the accepted call-back is handled by the model
    await h.hang_up()


def test_anger_words_count_once_and_calm_words_do_not_count() -> None:
    t = SentimentTracker()
    t.observe_utterance("ده حرامي")  # "حرامي" contains "حرام": one hit, not two
    assert abs(t.frustration - 0.25) < 1e-9
    calm = SentimentTracker()
    for text in ("الباقة كفاية", "السرعة مش طبيعية", "ده كلام مظبوط", "النت فاصل من امبارح"):
        calm.observe_utterance(text)
    assert calm.label == "neutral"
    angry = SentimentTracker()
    angry.observe_utterance("الخدمة زفت وانا اتقرفت")
    assert angry.label == "annoyed" and angry.describe() == "annoyed"
    angry.observe_utterance("عايز حالا وإلا هقدم شكوى لحماية المستهلك")
    assert angry.describe() == "frustrated, urgent"
