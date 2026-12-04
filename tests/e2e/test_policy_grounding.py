"""End-to-end policy grounding through the real call pipeline (VAD, endpointing, orchestrator,
output validator, TTS worker, playback). Only STT, LLM, TTS and the knowledge retriever are
doubles; the retriever double returns RetrievalResult objects like the Azure-backed one."""

from __future__ import annotations

from typing import Any

from app.llm import prompts
from app.retrieval.retriever import Passage, RetrievalResult
from tests.conftest import make_settings, wait_for
from tests.fixtures import audio_synth as synth


class StubRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.queries: list[str] = []

    async def retrieve(self, query: str, language: str | None = None, **kw: Any) -> RetrievalResult:
        self.queries.append(query)
        return self.result


REFUND = Passage(
    "kb-12",
    "synthetic-policy-kb",
    "Policies",
    "Card payments: refunded within 7 to 10 business days after approval.",
    "blob://kb/policy.pdf",
    0.031,
    None,
    section="KB > 5.1 POL-REF-001 — Refund Timelines",
    policy_ids=("POL-REF-001",),
)
EVIDENCE = RetrievalResult([REFUND], confident=True, top_score=0.031, mode="hybrid")
NO_EVIDENCE = RetrievalResult([], confident=False)


def _blocked(h: Any) -> list[dict[str, Any]]:
    return [e for e in h.session.events if e["type"] == "output_blocked"]


def _has_kb_tool_result(messages: list[dict[str, Any]]) -> bool:
    return any(m["role"] == "tool" and str(m["tool_call_id"]).startswith("kb_auto_") for m in messages)


async def test_policy_question_forces_lookup_and_grounded_answer_is_spoken(harness_factory) -> None:
    question = "إيه شروط استرجاع الفلوس؟"
    retriever = StubRetriever(EVIDENCE)
    answer = "الاسترداد على الكارت بياخد من 7 إلى 10 أيام عمل بعد الموافقة."
    h = await harness_factory(
        [question],
        [lambda msgs: answer if _has_kb_tool_result(msgs) else "رد من غير بحث."],
        deps_overrides={"retriever": retriever},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: any("7 إلى 10" in r for r in h.tts.requests), 6)
    assert retriever.queries and set(retriever.queries) == {question}  # executed by the orchestrator
    first_prompt = h.llm.prompts[-1]
    auto = [m for m in first_prompt if m["role"] == "assistant" and m.get("tool_calls")]
    assert auto and auto[0]["tool_calls"][0]["function"]["name"] == "search_kb"
    assert "رد من غير بحث." not in h.tts.requests and not _blocked(h)
    assert any(e["type"] == "policy_lookup_enforced" for e in h.session.events)
    await h.hang_up()


async def test_unsupported_policy_claim_never_reaches_tts(harness_factory) -> None:
    invented = "الفلوس بترجع خلال 14 يوم عمل من غير أي رسوم."
    h = await harness_factory(
        ["هل في رسوم على إلغاء الخدمة؟"],
        [invented],
        deps_overrides={"retriever": StubRetriever(NO_EVIDENCE)},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: prompts.POLICY_UNCONFIRMED["ar"] in h.tts.requests, 6)
    assert invented not in h.tts.requests and not any("14" in r for r in h.tts.requests)
    assert any(r.startswith("ungrounded_policy") for e in _blocked(h) for r in e["reasons"])
    tool_results = [m for m in h.llm.prompts[-1] if m["role"] == "tool"]
    assert tool_results and '"found": false' in tool_results[0]["content"]
    await h.hang_up()


async def test_partially_supported_answer_separates_confirmed_from_unconfirmed(harness_factory) -> None:
    confirmed = "الاسترداد على الكارت من 7 إلى 10 أيام عمل."
    unsupported = "ورسوم الإلغاء 200 جنيه."
    h = await harness_factory(
        ["الفلوس هترجع إمتى ورسوم الإلغاء كام؟"],
        [f"{confirmed} {unsupported}"],
        deps_overrides={"retriever": StubRetriever(EVIDENCE)},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.2))
    await wait_for(lambda: prompts.POLICY_UNCONFIRMED["ar"] in h.tts.requests, 6)
    spoken = h.tts.requests
    assert confirmed in spoken and unsupported not in spoken
    assert spoken.index(confirmed) < spoken.index(prompts.POLICY_UNCONFIRMED["ar"])
    assert any("unsupported_number:200" in r for e in _blocked(h) for r in e["reasons"])
    await h.hang_up()


async def test_two_unanswered_policy_questions_trigger_transfer(harness_factory) -> None:
    settings = make_settings(acs__transfer_target="+201000000999")
    retriever = StubRetriever(NO_EVIDENCE)
    reply = "مش قادر أأكد المعلومة دي دلوقتي."
    h = await harness_factory(
        ["فوايد التقسيط على 12 شهر كام؟", "طب فيه خصم للشركات لو طلبت كمية كبيرة؟"],
        [reply, reply],
        settings=settings,
        deps_overrides={"retriever": retriever},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: reply in h.tts.requests, 6)
    await h.wait_listening()
    assert not [e for e in h.session.events if e["type"] == "transfer_requested"]  # one miss: no transfer
    await h.caller.say_and_wait(synth.speech(1.1, seed=4))
    await wait_for(lambda: any(e["type"] == "transfer_requested" for e in h.session.events), 8)
    requested = next(e for e in h.session.events if e["type"] == "transfer_requested")
    assert requested["reason"] == "knowledge_gap" and h.session.escalation.kb_misses == 2
    # No ACS in the test: the transfer fails and the caller is told so (never "you are transferred").
    first_sentence = prompts.TRANSFER_FAILED["ar"].split(". ")[0]  # fixed prompts are spoken sentence by sentence
    await wait_for(lambda: any(r.startswith(first_sentence) for r in h.tts.requests), 8)
    assert not any(e["type"] == "transfer_result" and e["status"] == "accepted" for e in h.session.events)
    await h.hang_up()


async def test_non_policy_turns_have_no_forced_lookup(harness_factory) -> None:
    retriever = StubRetriever(EVIDENCE)
    h = await harness_factory(
        ["النت قاطع من امبارح"], ["تمام، هشوف المشكلة دي."], deps_overrides={"retriever": retriever}
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: "تمام، هشوف المشكلة دي." in h.tts.requests, 6)
    assert retriever.queries == [] and not _blocked(h)
    await h.hang_up()
