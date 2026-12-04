"""Speculative turn-taking: start the LLM during the end-of-turn silence, hold audio until confirmed."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from app.database.repositories.tickets import CreateResult, TicketView
from tests.conftest import make_settings, wait_for
from tests.fixtures import audio_synth as synth
from tests.fixtures.fakes import TextDelta, tool_call, user_messages


async def _speech_end_to_first_audio(harness_factory, speculative: bool) -> tuple[float, dict[str, int]]:
    settings = make_settings()
    settings.audio.speculative_after_ms = 250 if speculative else 0
    h = await harness_factory(
        ["محتاج أعرف مواعيد الفرع"],
        ["الفرع بيفتح من تسعة الصبح لخمسة المسا."],
        settings=settings,
        llm_first_token_s=0.45,
    )
    await h.wait_listening()
    loop = asyncio.get_running_loop()
    before = len(h.transport.audio_times())
    await h.caller.say_and_wait(synth.speech(1.0))
    speech_end = loop.time()
    await wait_for(lambda: len(h.transport.audio_times()) > before, 5)
    latency = h.transport.audio_times()[before] - speech_end
    await h.wait_listening()
    stats = dict(h.session.conversation.speculation)
    await h.hang_up()
    return latency, stats


async def test_speculation_cuts_response_latency(harness_factory) -> None:
    baseline, base_stats = await _speech_end_to_first_audio(harness_factory, speculative=False)
    fast, spec_stats = await _speech_end_to_first_audio(harness_factory, speculative=True)
    assert base_stats["started"] == 0
    assert spec_stats == {"started": 1, "promoted": 1, "discarded": 0}
    # The LLM's first-token latency now overlaps the end-of-turn silence window.
    assert baseline - fast >= 0.2, (baseline, fast)


async def test_discarded_speculation_leaks_no_audio_and_no_side_effects(harness_factory) -> None:
    created: list[dict[str, Any]] = []

    class Tickets:
        async def create_idempotent(self, **kw: Any) -> CreateResult:
            created.append(kw)
            now = datetime.now(UTC)
            return CreateResult(
                TicketView("TCK-4000001", kw["category"], kw["summary"], "open", now, now, kw["call_id"]), created=True
            )

    h = await harness_factory(
        ["عايز أفتح تذكرة", "بخصوص الفاتورة الأخيرة"],
        [
            [tool_call("create_ticket", "t1", category="billing", issue_summary="Dispute about the latest invoice")],
            [TextDelta("تمام يا فندم، اتسجلت الشكوى.")],
        ],
        deps_overrides={"tickets": Tickets()},
        llm_first_token_s=0.05,
    )
    await h.wait_listening()
    loop = asyncio.get_running_loop()
    before_audio = len(h.transport.audio_times())
    await h.caller.say_and_wait(synth.speech(0.9))
    await asyncio.sleep(0.42)  # > 250 ms speculative trigger, < 550 ms end-of-turn
    assert h.session.conversation.speculation["started"] == 1
    assert not created, "side-effect tool must never run on a speculation"
    await h.caller.say_and_wait(synth.speech(1.1, seed=5))  # caller continues
    resumed_at = loop.time()
    await wait_for(lambda: len(created) == 1, 6)
    await h.wait_listening(timeout=10)

    assert h.session.conversation.speculation["discarded"] >= 1
    # No audio was sent between the greeting and the confirmed end of the real turn.
    first_response_audio = h.transport.audio_times()[before_audio]
    assert first_response_audio > resumed_at
    final_prompt = h.llm.calls[-1]
    assert user_messages(final_prompt)[-1] == "عايز أفتح تذكرة بخصوص الفاتورة الأخيرة"
    assert len(created) == 1
    assert len(user_messages(final_prompt)) == 1  # the provisional message was rolled back, not duplicated
    await h.hang_up()
