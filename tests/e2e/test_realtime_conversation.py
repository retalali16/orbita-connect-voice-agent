"""End-to-end real-time conversation tests on the real session pipeline.

Audio is streamed in real time through the ACS JSON media protocol; VAD, endpointing, state
machine, playback pacing and interruption handling are production code. Only Azure services
(STT, LLM, TTS) are scripted fakes.
"""

from __future__ import annotations

import asyncio

from app.core.telemetry import Metric, metrics
from app.orchestrator.state_machine import CallState
from tests.conftest import wait_for
from tests.fixtures import audio_synth as synth
from tests.fixtures.fakes import assistant_messages, tool_call, user_messages

LONG_REPLY = (
    "تمام يا فندم، هشرح لحضرتك الخطوات. أول حاجة افصل الراوتر من الكهربا. "
    "بعد كده استنى دقيقة كاملة. وبعدين وصّله تاني واستنى اللمبات تنور. "
    "لو المشكلة لسه موجودة كلمنا تاني. وأنا هفضل معاك على الخط."
)


async def test_basic_turn_response_and_metrics(harness_factory) -> None:
    # The scripted reply must not state an amount: with no tool or policy source for it, the
    # grounding guard (correctly) blocks "مية جنيه" since currency words count as policy claims.
    h = await harness_factory(["عايز أعرف رصيدي"], ["رصيد حضرتك ظاهر قدامي. تحب أساعدك في حاجة تانية؟"])
    await h.wait_listening()  # greeting finished
    greeting_requests = len(h.tts.requests)
    await h.caller.say_and_wait(synth.speech(1.2))
    await wait_for(lambda: len(h.llm.prompts) == 1, 4)
    await h.wait_speaking()
    await h.wait_listening()

    assert user_messages(h.llm.prompts[0])[-1] == "عايز أعرف رصيدي"
    assert h.tts.requests[greeting_requests:] == ["رصيد حضرتك ظاهر قدامي.", "تحب أساعدك في حاجة تانية؟"]
    roles = [s["role"] for s in h.session.transcript]
    assert roles == ["assistant", "user", "assistant"]
    summary = metrics.summary()
    for metric in (
        Metric.VAD_SPEECH_ONSET,
        Metric.END_OF_TURN,
        Metric.STT_PARTIAL,
        Metric.LLM_FIRST_TOKEN,
        Metric.TTS_FIRST_AUDIO,
        Metric.FIRST_AUDIBLE_RESPONSE,
    ):
        assert metric.value in summary, metric
    await h.hang_up()


async def test_barge_in_stops_playback_discards_stale_audio_and_reprocesses(harness_factory) -> None:
    h = await harness_factory(
        ["عندي مشكلة في النت", "استنى استنى مش ده اللي أقصده النت شغال بس بطيء"],
        [LONG_REPLY, "آسف يا فندم. يعني السرعة بطيئة، هشوف الموضوع ده دلوقتي."],
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await h.wait_speaking(min_frames=40)  # AI has been audible for ~0.8 s

    spoken_before = h.session.turns.current.spoken_count if h.session.turns.current else 0
    interrupt_at = asyncio.get_running_loop().time()
    h.caller.say(synth.speech(1.6, seed=5))
    await wait_for(lambda: len(h.transport.stop_times()) == 1, 2.0)
    stop_at = h.transport.stop_times()[0]

    # 1. Playback stopped quickly (sustained-speech rule: 320 ms + VAD onset + processing).
    assert stop_at - interrupt_at < 0.7
    assert h.state in (CallState.INTERRUPTED, CallState.LISTENING)
    # 2. Old audio discarded: nothing from the old generation is sent after StopAudio.
    await wait_for(lambda: len(h.llm.prompts) == 2, 5)
    second_call_at = h.llm.prompt_times[1]
    assert not [t for t in h.transport.audio_times() if stop_at < t < second_call_at]
    assert len(h.session.interruptions.records) == 1
    assert h.session.interruptions.records[0].dropped_frames > 0 or h.session.playback.stale_dropped > 0
    # 3. New speech recognized + context updated with what was actually heard.
    second_prompt = h.llm.prompts[1]
    assert user_messages(second_prompt)[-1] == "استنى استنى مش ده اللي أقصده النت شغال بس بطيء"
    interrupted = [m for m in assistant_messages(second_prompt) if "[interrupted by caller]" in m]
    assert len(interrupted) == 1
    heard = interrupted[0].replace("[interrupted by caller]", "").strip()
    assert heard and heard in LONG_REPLY and heard != LONG_REPLY  # only the spoken part
    assert spoken_before <= LONG_REPLY.count(".")
    # 4. AI answers the new request.
    await h.wait_speaking()
    await h.wait_listening()
    assert "آسف يا فندم." in h.tts.requests
    assert metrics.summary()[Metric.BARGE_IN.value]["count"] == 1
    await h.hang_up()


async def test_unrecognised_interruption_hands_the_floor_back(harness_factory) -> None:
    # Live finding: the caller cut the agent off, the recognizer returned nothing for the
    # interrupting words, and both sides then waited in silence for 30 s.
    h = await harness_factory(["عندي مشكلة في النت", ""], [LONG_REPLY])
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await h.wait_speaking(min_frames=40)
    # 1 s of speech: long enough to be a real interruption without recognised words (shorter
    # unrecognised voice is treated like a cough and the agent keeps talking - see test_audio).
    h.caller.say(synth.speech(1.0, seed=5))
    await wait_for(lambda: len(h.transport.stop_times()) == 1, 2.5)
    await wait_for(lambda: "اتفضل يا فندم، سامع حضرتك." in h.tts.requests, 5)
    await h.wait_listening()
    assert len(h.llm.prompts) == 1  # nothing was invented from the unrecognised audio
    assert any(e["type"] == "noise_discarded" for e in h.session.events)
    await h.hang_up()


async def test_late_transcript_is_answered_without_asking_to_repeat(harness_factory) -> None:
    # Live 2026-11-09: the segment was discarded as "no transcript", the agent started "معلش، الصوت
    # مكانش واضح" and the caller's words arrived ~0.5 s later, so it cut itself off.
    h = await harness_factory(
        ["كنت عايزة أعرف حاجة"],
        ["أكيد، اتفضلي."],
        stt_kwargs={"latency_s": 1.3, "partial_every_ms": 100_000},  # no partials, a slow final
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: "أكيد، اتفضلي." in h.tts.requests, 6)
    assert any(e["type"] == "noise_discarded" for e in h.session.events)  # the case under test happened
    assert not any("الصوت مكانش واضح" in r for r in h.tts.requests)
    await h.hang_up()


async def test_repeated_interruptions_are_each_handled_once(harness_factory) -> None:
    h = await harness_factory(
        ["سؤال أول", "لا استنى عندي سؤال تاني مختلف", "معلش استنى تاني سؤال تالت خالص"],
        [LONG_REPLY, LONG_REPLY, "تمام، اتفضل."],
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(0.8))
    await h.wait_speaking(min_frames=30)
    await h.caller.say_and_wait(synth.speech(1.4, seed=8))
    await wait_for(lambda: len(h.llm.prompts) == 2, 5)
    await h.wait_speaking(min_frames=30)
    await h.caller.say_and_wait(synth.speech(1.4, seed=9))
    await wait_for(lambda: len(h.llm.prompts) == 3, 5)
    await h.wait_listening()

    assert len(h.session.interruptions.records) == 2
    assert len(h.transport.stop_times()) == 2
    third = h.llm.prompts[2]
    assert sum("[interrupted by caller]" in m for m in assistant_messages(third)) == 2
    assert user_messages(third)[-1] == "معلش استنى تاني سؤال تالت خالص"
    await h.hang_up()


async def test_short_acknowledgment_while_agent_speaks_does_not_interrupt(harness_factory) -> None:
    h = await harness_factory(["اشرحلي الخطوات", "آه"], [LONG_REPLY])
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await h.wait_speaking(min_frames=25)
    await h.caller.say_and_wait(synth.speech(0.24, seed=3))  # short "آه" backchannel
    await h.wait_listening(timeout=15)

    assert not h.transport.stop_times()
    assert not h.session.interruptions.records
    assert len(h.llm.prompts) == 1
    assert any(e["type"] == "backchannel" for e in h.session.events)
    assert h.tts.requests[-1].startswith("لو المشكلة") or "وأنا هفضل معاك على الخط." in h.tts.requests
    await h.hang_up()


async def test_pause_mid_sentence_is_one_turn(harness_factory) -> None:
    h = await harness_factory(["أنا عايز ألغي الاشتراك عشان", "السعر غالي عليا"], ["تمام يا فندم، فاهم."])
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.4))
    await asyncio.sleep(0.9)  # thinking pause, longer than the base 550 ms endpoint
    assert not h.llm.prompts, "endpoint fired during a mid-sentence pause"
    await h.caller.say_and_wait(synth.speech(0.9, seed=4))
    await wait_for(lambda: len(h.llm.prompts) == 1, 4)
    await h.wait_listening()
    assert user_messages(h.llm.prompts[0])[-1] == "أنا عايز ألغي الاشتراك عشان السعر غالي عليا"
    assert len(h.llm.prompts) == 1
    await h.hang_up()


async def test_background_noise_is_ignored_and_speech_in_noise_recognized(harness_factory) -> None:
    noise = synth.fan_noise(6.0, level_dbfs=-36.0)
    h = await harness_factory(["عايز أكلم حد في الفواتير"], ["حاضر يا فندم."], caller_kwargs={"background": noise})
    await h.wait_listening()
    await asyncio.sleep(2.0)  # only fan noise + a knock
    h.caller.say(synth.mix(synth.concat(synth.click(), synth.silence(0.3)), synth.fan_noise(0.34, -36.0)))
    await asyncio.sleep(1.0)
    assert not h.llm.prompts
    assert not h.stt.recognized, "noise reached the recognizer as speech"
    await h.caller.say_and_wait(synth.mix(synth.speech(1.3), synth.fan_noise(1.3, -36.0)))
    await wait_for(lambda: len(h.llm.prompts) == 1, 4)
    assert user_messages(h.llm.prompts[0])[-1] == "عايز أكلم حد في الفواتير"
    await h.hang_up()


async def test_vad_false_positive_without_transcript_is_discarded(harness_factory) -> None:
    # A loud non-speech sound that VAD accepts but the recognizer returns NoMatch for ("" entry).
    h = await harness_factory(["", "عايز أدفع الفاتورة"], ["تمام يا فندم."])
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(0.5, f0=300, seed=13))
    await wait_for(lambda: any(e["type"] == "noise_discarded" for e in h.session.events), 4)
    assert not h.llm.prompts
    await h.caller.say_and_wait(synth.speech(1.2, seed=14))
    await wait_for(lambda: len(h.llm.prompts) == 1, 4)
    assert user_messages(h.llm.prompts[0])[-1] == "عايز أدفع الفاتورة"
    await h.hang_up()


async def test_two_consecutive_turns_before_answer_are_merged(harness_factory) -> None:
    h = await harness_factory(
        ["عايز أغير الباقة", "وكمان عايز أعرف سعر الباقة الجديدة"],
        [
            # The latest *user* message (a price question now also gets a mandatory search_kb
            # lookup, so the prompt can end with that tool result rather than the user turn).
            lambda msgs: (
                "تمام، هغير الباقة وأقولك السعر." if "وكمان" in user_messages(msgs)[-1] else "رد قديم مش المفروض يتقال."
            )
        ],
        llm_first_token_s=1.5,  # slow model: the caller keeps talking while we "think"
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(0.9))
    await wait_for(lambda: h.state is CallState.THINKING, 3)
    await h.caller.say_and_wait(synth.speech(1.4, seed=6))
    await wait_for(lambda: any("وكمان" in user_messages(c)[-1] for c in h.llm.calls), 6)
    await h.wait_listening(timeout=10)

    merged = user_messages(h.llm.calls[-1])
    assert merged[-1] == "عايز أغير الباقة وكمان عايز أعرف سعر الباقة الجديدة"
    assert len(merged) == 1
    assert "رد قديم مش المفروض يتقال." not in h.tts.requests
    assert not h.transport.stop_times()  # nothing had been played, so no StopAudio needed
    await h.hang_up()


async def test_silence_after_incomplete_sentence_prompts_to_continue(harness_factory) -> None:
    h = await harness_factory(["أنا عايز", "أغير رقم الموبايل"], ["تمام، هساعدك تغير الرقم."])
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(0.6))
    await wait_for(lambda: any("كمّل" in r for r in h.tts.requests), 4)  # continue prompt
    assert not h.llm.prompts
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0, seed=7))
    await wait_for(lambda: len(h.llm.prompts) == 1, 4)
    assert user_messages(h.llm.prompts[0])[-1] == "أنا عايز أغير رقم الموبايل"
    await h.hang_up()


async def test_short_acknowledgment_while_listening_is_a_fast_turn(harness_factory) -> None:
    h = await harness_factory(["تمام"], ["حاضر، هسجل الطلب."])
    await h.wait_listening()
    loop = asyncio.get_running_loop()
    await h.caller.say_and_wait(synth.speech(0.35))
    spoke_end = loop.time()
    await wait_for(lambda: len(h.llm.prompts) == 1, 3)
    assert user_messages(h.llm.prompts[0])[-1] == "تمام"
    assert h.llm.prompt_times[0] - spoke_end < 1.2
    await h.hang_up()


async def test_network_jitter_does_not_break_turn_detection(harness_factory) -> None:
    # Every 10th frame arrives 60 ms late (bursty delivery), like a congested network path.
    def jitter(i: int) -> float:
        return 0.06 if i % 10 == 0 else 0.0

    h = await harness_factory(["محتاج مساعدة في الفاتورة"], ["أكيد يا فندم."], caller_kwargs={"jitter": jitter})
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.2))
    await wait_for(lambda: len(h.llm.prompts) == 1, 4)
    await h.wait_listening()
    assert len(h.llm.prompts) == 1
    await h.hang_up()


async def test_disconnect_mid_response_ends_session_cleanly(harness_factory) -> None:
    h = await harness_factory(["اشرحلي"], [LONG_REPLY])
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(0.8))
    await h.wait_speaking(min_frames=10)
    h.transport.disconnect()
    await asyncio.wait_for(h.task, 10)
    await h.caller.stop()
    assert h.session.end_reason == "media_disconnected"
    assert h.session.state.state is CallState.ENDED
    assert h.session.supervisor.active == 0
    assert h.stt.stopped
    assert not h.session.vault.labels()


async def test_concurrent_sessions_are_isolated(harness_factory) -> None:
    harnesses = [
        await harness_factory([f"سؤال رقم {i}", f"استنى سؤال تاني {i}"], [LONG_REPLY, f"إجابة خاصة بالعميل {i}."])
        for i in range(5)
    ]
    await asyncio.gather(*(h.wait_listening(timeout=12) for h in harnesses))

    async def run(h, i: int) -> None:
        await h.caller.say_and_wait(synth.speech(0.8, seed=i))
        await h.wait_speaking(min_frames=25, timeout=12)
        await h.caller.say_and_wait(synth.speech(1.4, seed=20 + i))
        await wait_for(lambda: len(h.llm.prompts) == 2, 8)
        await h.wait_listening(timeout=12)

    await asyncio.gather(*(run(h, i) for i, h in enumerate(harnesses)))
    for i, h in enumerate(harnesses):
        assert user_messages(h.llm.prompts[1])[-1] == f"استنى سؤال تاني {i}"
        assert f"إجابة خاصة بالعميل {i}." in h.tts.requests
        assert all(f"خاصة بالعميل {j}" not in " ".join(h.tts.requests) for j in range(5) if j != i)
        assert len(h.session.interruptions.records) == 1
    await asyncio.gather(*(h.hang_up() for h in harnesses))


async def test_interruption_during_side_effect_tool_reconciles_result(harness_factory) -> None:
    from app.database.repositories.tickets import CreateResult, TicketView

    class SlowTickets:
        def __init__(self) -> None:
            self.created = 0

        async def create_idempotent(self, **kwargs):
            await asyncio.sleep(2.5)  # long enough that the interruption always lands mid-tool
            self.created += 1
            from datetime import UTC, datetime

            now = datetime.now(UTC)
            return CreateResult(
                TicketView("TCK-1234567", kwargs["category"], kwargs["summary"], "open", now, now, kwargs["call_id"]),
                created=True,
            )

    tickets = SlowTickets()
    h = await harness_factory(
        ["النت قاطع من امبارح", "استنى هو كمان التليفون الأرضي مش شغال"],
        [
            [tool_call("create_ticket", "call_a", category="technical", issue_summary="Internet down since yesterday")],
            "تمام، فاهم.",
        ],
        deps_overrides={"tickets": tickets},
    )
    await h.wait_listening()
    await h.caller.say_and_wait(synth.speech(1.0))
    await wait_for(lambda: any("لحظة" in r for r in h.tts.requests), 4)  # filler while the tool runs
    await h.wait_speaking(min_frames=5)
    await h.caller.say_and_wait(synth.speech(1.5, seed=11))  # interrupt while ticket insert is running
    assert tickets.created == 0, "interruption must land while the ticket insert is still running"
    await wait_for(lambda: len(h.session.interruptions.records) == 1, 3)
    await wait_for(lambda: tickets.created == 1, 6)
    interrupt_text = "استنى هو كمان التليفون الأرضي مش شغال"
    await wait_for(lambda: any(user_messages(p)[-1:] == [interrupt_text] for p in h.llm.prompts), 6)
    second = next(p for p in h.llm.prompts if user_messages(p)[-1:] == [interrupt_text])
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0]["tool_call_id"] == "call_a"  # history stays API-valid
    await wait_for(lambda: any("TCK-1234567" in str(m.get("content")) for m in h.session.context.build_messages()), 3)
    assert tickets.created == 1  # durable: not cancelled, not duplicated
    await h.hang_up()
