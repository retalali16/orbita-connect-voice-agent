"""Latency SLO measurement (p50/p95/p99) under concurrent load.

What is measured: the real orchestration pipeline (ACS JSON protocol, VAD, endpointing, state
machine, LLM->chunker->TTS->playback streaming, barge-in) with *simulated* Azure service latency:

* STT partial results 150 ms after audio, finals 150 ms after segmentation silence
* LLM first token 300-700 ms (uniform), 20 ms/token
* TTS first chunk 60-150 ms, then faster than real time

So the numbers are "pipeline overhead + representative service latency", not live Azure
measurements. The live equivalents are exported by the same code to Application Insights and
``/admin/metrics`` in production.

Run: ``pytest -m performance -s`` (writes ``performance-report.json`` to the working directory
when ``PERF_REPORT`` is set).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time

import numpy as np
import pytest

from app.audio.vad import AdaptiveVad, VadConfig
from app.core.telemetry import Metric, metrics, percentile
from tests.conftest import wait_for
from tests.fixtures import audio_synth as synth

pytestmark = pytest.mark.performance

REPLY = "تمام يا فندم، فاهم طلبك. هراجع البيانات دلوقتي. وبعدين هقولك الخطوة الجاية."
LONG = REPLY * 3
CONCURRENT_CALLS = 12
TURNS_PER_CALL = 3


async def _loop_lag_monitor(samples: list[float], stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    while not stop.is_set():
        t0 = loop.time()
        await asyncio.sleep(0.01)
        samples.append((loop.time() - t0 - 0.01) * 1000.0)


async def _one_call(harness_factory, i: int) -> dict[str, int]:
    rng = random.Random(i)
    script = [f"سؤال رقم {t} من العميل {i}" for t in range(TURNS_PER_CALL)] + [f"استنى عندي سؤال تاني {i}"]
    responses = [REPLY] * (TURNS_PER_CALL - 1) + [LONG, "حاضر."]
    h = await harness_factory(
        script,
        responses,
        llm_first_token_s=rng.uniform(0.3, 0.7),
        tts_kwargs={"first_chunk_delay_s": rng.uniform(0.06, 0.15)},
    )
    await h.wait_listening(timeout=20)
    for t in range(TURNS_PER_CALL):
        await h.caller.say_and_wait(synth.speech(rng.uniform(0.8, 1.6), seed=i * 10 + t))
        await wait_for(lambda t=t: len(h.llm.prompts) == t + 1, 10)
        if t < TURNS_PER_CALL - 1:
            # While a response is speculative the agent is still LISTENING (audio held), so wait for
            # it to actually speak and finish before the caller's next turn.
            await h.wait_speaking(timeout=20)
            await h.wait_listening(timeout=20)
    await h.wait_speaking(min_frames=30, timeout=20)  # long answer playing -> barge in
    await h.caller.say_and_wait(synth.speech(1.2, seed=900 + i))
    await wait_for(lambda: len(h.llm.prompts) == TURNS_PER_CALL + 1, 10)
    await h.wait_listening(timeout=20)
    stats = {
        "barge_ins": len(h.session.interruptions.records),
        "overflow": h.session.inbound_overflow,
        "task_failures": h.session.supervisor.failures,
        **h.session.conversation.speculation,
    }
    await h.hang_up()
    stats["leftover_tasks"] = h.session.supervisor.active
    return stats


async def test_latency_slos_under_concurrent_load(harness_factory) -> None:
    lag: list[float] = []
    stop = asyncio.Event()
    monitor = asyncio.create_task(_loop_lag_monitor(lag, stop))
    started = time.perf_counter()
    results = await asyncio.gather(*(_one_call(harness_factory, i) for i in range(CONCURRENT_CALLS)))
    wall = time.perf_counter() - started
    stop.set()
    await monitor

    summary = metrics.summary()
    lag_sorted = sorted(lag)
    report = {
        "concurrent_calls": CONCURRENT_CALLS,
        "turns_per_call": TURNS_PER_CALL + 1,
        "wall_s": round(wall, 1),
        "event_loop_lag_ms": {
            "p50": round(percentile(lag_sorted, 50), 2),
            "p95": round(percentile(lag_sorted, 95), 2),
            "p99": round(percentile(lag_sorted, 99), 2),
            "max": round(lag_sorted[-1], 2),
        },
        "metrics_ms": summary,
        "per_call": results,
    }
    print("\n" + json.dumps(report, indent=2, ensure_ascii=False))
    if os.environ.get("PERF_REPORT"):
        with open(os.environ["PERF_REPORT"], "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

    assert all(r["barge_ins"] == 1 and r["overflow"] == 0 and r["task_failures"] == 0 for r in results)
    assert all(r["leftover_tasks"] == 0 for r in results)
    p95 = {name: v["p95"] for name, v in summary.items()}
    # Budgets attributable to our pipeline (service latency is simulated and bounded above).
    assert p95[Metric.VAD_SPEECH_ONSET.value] <= 80  # 3-frame onset + processing
    assert p95[Metric.BARGE_IN.value] <= 450  # 320 ms sustained-speech rule + stop
    assert p95[Metric.PLAYBACK_CANCEL.value] <= 50
    assert p95[Metric.TTS_FIRST_AUDIO.value] <= 250  # 150 ms simulated + scheduling
    assert p95[Metric.FIRST_AUDIBLE_RESPONSE.value] <= 1200  # 700 ms LLM + 150 ms TTS + pipeline
    assert report["event_loop_lag_ms"]["p99"] <= 40


def test_vad_cpu_cost_per_frame() -> None:
    """CPU budget: one call = 50 frames/s. Report how many calls one core sustains for VAD."""
    vad = AdaptiveVad(VadConfig())
    frames = synth.frames(synth.concat(*[synth.speech(1.0, seed=i) for i in range(5)], synth.fan_noise(5.0)))
    timings = []
    for f in frames * 4:
        t0 = time.perf_counter()
        vad.process(f)
        timings.append((time.perf_counter() - t0) * 1e6)
    p50, p99 = float(np.percentile(timings, 50)), float(np.percentile(timings, 99))
    calls_per_core = int(1e6 / (p50 * 50))
    print(f"\nVAD per-frame CPU: p50={p50:.0f}us p99={p99:.0f}us -> ~{calls_per_core} calls/core (VAD only)")
    assert p99 < 2000  # well under the 20 ms frame budget
