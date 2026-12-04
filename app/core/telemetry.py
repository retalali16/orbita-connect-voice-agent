"""Latency metrics (OpenTelemetry histograms + local percentile windows) and tracing setup.

Every real-time SLO in docs/pipeline.md is recorded through :data:`metrics`:

    metrics.observe(Metric.FIRST_AUDIO, 412.0)

Values go to an OpenTelemetry histogram (exported to Application Insights when configured)
and to a bounded in-process window that backs ``/admin/metrics`` and the performance tests.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from enum import StrEnum

from opentelemetry import metrics as otel_metrics

logger = logging.getLogger(__name__)


class Metric(StrEnum):
    VAD_SPEECH_ONSET = "vad_speech_onset_ms"  # audio frame received -> speech start declared
    END_OF_TURN = "end_of_turn_ms"  # last voiced frame -> end-of-turn declared
    STT_PARTIAL = "stt_partial_latency_ms"  # speech start -> first partial
    STT_FINAL = "stt_final_latency_ms"  # end of speech -> final result
    LLM_FIRST_TOKEN = "llm_first_token_ms"
    TTS_FIRST_AUDIO = "tts_first_audio_ms"  # first sentence ready -> first PCM chunk
    FIRST_AUDIBLE_RESPONSE = "first_audible_response_ms"  # end of turn -> first audio frame sent
    LLM_TOKEN_TO_AUDIO = "llm_first_token_to_audio_ms"
    BARGE_IN = "barge_in_ms"  # interrupting speech onset -> StopAudio sent
    PLAYBACK_CANCEL = "playback_cancel_ms"  # barge-in trigger -> playback queue drained
    TOOL_EXECUTION = "tool_execution_ms"
    POST_CALL = "post_call_processing_ms"


def percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile on an already sorted list."""
    if not sorted_values:
        return math.nan
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_values)))
    return sorted_values[min(rank, len(sorted_values)) - 1]


class LatencyMetrics:
    def __init__(self, window: int = 5000) -> None:
        self._window = window
        self._samples: dict[str, deque[float]] = {}
        meter = otel_metrics.get_meter("call_center_agent")
        self._histograms = {m.value: meter.create_histogram(m.value, unit="ms") for m in Metric}

    def observe(self, metric: Metric, value_ms: float, **attributes: str) -> None:
        if value_ms < 0 or math.isnan(value_ms):
            logger.debug("dropping invalid latency sample", extra={"metric": metric.value, "value": value_ms})
            return
        self._samples.setdefault(metric.value, deque(maxlen=self._window)).append(value_ms)
        self._histograms[metric.value].record(value_ms, attributes=attributes or None)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, samples in self._samples.items():
            values = sorted(samples)
            out[name] = {
                "count": float(len(values)),
                "p50": round(percentile(values, 50), 2),
                "p95": round(percentile(values, 95), 2),
                "p99": round(percentile(values, 99), 2),
                "max": round(values[-1], 2),
            }
        return out

    def reset(self) -> None:
        self._samples.clear()


metrics = LatencyMetrics()


def configure_telemetry(connection_string: str | None, service_name: str) -> bool:
    """Enable Azure Monitor export. Returns True when an exporter was configured."""
    if not connection_string:
        logger.info("application insights not configured; metrics kept in-process only")
        return False
    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor(connection_string=connection_string, logger_name="app")
    logger.info("azure monitor telemetry enabled", extra={"service": service_name})
    return True
