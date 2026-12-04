"""Adaptive streaming voice activity detection.

Per 20 ms frame the detector estimates a speech probability from:

* **Band SNR** – speech-band energy relative to a per-band noise floor that adapts continuously
  (fast while the frame looks like noise, very slowly while it looks like speech).
* **Spectral flatness** – voiced speech is harmonic (low flatness); fans, hiss and traffic are
  broadband (high flatness).
* **Band coverage** – fraction of bands clearly above their noise floor. Narrowband tones (a hum
  that slipped past the analysis band) light up only one or two bands.
* **Absolute level** – frames below ``absolute_floor_dbfs`` are never speech.

A stationarity guard handles noise that starts abruptly (an air conditioner switching on): if a
"speech" segment shows almost no energy modulation for over a second, the floor is pulled up
quickly, because human speech is syllabically modulated (~4-8 Hz energy fluctuations).

Hysteresis converts per-frame probabilities into SPEECH_START / SPEECH_END events.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from app.audio.audio_processor import FeatureExtractor, FloatArray

_EPS = 1e-10


class VadEvent(StrEnum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(frozen=True, slots=True)
class VadResult:
    probability: float
    is_speech: bool  # hysteresis-smoothed state after this frame (includes hangover frames)
    event: VadEvent | None
    energy_db: float
    snr_db: float
    # For SPEECH_START: offset (frames) back to the first frame of the onset run.
    # For SPEECH_END: offset back to the first silent frame (true end of speech).
    event_offset_frames: int = 0
    voiced: bool = False  # this frame alone is above threshold (no hysteresis/hangover)


@dataclass
class VadConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    threshold: float = 0.6
    onset_frames: int = 3
    offset_frames: int = 8
    min_snr_db: float = 9.0
    absolute_floor_dbfs: float = -55.0
    initial_noise_dbfs: float = -65.0


class AdaptiveVad:
    def __init__(self, config: VadConfig) -> None:
        self.cfg = config
        frame_samples = config.sample_rate * config.frame_ms // 1000
        self._features = FeatureExtractor(config.sample_rate, frame_samples)
        n = self._features.n_bands
        init_power = 10 ** (config.initial_noise_dbfs / 10.0) / n
        self._noise: FloatArray = np.full(n, init_power, dtype=np.float32)
        self._speech = False
        self._run_speech = 0
        self._run_silence = 0
        self._recent_db: deque[float] = deque(maxlen=60)  # 1.2 s of energy history
        self._frames_seen = 0
        self.threshold_boost = 0.0  # raised while the agent is speaking (echo / barge-in guard)

    @property
    def is_speech(self) -> bool:
        return self._speech

    def reset_state(self) -> None:
        """Reset hysteresis (not the noise model) – used after a turn is consumed."""
        self._speech = False
        self._run_speech = 0
        self._run_silence = 0

    def _probability(self, band: FloatArray, energy_db: float, harmonicity: float) -> tuple[float, float]:
        noise_total = float(np.sum(self._noise)) + _EPS
        snr_db = 10.0 * math.log10((float(np.sum(band)) + _EPS) / noise_total)
        if energy_db < self.cfg.absolute_floor_dbfs:
            return 0.0, snr_db
        coverage = float(np.mean(band > self._noise * 4.0))  # bands > +6 dB over floor
        p_snr = 1.0 / (1.0 + math.exp(-(snr_db - self.cfg.min_snr_db) / 2.5))
        # Voiced speech: harmonicity typically > 0.6; broadband noise < 0.3.
        p_voiced = 1.0 / (1.0 + math.exp(-(harmonicity - 0.45) / 0.07))
        p_cov = min(1.0, coverage / 0.35)
        return p_snr * (0.15 + 0.85 * p_voiced) * (0.4 + 0.6 * p_cov), snr_db

    def _update_noise(self, band: FloatArray, probability: float) -> None:
        # Adapt quickly while the frame looks like noise (faster during the first 0.5 s). Never
        # raise the floor during speech-like frames: even a slow rise (e.g. 0.2 %/frame) absorbs
        # ~20 % of the speech power within 2.5 s of continuous talking and cuts the caller off
        # mid-sentence. Steady noise that slips through is handled by the stationarity guard.
        noise_alpha = 0.15 if self._frames_seen < 25 else 0.05
        alpha = noise_alpha if probability < 0.3 else 0.0
        # Minimum tracking: drop to quieter levels immediately-ish.
        lower = band < self._noise
        self._noise = np.where(lower, 0.7 * self._noise + 0.3 * band, (1 - alpha) * self._noise + alpha * band)
        self._noise = self._noise.astype(np.float32)

    def _stationary(self) -> bool:
        if len(self._recent_db) < self._recent_db.maxlen:  # type: ignore[operator]
            return False
        return float(np.std(np.asarray(self._recent_db))) < 1.2

    def process(self, pcm: bytes) -> VadResult:
        feats = self._features.extract(pcm)
        self._frames_seen += 1
        prob, snr_db = self._probability(feats.band_power, feats.energy_db, feats.harmonicity)
        self._recent_db.append(feats.energy_db)

        if self._speech and self._stationary():
            # Constant-energy "speech" for > 1.2 s is almost certainly steady noise.
            self._noise = (0.8 * self._noise + 0.2 * feats.band_power).astype(np.float32)
            prob *= 0.3
        self._update_noise(feats.band_power, prob)

        threshold = min(0.95, self.cfg.threshold + self.threshold_boost)
        event: VadEvent | None = None
        offset = 0
        if prob >= threshold:
            self._run_speech += 1
            self._run_silence = 0
            if not self._speech and self._run_speech >= self.cfg.onset_frames:
                self._speech = True
                event = VadEvent.SPEECH_START
                offset = self._run_speech - 1
        else:
            # Hysteresis: a frame only counts as silence if clearly below threshold.
            if prob < threshold - 0.15 or not self._speech:
                self._run_silence += 1
                self._run_speech = 0
            if self._speech and self._run_silence >= self.cfg.offset_frames:
                self._speech = False
                event = VadEvent.SPEECH_END
                offset = self._run_silence
        return VadResult(
            probability=prob,
            is_speech=self._speech,
            event=event,
            energy_db=feats.energy_db,
            snr_db=snr_db,
            event_offset_frames=offset,
            voiced=prob >= threshold,
        )
