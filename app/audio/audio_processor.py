"""Frame-level audio processing for PCM16 mono telephony audio.

Responsibilities:

* Re-frame arbitrary-size PCM payloads into fixed frames (ACS sends 20 ms frames, but outbound
  TTS audio and some transports deliver other sizes).
* Gap handling: ACS timestamps let us detect dropped packets; gaps are filled with silence so
  VAD/endpointing timing (which runs on the audio timeline) stays correct.
* Spectral feature extraction used by the VAD: speech-band energy, per-band power and spectral
  flatness. The DC/mains-hum region (< 150 Hz) is excluded from the analysis band, which acts
  as the high-pass stage of the noise-processing layer without an IIR filter in Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]

_EPS = 1e-10


class Reframer:
    """Accumulates PCM bytes and yields exact ``frame_bytes`` frames without extra copies."""

    def __init__(self, frame_bytes: int) -> None:
        self._frame_bytes = frame_bytes
        self._buf = bytearray()

    def push(self, pcm: bytes) -> list[bytes]:
        if not self._buf and len(pcm) == self._frame_bytes:
            return [pcm]  # fast path: ACS already sends exact frames
        self._buf.extend(pcm)
        n = len(self._buf) // self._frame_bytes
        if n == 0:
            return []
        cut = n * self._frame_bytes
        frames = [bytes(self._buf[i : i + self._frame_bytes]) for i in range(0, cut, self._frame_bytes)]
        del self._buf[:cut]
        return frames

    def flush(self, pad: bool = True) -> bytes | None:
        if not self._buf:
            return None
        data = bytes(self._buf)
        self._buf.clear()
        if pad and len(data) < self._frame_bytes:
            data += b"\x00" * (self._frame_bytes - len(data))
        return data

    def clear(self) -> None:
        self._buf.clear()


class GapDetector:
    """Detects missing frames from ACS timestamps; returns the number of silent frames to insert."""

    def __init__(self, frame_ms: int, max_fill_frames: int = 50) -> None:
        self._frame_ms = frame_ms
        self._max_fill = max_fill_frames
        self._last: datetime | None = None

    def missing_frames(self, ts: datetime | None) -> int:
        if ts is None:
            return 0
        last, self._last = self._last, ts
        if last is None:
            return 0
        delta_ms = (ts - last).total_seconds() * 1000.0
        missing = round(delta_ms / self._frame_ms) - 1
        # Negative/zero: duplicate or re-ordered timestamp; ignore. Cap huge gaps (clock jumps).
        return max(0, min(missing, self._max_fill))


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    band_power: FloatArray  # power per analysis band (len = n_bands)
    energy_db: float  # speech-band energy, dBFS
    harmonicity: float  # normalised autocorrelation peak at pitch lags, 0 (noise) .. 1 (periodic)
    peak: float  # absolute peak amplitude 0..1 (clipping / silence detection)


class FeatureExtractor:
    """Computes VAD features for one frame.

    The analysis window spans the previous and current frame (40 ms at 20 ms framing) so that
    a full pitch period of low voices (down to 70 Hz) fits at least twice, which the
    autocorrelation-based harmonicity measure needs.
    """

    def __init__(
        self,
        sample_rate: int,
        frame_samples: int,
        low_hz: float = 150.0,
        high_hz: float = 3800.0,
        n_bands: int = 16,
        min_f0: float = 70.0,
        max_f0: float = 400.0,
    ) -> None:
        self._frame_samples = frame_samples
        self._win_len = 2 * frame_samples
        self._n_fft = 1 << (2 * self._win_len - 1).bit_length()  # zero-pad: linear autocorrelation
        self._window = np.hanning(self._win_len).astype(np.float32)
        freqs = np.fft.rfftfreq(self._n_fft, d=1.0 / sample_rate)
        self._band_mask = (freqs >= low_hz) & (freqs <= high_hz)
        idx = np.nonzero(self._band_mask)[0]
        self._band_edges = np.array_split(idx, n_bands)
        # Normalisation so a full-scale sine reads ~0 dBFS in band energy.
        self._norm = float(np.sum(self._window) ** 2) / 2.0
        # Autocorrelation of the window itself (Boersma 1993) to undo window-induced decay.
        w_spec = np.fft.rfft(self._window, n=self._n_fft)
        w_ac = np.fft.irfft(np.abs(w_spec) ** 2, n=self._n_fft)
        self._window_ac = (w_ac / w_ac[0]).astype(np.float32)
        self._min_lag = int(sample_rate / max_f0)
        self._max_lag = min(int(sample_rate / min_f0), self._win_len // 2)
        self._prev = np.zeros(frame_samples, dtype=np.float32)

    @property
    def n_bands(self) -> int:
        return len(self._band_edges)

    def extract(self, pcm: bytes) -> FrameFeatures:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if samples.shape[0] != self._frame_samples:
            padded = np.zeros(self._frame_samples, dtype=np.float32)
            n = min(samples.shape[0], self._frame_samples)
            padded[:n] = samples[:n]
            samples = padded
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        window = np.concatenate((self._prev, samples))
        self._prev = samples
        window = window - float(np.mean(window))  # DC removal
        spectrum = np.fft.rfft(window * self._window, n=self._n_fft)
        power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32) / self._norm
        band_only = np.where(self._band_mask, power, 0.0)
        energy = float(np.sum(band_only))
        energy_db = 10.0 * np.log10(energy + _EPS)
        band_power = np.array([float(np.sum(power[e])) for e in self._band_edges], dtype=np.float32)
        harmonicity = 0.0
        if energy > _EPS * 100:
            ac = np.fft.irfft(band_only, n=self._n_fft)
            if ac[0] > 0:
                lags = slice(self._min_lag, self._max_lag)
                normalized = (ac[lags] / ac[0]) / np.maximum(self._window_ac[lags], 1e-3)
                harmonicity = float(np.clip(np.max(normalized), 0.0, 1.0))
        return FrameFeatures(band_power=band_power, energy_db=float(energy_db), harmonicity=harmonicity, peak=peak)


def pcm16_silence(n_bytes: int) -> bytes:
    return b"\x00" * n_bytes
