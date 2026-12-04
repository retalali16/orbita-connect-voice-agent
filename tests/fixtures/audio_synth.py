"""Deterministic synthetic telephony audio for VAD / endpointing / pipeline tests.

``speech`` produces a voiced, harmonic signal with formant shaping and 4-5 Hz syllabic
modulation, which is what distinguishes speech from stationary noise for the VAD. It is not
intelligible speech; tests that need text pair it with a scripted fake STT.
"""

from __future__ import annotations

import numpy as np

SR = 16000
FRAME_MS = 20
FRAME_SAMPLES = SR * FRAME_MS // 1000


def _to_pcm(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def _db_to_amp(dbfs: float) -> float:
    return float(10 ** (dbfs / 20.0))


def speech(duration_s: float, level_dbfs: float = -22.0, f0: float = 160.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SR * duration_s)
    t = np.arange(n) / SR
    f0_track = f0 * (1 + 0.08 * np.sin(2 * np.pi * 3.1 * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(f0_track) / SR
    sig = np.zeros(n)
    formants = [(600, 120), (1400, 180), (2600, 250)]
    for k in range(1, 22):
        freq = f0 * k
        if freq > 3800:
            break
        gain = sum(np.exp(-((freq - fc) ** 2) / (2 * bw**2)) for fc, bw in formants) + 0.05
        sig += gain * np.sin(k * phase)
    syll_rate = rng.uniform(4.0, 5.5)
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * syll_rate * t) ** 2
    attack = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (duration_s - t) / 0.03)
    sig = sig * envelope * attack
    sig = sig / (np.sqrt(np.mean(sig**2)) + 1e-9) * _db_to_amp(level_dbfs)
    return sig


def silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(SR * duration_s))


def white_noise(duration_s: float, level_dbfs: float = -45.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, _db_to_amp(level_dbfs), int(SR * duration_s))


def fan_noise(duration_s: float, level_dbfs: float = -38.0, seed: int = 9) -> np.ndarray:
    """Brown-ish broadband noise, the spectral shape of HVAC / fans."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, int(SR * duration_s))
    b = np.cumsum(w)
    b = b - np.convolve(b, np.ones(400) / 400, mode="same")  # remove drift
    b = b / (np.sqrt(np.mean(b**2)) + 1e-9) * _db_to_amp(level_dbfs)
    return b


def hum(duration_s: float, level_dbfs: float = -30.0, mains_hz: float = 50.0) -> np.ndarray:
    t = np.arange(int(SR * duration_s)) / SR
    x = sum((1.0 / k) * np.sin(2 * np.pi * mains_hz * k * t) for k in (1, 2, 3))
    return x / (np.sqrt(np.mean(x**2)) + 1e-9) * _db_to_amp(level_dbfs)


def click(level_dbfs: float = -10.0) -> np.ndarray:
    """A 40 ms broadband transient (cough / handset knock)."""
    rng = np.random.default_rng(3)
    n = int(SR * 0.04)
    return rng.normal(0, _db_to_amp(level_dbfs), n) * np.hanning(n)


def mix(*signals: np.ndarray) -> np.ndarray:
    n = max(len(s) for s in signals)
    out = np.zeros(n)
    for s in signals:
        out[: len(s)] += s
    return out


def concat(*signals: np.ndarray) -> np.ndarray:
    return np.concatenate(signals)


def frames(signal: np.ndarray) -> list[bytes]:
    pcm = _to_pcm(signal)
    step = FRAME_SAMPLES * 2
    pad = (-len(pcm)) % step
    pcm += b"\x00" * pad
    return [pcm[i : i + step] for i in range(0, len(pcm), step)]
