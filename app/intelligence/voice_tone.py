"""Conservative per-call acoustic cues from voiced audio frames.

This is not an emotion classifier. It compares the caller's relative vocal level
with their own recent baseline and returns a cautious cue for conversation context.
Only short-lived frame-level measurements are kept in memory; audio is not stored.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median


@dataclass
class VoiceToneTracker:
    _frames: deque[tuple[int, float]] = field(default_factory=lambda: deque(maxlen=15_000))
    _baseline: deque[float] = field(default_factory=lambda: deque(maxlen=12))

    def observe_frame(self, at_ms: int, energy_db: float, voiced: bool) -> None:
        if voiced:
            self._frames.append((at_ms, energy_db))

    def describe_turn(self, start_ms: int, end_ms: int) -> str:
        levels = [level for at_ms, level in self._frames if start_ms <= at_ms <= end_ms]
        if len(levels) < 8:  # fewer than ~160 ms of voiced frames is too little to characterize
            return "voice tone unclear from this short utterance"

        level = median(levels)
        if len(self._baseline) < 2:
            self._baseline.append(level)
            return "voice level baseline being learned; do not infer emotion from it"

        baseline = median(self._baseline)
        difference = level - baseline
        if difference >= 6:
            cue = "voice is louder than this caller's recent baseline; possible emphasis or distress, uncertain"
        elif difference <= -6:
            cue = "voice is softer than this caller's recent baseline; possible low energy or speaking softly, uncertain"
        else:
            cue = "voice level is near this caller's recent baseline; tone alone does not establish mood"

        # Gradually adapt to normal changes in speaking level without letting one loud turn reset it.
        if abs(difference) < 10:
            self._baseline.append(level)
        return cue
