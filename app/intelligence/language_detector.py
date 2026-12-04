"""Language selection for replies and TTS voice.

STT language identification is authoritative when present; script analysis of the text is the
fallback (and resolves code-switched utterances by the dominant script). A short hysteresis
prevents the voice flipping on a single English word inside an Arabic conversation.
"""

from __future__ import annotations


def script_language(text: str) -> str | None:
    arabic = sum(1 for ch in text if "؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if arabic == 0 and latin == 0:
        return None
    return "ar-EG" if arabic >= latin else "en-US"


class LanguageTracker:
    def __init__(self, default: str, switch_after: int = 2) -> None:
        self.current = default
        self._candidate: str | None = None
        self._streak = 0
        self._switch_after = switch_after

    def observe(self, text: str, stt_language: str | None) -> str:
        lang = stt_language or script_language(text)
        if lang is None:
            return self.current
        lang = "ar-EG" if lang.lower().startswith("ar") else "en-US"
        if lang == self.current:
            self._candidate, self._streak = None, 0
            return self.current
        if lang == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = lang, 1
        # A whole utterance in the other language with enough words switches immediately.
        if self._streak >= self._switch_after or len(text.split()) >= 4:
            self.current, self._candidate, self._streak = lang, None, 0
        return self.current

    @property
    def short(self) -> str:
        return "ar" if self.current.startswith("ar") else "en"
