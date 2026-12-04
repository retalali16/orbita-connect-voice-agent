"""Sentence-aware chunking of streamed LLM text for low-latency TTS.

Rules (in order):

1. Emit at a sentence terminator (``. ! ? ؟ ؛`` or newline) followed by whitespace/end, unless
   the period belongs to a number ("3.5"), an abbreviation ("Mr.", "e.g.") or a dotted
   reference ("TCK-2024.11").
2. The *first* chunk of a response is emitted eagerly at a clause boundary (``, ، : ;``) once
   it has ``first_min_chars`` characters, so the caller hears audio sooner. Later chunks only
   split at clause boundaries when they grow beyond ``max_chars`` (long run-on sentences).
3. As a last resort a chunk longer than ``hard_max_chars`` is split at the last space.

Nothing is ever split inside a word or a number.
"""

from __future__ import annotations

import re

_TERMINATORS = ".!?؟؛\n"
_CLAUSE = ",،:;"
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "no", "vs", "etc", "e.g", "i.e", "approx", "dept", "ref"}
_TOKEN_BEFORE = re.compile(r"([\w.]+)$")


class SentenceChunker:
    def __init__(self, first_min_chars: int = 24, max_chars: int = 160, hard_max_chars: int = 260) -> None:
        self._buf = ""
        self._first_min = first_min_chars
        self._max = max_chars
        self._hard_max = hard_max_chars
        self._emitted = 0

    def _is_real_terminator(self, i: int) -> bool:
        ch = self._buf[i]
        if ch != ".":
            return True
        nxt = self._buf[i + 1] if i + 1 < len(self._buf) else ""
        if nxt.isdigit():
            return False  # decimal / version number
        match = _TOKEN_BEFORE.search(self._buf[:i])
        token = match.group(1).lower() if match else ""
        if token in _ABBREVIATIONS:
            return False
        return not (len(token) == 1 and token.isalpha() and nxt == "")  # "e." waiting for "g."

    def _find_cut(self, final: bool) -> int | None:
        """Index (exclusive) at which to cut the buffer, or None."""
        buf = self._buf
        for i, ch in enumerate(buf):
            if ch in _TERMINATORS:
                followed_by_space = i + 1 < len(buf) and buf[i + 1].isspace()
                at_end = i + 1 == len(buf)
                if (followed_by_space or (at_end and final) or ch == "\n") and self._is_real_terminator(i):
                    return i + 1
        limit = self._first_min if self._emitted == 0 else self._max
        if len(buf) >= limit:
            for i in range(len(buf) - 1, max(-1, limit // 2 - 1), -1):
                if buf[i] in _CLAUSE and i + 1 < len(buf) and buf[i + 1].isspace():
                    return i + 1
        if len(buf) >= self._hard_max:
            space = buf.rfind(" ", 0, self._hard_max)
            if space > 0:
                return space
        return None

    def push(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._find_cut(final=False)
            if cut is None:
                break
            chunk, self._buf = self._buf[:cut].strip(), self._buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
                self._emitted += 1
        return out

    def flush(self) -> list[str]:
        out: list[str] = []
        while self._buf.strip():
            cut = self._find_cut(final=True) or len(self._buf)
            chunk, self._buf = self._buf[:cut].strip(), self._buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
                self._emitted += 1
        self._buf = ""
        return out

    def reset(self) -> None:
        self._buf = ""
        self._emitted = 0
