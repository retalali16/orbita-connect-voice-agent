"""Text adjustments applied just before TTS (the transcript and history keep the original text).

Long digit strings (account, phone and ticket numbers) are spelled digit by digit: voice models read
"9000008" as a garbled amount (live 2026-11-09, ElevenLabs), and a caller checking a read-back
needs every digit anyway. Amounts and dates ("50 جنيه", "يوم 16", "2026", "1,500") are left as they
are.
"""

from __future__ import annotations

import re

_AR = ("صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة")
_EN = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")

# 5+ digits, or 4 digits with a leading zero ("0006"): identifiers, not quantities. Digits glued to
# a comma/dot on either side are part of an amount ("1,500" / "12.5") and stay.
_IDENTIFIER = re.compile(r"(?<![\d,.])(?:\d{5,}|0\d{3})(?![\d,]|\.\d)")


_REDACTED = re.compile(r"\[REDACTED_[A-Z_]+\]")


def speakable(text: str, language: str) -> str:
    english = language.lower().startswith("en")
    names = _EN if english else _AR
    # Live 2026-11-09: a read-back the output guard had redacted was SPOKEN as "redacted account number".
    text = _REDACTED.sub("that number" if english else "الرقم ده", text)

    def spell(match: re.Match[str]) -> str:
        return " " + " ".join(names[int(d)] for d in match.group(0)) + " "

    spoken = re.sub(r"[ \t]{2,}", " ", _IDENTIFIER.sub(spell, text))
    return re.sub(r" ([،,.؟?!])", r"\1", spoken).strip()
