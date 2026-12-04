"""Digits from a number the caller SAID (account / phone numbers dictated in Egyptian Arabic or English).

Callers say the same number many ways, and leaving the arithmetic to the LLM is unreliable:

* digit by digit:          "تسعة صفر صفر صفر صفر صفر تمانية", "9 0 0 0 0 0 8", "nine zero ... eight"
* zeros counted:           "تسعة خمس أصفار تمانية", "9 خمسة اصفار 8", "تسعة صفرين"
* as a quantity:           "تسعة مليون وتمانية", "9 مليون و 8", "تسعمية ألف وخمسة"
* mixed with STT output:   "تسعى 00008", "9,000,008"

:func:`digits_from_speech` returns the digit string, or ``None`` when no number was said. A number
said as a quantity loses leading zeros (nobody says "zero million").
"""

from __future__ import annotations

import re

from app.intelligence.lexicon import normalize_text

_UNITS = {
    "صفر": 0, "زيرو": 0, "zero": 0, "oh": 0,
    "واحد": 1, "واحده": 1, "one": 1,
    "اتنين": 2, "اثنين": 2, "two": 2,
    "تلاته": 3, "ثلاثه": 3, "تلات": 3, "three": 3,
    "اربعه": 4, "اربع": 4, "four": 4,
    "خمسه": 5, "خمس": 5, "five": 5,
    "سته": 6, "ست": 6, "six": 6,
    "سبعه": 7, "سبع": 7, "seven": 7,
    "تمانيه": 8, "ثمانيه": 8, "تمن": 8, "تماني": 8, "eight": 8,
    "تسعه": 9, "تسع": 9, "تسعي": 9, "nine": 9,  # "تسعى": a live STT spelling
}  # fmt: skip
_TEENS = {
    "عشره": 10, "عشر": 10, "حداشر": 11, "اتناشر": 12, "تلتاشر": 13, "اربعتاشر": 14, "خمستاشر": 15,
    "ستاشر": 16, "سبعتاشر": 17, "تمنتاشر": 18, "تسعتاشر": 19, "ten": 10,
}  # fmt: skip
_TENS = {
    "عشرين": 20, "تلاتين": 30, "اربعين": 40, "خمسين": 50, "ستين": 60, "سبعين": 70, "تمانين": 80,
    "تسعين": 90,
}  # fmt: skip
_HUNDREDS = {
    "ميه": 100, "مية": 100, "مائه": 100, "ميتين": 200, "تلتميه": 300, "ربعميه": 400, "خمسميه": 500,
    "ستميه": 600, "سبعميه": 700, "تمنميه": 800, "تسعميه": 900,
}  # fmt: skip
_THOUSAND = {"الف": 1, "الاف": 1, "thousand": 1, "الفين": 2}
_MILLION = {"مليون": 1, "ملايين": 1, "million": 1, "مليونين": 2}
_ZEROS = {"اصفار", "تصفار", "صفار", "zeros", "zeroes"}  # "اربع تصفار": the Egyptian pronunciation
_TWO_ZEROS = {"صفرين"}

_SMALL = {**_UNITS, **_TEENS, **_TENS}
_MAGNITUDE = set(_HUNDREDS) | set(_THOUSAND) | set(_MILLION)
NUMBER_WORDS = frozenset(set(_SMALL) | _MAGNITUDE | _ZEROS | _TWO_ZEROS | {"و", "and"})


def _tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", text)  # "9,000,008"
    out: list[str] = []
    for tok in normalize_text(text).split():
        if tok not in NUMBER_WORDS and tok.startswith("و") and (tok[1:] in NUMBER_WORDS or tok[1:].isdigit()):
            out += ["و", tok[1:]]  # "وتمانية" -> "و" "تمانيه"; "و28" -> "و" "28"
        else:
            out.append(tok)
    return out


def is_number_token(token: str) -> bool:
    """One normalized word of a dictated number (also "وتمانيه" and digit strings)."""
    return (
        token.isdigit()
        or token in NUMBER_WORDS
        or (token[:1] == "و" and (token[1:] in NUMBER_WORDS or token[1:].isdigit()))
    )


def _value(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    return _SMALL.get(tok)


def _as_quantity(tokens: list[str]) -> str | None:
    total = current = 0
    seen = False
    for tok in tokens:
        if tok in ("و", "and"):
            continue
        if tok in _MILLION:
            total += (current or 1) * _MILLION[tok] * 1_000_000
            current, seen = 0, True
        elif tok in _THOUSAND:
            total += (current or 1) * _THOUSAND[tok] * 1000
            current, seen = 0, True
        elif tok in _HUNDREDS:
            current = current * 100 if 0 < current < 10 and _HUNDREDS[tok] == 100 else current + _HUNDREDS[tok]
            seen = True
        elif (v := _value(tok)) is not None:
            current += v
            seen = True
    return str(total + current) if seen else None


def _as_digits(tokens: list[str]) -> str | None:
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        after = tokens[i + 2] if i + 2 < len(tokens) else ""
        if nxt in _ZEROS:  # "خمس أصفار"
            if tok.isdigit() and len(tok) > 1:
                # Live 2026-11-09: "9 4 أصفار" came as "94 أصفار" - the LAST digit is the count.
                out.append(tok[:-1])
                tok = tok[-1]
            count = _value(tok)
            if count is not None and 0 < count < 10:
                out.append("0" * count)
                i += 2
                continue
        if tok.isdigit() and len(tok) >= 4 and (zeros := len(tok) - len(tok.rstrip("0"))) >= 3:
            # A round amount ("9,000,000" is how STT writes "تسعة مليون") followed by a smaller number
            # ("و 28", or "28" with the "و" lost): one quantity - 9000028, not 900000028.
            j = i + 2 if nxt in ("و", "and") else i + 1
            rest = tokens[j] if j < len(tokens) else ""
            rest_value = _value(rest)
            if rest_value is not None and 0 < rest_value < 10**zeros:
                out.append(str(int(tok) + rest_value))
                i = j + 1
                continue
        if tok in _UNITS and _UNITS[tok] > 0 and nxt in ("و", "and") and after in _TENS:
            out.append(str(_TENS[after] + _UNITS[tok]))  # "تمانية وعشرين" = 28 (unit said first)
            i += 3
            continue
        if (
            tok.isdigit()
            and len(tok) == 1
            and tok != "0"
            and nxt in ("و", "and")
            and after.isdigit()
            and len(after) == 2
        ):
            out.append(str(int(after) + int(tok)))  # "8 و 20" = 28
            i += 3
            continue
        if tok in _TWO_ZEROS:
            out.append("00")
        elif tok.isdigit():
            out.append(tok)
        elif tok in _UNITS:
            out.append(str(_UNITS[tok]))
        elif tok in _TEENS or tok in _TENS:
            out.append(str(_SMALL[tok]))
        i += 1
    return "".join(out) or None


def digits_from_speech(text: str) -> str | None:
    """The number the caller said, as digits ("تسعة مليون وتمانية" -> "9000008")."""
    tokens = [t for t in _tokens(text) if is_number_token(t)]
    if not tokens:
        return None
    if any(t in _MAGNITUDE for t in tokens):
        return _as_quantity(tokens)
    return _as_digits(tokens)
