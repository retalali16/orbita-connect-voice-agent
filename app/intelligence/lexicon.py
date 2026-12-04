"""Shared Arabic (MSA + Egyptian) and English lexicons for turn-taking and intent signals.

Kept in one module so endpointing (audio layer) and intent detection (intelligence layer) agree
on what counts as a backchannel, a confirmation or a sentence that is still going.
"""

from __future__ import annotations

import re
import unicodedata

_ARABIC_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # harakat + tatweel
_PUNCT = re.compile(r"[^\w\s؀-ۿ]|[،؛؟٪٫٬۔]", re.UNICODE)  # Arabic punctuation sits inside ؀-ۿ


def normalize_text(text: str) -> str:
    """Lowercase, strip diacritics/tatweel, unify alef/yaa/taa-marbuta variants, drop punctuation."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_set(words: set[str]) -> frozenset[str]:
    return frozenset(normalize_text(w) for w in words)


# Short listener feedback that should NOT interrupt the agent while it is speaking.
BACKCHANNELS = norm_set(
    {
        "آه",
        "اه",
        "أه",
        "ايوه",
        "أيوه",
        "ايوا",
        "أيوة",
        "اها",
        "أها",
        "امم",
        "ممم",
        "مم",
        "هممم",
        "تمام",
        "ماشي",
        "طيب",
        "اوكي",
        "أوكي",
        "حاضر",
        "صح",
        "مظبوط",
        "فاهم",
        "فاهمه",
        "فاهمة",
        "فهمت",
        "فهمتك",
        "معاك",
        "معاكي",
        "حلو",
        "كويس",
        "اوك",
        "نعم",
        "اكيد",
        "أكيد",
        "يب",
        "uh huh",
        "uh-huh",
        "mhm",
        "mm",
        "mmm",
        "hmm",
        "yeah",
        "yes",
        "yep",
        "ok",
        "okay",
        "right",
        "sure",
        "i see",
        "got it",
        "alright",
        "aha",
        # Callers often say "hello?" over the greeting; it should not cut the greeting off.
        "الو",
        "ألو",
        "hello",
        "hi",
    }
)

AFFIRMATIONS = norm_set(
    {
        "ايوه",
        "أيوه",
        "اه",
        "آه",
        "نعم",
        "تمام",
        "ماشي",
        "اكيد",
        "أكيد",
        "موافق",
        "صح",
        "طبعا",
        "يب",
        "yes",
        "yeah",
        "yep",
        "sure",
        "correct",
        "right",
        "ok",
        "okay",
        "please do",
        "go ahead",
    }
)

NEGATIONS = norm_set(
    {
        "لا",
        "لأ",
        "لاء",
        "مش كده",
        "مش ده",
        "غلط",
        "لا مش",
        "no",
        "nope",
        "not really",
        "wrong",
        "that's not it",
    }
)

# A turn ending in one of these words is very likely unfinished ("I want to cancel because ...").
CONTINUATION_WORDS = norm_set(
    {
        "و",
        "او",
        "أو",
        "بس",
        "لكن",
        "عشان",
        "علشان",
        "لان",
        "لأن",
        "يعني",
        "اللي",
        "ان",
        "إن",
        "أن",
        "في",
        "على",
        "من",
        "مع",
        "الى",
        "إلى",
        "لما",
        "لو",
        "بعدين",
        "كمان",
        "حتى",
        "ف",
        "فا",
        "طب",
        "اصل",
        "أصل",
        "هو",
        "هي",
        "ده",
        "دي",
        "انا",
        "أنا",
        "رقم",
        "اسمي",
        # desire / need / modal verbs: "أنا عايز ..." ("I want ...") is unfinished
        "عايز",
        "عاوز",
        "عايزه",
        "عاوزه",
        "محتاج",
        "محتاجه",
        "حابب",
        "نفسي",
        "لازم",
        "اريد",
        "أريد",
        "بدي",
        "want",
        "need",
        "wanna",
        "gonna",
        "about",
        "trying",
        "and",
        "or",
        "but",
        "because",
        "so",
        "then",
        "the",
        "a",
        "an",
        "to",
        "of",
        "with",
        "for",
        "in",
        "on",
        "at",
        "my",
        "is",
        "was",
        "if",
        "when",
        "that",
        "which",
        "um",
        "uh",
        "er",
        "like",
        "number",
    }
)

FILLERS = norm_set({"امم", "ممم", "اه", "يعني", "um", "uh", "er", "erm", "hmm"})


def words(text: str) -> list[str]:
    return normalize_text(text).split()


def is_backchannel(text: str) -> bool:
    norm = normalize_text(text)
    if not norm:
        return False
    if norm in BACKCHANNELS:
        return True
    tokens = norm.split()
    return len(tokens) <= 3 and all(t in BACKCHANNELS or t in FILLERS for t in tokens)


def may_be_backchannel(text: str, partial: bool) -> bool:
    """``is_backchannel``, and for a still-growing partial also "تما" / "اوك": the last token may be
    the start of a backchannel word, so it must not count as a real interruption yet."""
    if is_backchannel(text):
        return True
    if not partial:
        return False
    tokens = normalize_text(text).split()
    if not tokens or len(tokens) > 3:
        return False
    *done, last = tokens
    return all(t in BACKCHANNELS or t in FILLERS for t in done) and any(
        b.startswith(last) for b in BACKCHANNELS if " " not in b
    )


def same_utterance(a: str, b: str, min_ratio: float = 0.9) -> bool:
    """Do two transcripts of the same speech mean the same request? True for identical normalized
    text, or near-identical text (STT final vs partial: a letter, a merged word) with exactly the
    same digits - numbers must never be "close enough"."""
    from difflib import SequenceMatcher

    na, nb = normalize_text(a), normalize_text(b)
    if na == nb:
        return True
    if not na or not nb or re.sub(r"\D", "", na) != re.sub(r"\D", "", nb):
        return False
    return SequenceMatcher(None, na, nb).ratio() >= min_ratio


def ends_with_continuation(text: str) -> bool:
    tokens = words(text)
    return bool(tokens) and tokens[-1] in CONTINUATION_WORDS


def is_affirmation(text: str) -> bool:
    norm = normalize_text(text)
    return norm in AFFIRMATIONS or (
        len(norm.split()) <= 3
        and any(t in AFFIRMATIONS for t in norm.split())
        and not any(t in NEGATIONS for t in norm.split())
    )


def is_negation(text: str) -> bool:
    norm = normalize_text(text)
    if norm in NEGATIONS:
        return True
    tokens = norm.split()
    return bool(tokens) and tokens[0] in NEGATIONS


_NUMBER_REQUEST = re.compile(r"رقم|ارقام|number|digits")


def is_digit_fragment(text: str) -> bool:
    """Only digits / number words ("تسعة"، "0"، "95. أصفار، ثمانية"، "تسعة مليون") - part of a number
    being dictated."""
    from app.intelligence.spoken_numbers import is_number_token  # imports this module

    tokens = words(text)
    return bool(tokens) and any(t not in ("و", "and") for t in tokens) and all(is_number_token(t) for t in tokens)


def asks_for_number(text: str) -> bool:
    """The agent asked the caller for an account / phone number (or to finish one)."""
    return bool(_NUMBER_REQUEST.search(normalize_text(text)))
