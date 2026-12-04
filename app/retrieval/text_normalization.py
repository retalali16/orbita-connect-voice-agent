"""Search-side text normalization for Arabic (Egyptian / MSA) and mixed Arabic-English text.

Used in exactly two places so indexing and querying stay consistent:

* :class:`~app.retrieval.indexing.KnowledgeIndexer` fills the ``content_ar`` search field with
  ``normalize_for_search(chunk)``; the original chunk is stored unchanged in ``content``
  (returned to the LLM, shown as evidence) - normalization never replaces the source text.
* :class:`~app.retrieval.retriever.KnowledgeRetriever` sends ``normalize_for_search(query)`` as
  the BM25 query text; the semantic ranker and the embedding receive the original wording with
  only harakat removed (:func:`strip_diacritics`).

Only orthographic variation that writers and speech recognizers produce interchangeably is
folded, so the meaning of a word cannot change:

* diacritics (harakat, shadda, sukun, superscript alef) and tatweel are removed;
* alef forms أ إ آ ٱ -> ا;
* alef maqsura ى -> ي (the two are used interchangeably at word end in Egyptian writing);
* Arabic-Indic and Extended Arabic-Indic digits -> ASCII digits;
* Unicode compatibility forms (e.g. Arabic presentation forms produced by PDF text
  extraction, full-width Latin) -> canonical letters (NFKC).

Deliberately *not* folded: taa marbuta ة/ه (e.g. "مدرسة" vs a pronoun suffix "ه" are different
words), hamza on waw/yaa (ؤ ئ), and any stemming - stemming is the job of the ``ar.microsoft``
analyzer on the index field. Latin text only goes through NFKC (case is handled by analyzers).
"""

from __future__ import annotations

import re
import unicodedata

# U+064B..U+0652 harakat/tanween/shadda/sukun, U+0670 superscript alef, U+0640 tatweel.
_DIACRITICS = re.compile(f"[{chr(0x064B)}-{chr(0x0652)}{chr(0x0670)}{chr(0x0640)}]")
_ALEF = re.compile(f"[{chr(0x0623)}{chr(0x0625)}{chr(0x0622)}{chr(0x0671)}]")  # أ إ آ ٱ
_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGITS.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})
_ARABIC_CHAR = re.compile(f"[{chr(0x0600)}-{chr(0x06FF)}]")
# Space, tab, no-break space, RLM, LRM, zero-width space (built from code points so the source
# contains no invisible characters).
_SPACES = re.compile("[" + "".join(map(chr, (0x20, 0x09, 0x00A0, 0x200F, 0x200E, 0x200B))) + "]+")


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_CHAR.search(text))


def strip_diacritics(text: str) -> str:
    """Remove harakat / tatweel only (NFKC first). Used for the embedding and semantic-ranker
    query: a fully vocalized question otherwise lands on unrelated passages (measured live: the
    vocalized "cancel the order after confirmation" query ranked a router policy first, while the
    same words without harakat ranked the order-cancellation policy first)."""
    if not text:
        return text
    text = unicodedata.normalize("NFKC", text)
    if contains_arabic(text):
        text = _DIACRITICS.sub("", text)
    return _SPACES.sub(" ", text).strip()


def normalize_for_search(text: str) -> str:
    """Fold orthographic variants; keeps punctuation, case and line structure."""
    if not text:
        return text
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DIGITS)
    if contains_arabic(text):
        text = _DIACRITICS.sub("", text)
        text = _ALEF.sub("ا", text)
        text = text.replace("ى", "ي")  # ى -> ي
    return _SPACES.sub(" ", text).strip()
