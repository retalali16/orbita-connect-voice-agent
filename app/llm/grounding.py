"""Deterministic policy grounding: detect policy questions, hold retrieved evidence, and block
unsupported policy claims before they reach TTS.

The system prompt asks the model to answer policy questions only from ``search_kb`` passages;
this module makes that a backend guarantee rather than a request:

1. :func:`is_policy_question` - high-recall lexicon (Egyptian Arabic, MSA, English, mixed) for
   policies, prices, fees, refunds, returns, cancellations, warranties, eligibility, delivery
   terms and procedures. The orchestrator runs ``search_kb`` *before* the first LLM round for
   such questions, so retrieval always happens and its result is in the prompt.
2. :class:`GroundingGuard` - per call: the evidence returned by confident retrievals (passage
   text, numbers, policy identifiers, sources) plus numbers that are grounded elsewhere (tool
   results, ticket data, what the caller said).
3. :meth:`GroundingGuard.check` - runs on every LLM sentence inside ``OutputValidator.check``,
   i.e. on the response-to-TTS path. A sentence that makes a *policy claim* (policy vocabulary
   plus a number or a permission/obligation statement) is blocked when

   * there is no policy evidence in this call at all (the model answered from general
     knowledge) - unless it is a plain "I can't confirm" statement without figures;
   * it states a number (days, amounts, percentages, counts) that appears neither in the
     evidence nor in other grounded sources;
   * it cites a policy identifier that no retrieved passage contains.

Limitation (documented in the verification report): a claim without numbers or identifiers,
e.g. "opened items can be returned", is allowed whenever confident evidence exists; checking
that such a paraphrase is entailed by the passage would need an NLI model on the live path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.intelligence import lexicon
from app.retrieval.indexing import DEFAULT_POLICY_ID
from app.retrieval.text_normalization import normalize_for_search

# lexicon.normalize_text keeps Arabic punctuation (inside its preserved U+0600-U+06FF range), so
# "refund،" or "الإجراءات؟" would not match whole words: strip it first.
_AR_PUNCT = re.compile("[" + "".join(map(chr, (0x060C, 0x061B, 0x061F, 0x06D4))) + "]")


def _norm(text: str) -> str:
    return lexicon.normalize_text(_AR_PUNCT.sub(" ", text))


def _n(words: set[str]) -> frozenset[str]:
    return frozenset(_norm(w) for w in words)


# Single-word policy vocabulary, matched on normalized tokens (Arabic clitics stripped).
_POLICY_TERMS = _n(
    {
        # English
        "policy",
        "policies",
        "refund",
        "refunds",
        "refunded",
        "refundable",
        "reimburse",
        "reimbursement",
        "return",
        "returns",
        "returned",
        "returning",
        "exchange",
        "exchanges",
        "cancel",
        "cancellation",
        "cancelling",
        "canceling",
        "cancelled",
        "canceled",
        "fee",
        "fees",
        "price",
        "prices",
        "pricing",
        "cost",
        "costs",
        "warranty",
        "warranties",
        "guarantee",
        "shipping",
        "delivery",
        "deliveries",
        "eligible",
        "eligibility",
        "compensation",
        "penalty",
        "subscription",
        "renewal",
        "renew",
        "discount",
        "discounts",
        "interest",
        "voucher",
        "restocking",
        "installation",
        "appointment",
        "reschedule",
        "rescheduling",
        "deposit",
        "installment",
        "installments",
        "terms",
        "conditions",
        "procedure",
        "procedures",
        "chargeback",
        "surcharge",
        # Arabic / Egyptian Arabic
        "سياسة",
        "سياسات",
        "شروط",
        "الشروط",
        "احكام",
        "استرجاع",
        "استرداد",
        "ترجيع",
        "مرتجع",
        "ارجاع",
        "ارجع",
        "ارجّع",
        "رجوع",
        "استبدال",
        "تبديل",
        "ابدل",
        "الغاء",
        "الغي",
        "الغى",
        "كنسل",
        "اكنسل",
        "رسوم",
        "رسم",
        "مصاريف",
        "مصروفات",
        "سعر",
        "اسعار",
        "تكلفة",
        "بكام",
        "ضمان",
        "الضمان",
        "شحن",
        "توصيل",
        "تعويض",
        "غرامة",
        "اشتراك",
        "تجديد",
        "قسيمة",
        "كوبون",
        "قسط",
        "تقسيط",
        "تركيب",
        "ميعاد",
        "موعد",
        "اجراءات",
        "خطوات",
        "يحق",
        "مستحق",
        "استحقاق",
        "فلوسي",
        "الفلوس",
        "فلوس",
        "المبلغ",
        "مبلغ",
        # money amounts and paying: "يعني هتدفع 450 جنيه" has no other policy word, and an
        # amount the model computed itself must still be checked against the evidence.
        "جنيه",
        "جنية",
        "جنيهات",
        "egp",
        "pound",
        "pounds",
        "pay",
        "paying",
        "payment",
        "دفع",
        "تدفع",
        "تدفعي",
        "هتدفع",
        "هتدفعي",
        "هدفع",
        "ادفع",
        "يدفع",
        "بتدفع",
        "مدفوع",
        # discounts and interest ("اتخصم" = "was charged" is a different token and does not match)
        "خصم",
        "خصومات",
        "تخفيض",
        "تخفيضات",
        "فوايد",
        "فوائد",
        "فايدة",
        "فائدة",
    }
)


def _phrases(phrases: list[str]) -> re.Pattern[str]:
    """Regex matching any phrase as whole words of *normalized* text (normalize_text strips
    punctuation, so "can't" is matched as "can t")."""
    alts = sorted({re.escape(_norm(p)) for p in phrases if _norm(p)}, key=len)
    return re.compile(r"(?<!\S)(?:" + "|".join(reversed(alts)) + r")(?!\S)")


_POLICY_PHRASES = _phrases(
    [
        "business day",
        "business days",
        "working day",
        "working days",
        "money back",
        "late fee",
        "service fee",
        "delivery fee",
        "how long",
        "how much",
        "am i eligible",
        "is it free",
        "what are the terms",
        "what are the conditions",
        "what are the steps",
        "ايام عمل",
        "يوم عمل",
        "ترجع الفلوس",
        "يرجعلي",
    ]
)
# Permission / obligation / limit statements that turn policy vocabulary into a claim.
_ASSERTIVE = _phrases(
    [
        "you can",
        "you cannot",
        "you can't",
        "you may",
        "you must",
        "you will",
        "you won't",
        "you need to",
        "you have to",
        "you are eligible",
        "you are not eligible",
        "you're eligible",
        "allowed",
        "not allowed",
        "free of charge",
        "no fee",
        "no fees",
        "no charge",
        "non-refundable",
        "non refundable",
        "is free",
        "are free",
        "covered",
        "not covered",
        "required",
        "within",
        "up to",
        "at least",
        "maximum",
        "minimum",
        "only if",
        "as long as",
        "guaranteed",
        "will be refunded",
        "will be charged",
        "تقدر",
        "تقدري",
        "تقدروا",
        "ينفع",
        "مينفعش",
        "ما ينفعش",
        "مسموح",
        "مش مسموح",
        "مجاني",
        "مجانا",
        "ببلاش",
        "من غير رسوم",
        "بدون رسوم",
        "مفيش رسوم",
        "لازم",
        "يحق",
        "يحقلك",
        "مستحق",
        "هترجعلك",
        "هيرجعلك",
        "هتسترد",
        "هتستردي",
        "مغطي",
        "مش مغطي",
        "خلال",
        "في حدود",
        "لحد",
        "حد اقصى",
        "على الاقل",
        "بشرط",
        "طالما",
    ]
)
_UNCERTAIN = _phrases(
    [
        "not sure",
        "can't confirm",
        "cannot confirm",
        "unable to confirm",
        "can not confirm",
        "don't have that information",
        "don't have this information",
        "no information",
        "couldn't find",
        "could not find",
        "مش متأكد",
        "مش متأكدة",
        "مقدرش أأكد",
        "مش قادر أأكد",
        "مش قادرة أأكد",
        "مش قادر اكد",
        "معنديش معلومة",
        "مش لاقي",
        "ملقتش",
        "مش هقدر أأكد",
        "مش قادر أأكدها",
    ]
)
_CLITICS = ("وبال", "فبال", "وال", "بال", "فال", "كال", "لل", "ال", "و", "ب", "ف", "ل")

_NUMBER_WORDS: dict[str, float] = {
    _norm(k): v
    for k, v in {
        # English
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
        "thirty": 30,
        "forty": 40,
        "fifty": 50,
        "sixty": 60,
        "seventy": 70,
        "eighty": 80,
        "ninety": 90,
        "hundred": 100,
        "thousand": 1000,
        "twice": 2,
        "half": 0.5,
        # Arabic (MSA + Egyptian); "ست" omitted (also "lady")
        "واحد": 1,
        "واحدة": 1,
        "اتنين": 2,
        "اثنين": 2,
        "اثنان": 2,
        "تلاتة": 3,
        "ثلاثة": 3,
        "تلات": 3,
        "ثلاث": 3,
        "اربعة": 4,
        "اربع": 4,
        "خمسة": 5,
        "خمس": 5,
        "ستة": 6,
        "سبعة": 7,
        "سبع": 7,
        "تمانية": 8,
        "ثمانية": 8,
        "تمان": 8,
        "ثمان": 8,
        "تسعة": 9,
        "تسع": 9,
        "عشرة": 10,
        "عشر": 10,
        "حداشر": 11,
        "اتناشر": 12,
        "تلتاشر": 13,
        "تلاتاشر": 13,
        "اربعتاشر": 14,
        "اربعطاشر": 14,
        "خمستاشر": 15,
        "خمسطاشر": 15,
        "ستاشر": 16,
        "سبعتاشر": 17,
        "سبعطاشر": 17,
        "تمنتاشر": 18,
        "تمانتاشر": 18,
        "تسعتاشر": 19,
        "عشرين": 20,
        "تلاتين": 30,
        "ثلاثين": 30,
        "اربعين": 40,
        "خمسين": 50,
        "ستين": 60,
        "سبعين": 70,
        "تمانين": 80,
        "ثمانين": 80,
        "تسعين": 90,
        "مية": 100,
        "ميت": 100,
        "مائة": 100,
        "مئة": 100,
        "ميتين": 200,
        "الف": 1000,
        "يومين": 2,
        "ساعتين": 2,
        "اسبوعين": 2,
        "شهرين": 2,
        "سنتين": 2,
        "مرتين": 2,
        "نص": 0.5,
    }.items()
}
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")


def _tokens(text: str) -> list[str]:
    return _norm(text).split()


def _stems(token: str) -> set[str]:
    out = {token}
    for clitic in _CLITICS:
        if token.startswith(clitic) and len(token) - len(clitic) >= 2:
            out.add(token[len(clitic) :])
    return out


def has_policy_vocabulary(text: str) -> bool:
    norm = _norm(text)
    if _POLICY_PHRASES.search(norm):
        return True
    return any(_stems(t) & _POLICY_TERMS for t in norm.split())


def is_policy_question(text: str) -> bool:
    """Does answering this caller turn require company policy / pricing / procedure facts?"""
    return bool(text and text.strip()) and has_policy_vocabulary(text)


def _canonical(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


# "في المية" / "بالمية" / "في المائة" mean "percent": the word must not be read as the number 100.
_PERCENT_WORDS = re.compile("(?:في|ب)\\s?ال(?:مي[ةه]|مائ[ةه]|مئ[ةه])|\\bpercent\\b|\\bper cent\\b", re.IGNORECASE)


def extract_numbers(text: str) -> set[str]:
    """Numbers stated in ``text`` (digits in any script, and common number words)."""
    norm = _PERCENT_WORDS.sub(" % ", normalize_for_search(text))
    found: set[str] = set()
    for m in _DIGITS.finditer(norm):
        raw = m.group(0)
        if "," in raw and re.fullmatch(r"\d{1,3}(,\d{3})+", raw):
            raw = raw.replace(",", "")
        for part in re.split(r"[,]", raw):
            try:
                found.add(_canonical(float(part)))
            except ValueError:
                continue
    for token in _tokens(norm):
        for stem in _stems(token):
            if stem in _NUMBER_WORDS:
                found.add(_canonical(_NUMBER_WORDS[stem]))
                break
    return found


def policy_ids(text: str) -> set[str]:
    return set(DEFAULT_POLICY_ID.findall(normalize_for_search(text).upper()))


def is_policy_claim(sentence: str) -> bool:
    if not has_policy_vocabulary(sentence):
        return False
    norm = _norm(sentence)
    return bool(extract_numbers(sentence) or policy_ids(sentence) or _ASSERTIVE.search(norm))


def is_uncertainty_statement(sentence: str) -> bool:
    return bool(_UNCERTAIN.search(_norm(sentence)))


_UNITS: dict[str, str] = {
    _norm(w): kind
    for kind, words in {
        "money": ("جنيه", "جنية", "جنيهات", "egp", "pound", "pounds"),
        "time": (
            "يوم",
            "ايام",
            "أيام",
            "يوما",
            "شهر",
            "شهور",
            "اشهر",
            "أشهر",
            "ساعه",
            "ساعة",
            "ساعات",
            "سنه",
            "سنة",
            "سنين",
            "اسبوع",
            "أسبوع",
            "day",
            "days",
            "month",
            "months",
            "hour",
            "hours",
            "year",
            "years",
            "week",
            "weeks",
        ),
        "percent": ("%",),
    }.items()
    for w in words
}


def _number_units(text: str) -> set[tuple[str, str]]:
    """(number, unit kind) for every number followed by a money / time / percent word."""
    tokens = _PERCENT_WORDS.sub(" % ", normalize_for_search(text)).replace("%", " % ").split()
    out: set[tuple[str, str]] = set()
    for i, token in enumerate(tokens[:-1]):
        values = extract_numbers(token)
        unit = next((_UNITS[s] for s in _stems(_norm(tokens[i + 1]) or tokens[i + 1]) if s in _UNITS), None)
        if values and unit:
            out |= {(v, unit) for v in values}
    return out


def _content_stems(text: str) -> list[set[str]]:
    return [_stems(t) for t in _tokens(text) if len(t) >= 3 and not t.isdigit()]


# A sentence restates the caller's record when at least this share of its content words come
# from one record snippet (and its figures appear there with the same units).
_RECORD_OVERLAP = 0.4


@dataclass(frozen=True, slots=True)
class GroundingVerdict:
    ok: bool
    reasons: tuple[str, ...] = ()


@dataclass
class GroundingGuard:
    evidence_numbers: set[str] = field(default_factory=set)
    evidence_ids: set[str] = field(default_factory=set)
    sources: list[str] = field(default_factory=list)
    context_numbers: set[str] = field(default_factory=set)  # tool results, tickets, caller statements
    # The caller's own records (tickets, business tool results), split into snippets. A sentence
    # that restates one of them is an account fact, not a company-policy claim.
    record_snippets: list[str] = field(default_factory=list)
    evidence_count: int = 0

    @property
    def has_evidence(self) -> bool:
        return self.evidence_count > 0

    def add_evidence(self, text: str, source: str) -> None:
        """Register a passage from a *confident* retrieval as speakable evidence."""
        self.evidence_count += 1
        self.evidence_numbers |= extract_numbers(text)
        self.evidence_ids |= policy_ids(text)
        if source and source not in self.sources:
            self.sources.append(source)

    def register_context(self, text: str, kind: str = "record") -> None:
        """Numbers grounded outside the knowledge base (they may be repeated back).

        ``kind="record"``: the caller's tickets / business tool results - also kept as snippets so
        sentences restating them pass as account facts. ``kind="caller"``: what the caller said -
        numbers only (a caller's claim about a fee is not a fact the agent may confirm).
        """
        if not text:
            return
        self.context_numbers |= extract_numbers(text)
        if kind == "record":
            for raw in re.split(r"[\n{}\[\]]|\",\s*\"", text):
                part = raw.strip(" \"',:")
                if len(_content_stems(part)) >= 2 and part not in self.record_snippets:
                    self.record_snippets.append(part)

    def restates_record(self, sentence: str) -> bool:
        """True when the sentence only repeats facts of the caller's own record: every figure is in
        one snippet with the same unit (money / time / percent), and most of its words come from it."""
        words = _content_stems(sentence)
        if not words:
            return False
        numbers, units = extract_numbers(sentence), _number_units(sentence)
        for snippet in self.record_snippets:
            if not numbers <= extract_numbers(snippet) or not units <= _number_units(snippet):
                continue
            vocab: set[str] = set().union(*_content_stems(snippet))
            shared = sum(1 for stems in words if stems & vocab)
            if shared >= 2 and shared / len(words) >= _RECORD_OVERLAP:
                return True
        return False

    def check(self, sentence: str) -> GroundingVerdict:
        if not is_policy_claim(sentence):
            return GroundingVerdict(True)
        numbers = extract_numbers(sentence)
        if not self.has_evidence:
            if is_uncertainty_statement(sentence) and not (numbers - self.context_numbers):
                return GroundingVerdict(True)
            if self.restates_record(sentence):
                return GroundingVerdict(True)  # e.g. "your service is suspended for the unpaid Home 250 bill"
            return GroundingVerdict(False, ("policy_claim_without_evidence",))
        reasons: list[str] = []
        unknown_ids = policy_ids(sentence) - self.evidence_ids
        if unknown_ids:
            reasons.append("unknown_policy_id:" + ",".join(sorted(unknown_ids)))
        unsupported = numbers - self.evidence_numbers - self.context_numbers
        if unsupported:
            reasons.append("unsupported_number:" + ",".join(sorted(unsupported)))
        return GroundingVerdict(not reasons, tuple(reasons))
