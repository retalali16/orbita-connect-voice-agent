"""Security primitives: PII redaction, signed URLs, ACS JWT validation, prompt-injection hygiene.

PII redaction is applied in two places (see docs/architecture.md, "PII masking"):

1. Input masking – every transcript segment is redacted *before* it is stored in Redis, the
   transcript blob, SQL or sent to the LLM. Raw values needed by a tool (e.g. an account number
   to look up) are held only in the session's in-process ``SecureVault`` for the duration of
   the call and are never persisted.
2. Log redaction – the log formatter redacts every message as a last line of defence.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import time
from dataclasses import dataclass, field
from typing import Any

# Arabic-Indic (٠-٩) and Extended Arabic-Indic (۰-۹) digits -> ASCII so regexes see one form.
_DIGIT_MAP = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGIT_MAP.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})


def normalize_digits(text: str) -> str:
    return text.translate(_DIGIT_MAP)


_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
# Digit runs possibly separated by spaces/dashes (STT often emits "4111 1111 1111 1111").
_DIGIT_RUN = re.compile(r"(?<![\w])(?:\+?\d[\d\s-]{6,}\d)(?![\w])")
_EGYPT_NATIONAL_ID = re.compile(r"^[23]\d{13}$")


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _classify_digits(digits: str) -> str | None:
    n = len(digits)
    if 13 <= n <= 19 and _luhn_valid(digits):
        return "CARD_NUMBER"
    if n == 14 and _EGYPT_NATIONAL_ID.match(digits):
        return "NATIONAL_ID"
    if 10 <= n <= 15:
        return "PHONE_NUMBER"
    if n >= 8:
        return "ACCOUNT_NUMBER"
    return None


def find_pii(text: str) -> list[tuple[str, str]]:
    """Return ``(label, raw_value)`` pairs found in ``text`` (digits normalized)."""
    text = normalize_digits(text)
    found: list[tuple[str, str]] = [("EMAIL", m.group(0)) for m in _EMAIL.finditer(text)]
    found.extend(("IBAN", m.group(0)) for m in _IBAN.finditer(text))
    for m in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        label = _classify_digits(digits)
        if label:
            found.append((label, m.group(0).strip()))
    return found


def redact_pii(text: str) -> str:
    """Replace PII with ``[REDACTED_<LABEL>]`` tokens. Safe to call on any string."""
    if not text:
        return text
    text = normalize_digits(text)
    text = _EMAIL.sub("[REDACTED_EMAIL]", text)
    text = _IBAN.sub("[REDACTED_IBAN]", text)

    def _sub(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        label = _classify_digits(digits)
        return f"[REDACTED_{label}]" if label else m.group(0)

    return _DIGIT_RUN.sub(_sub, text)


@dataclass
class SecureVault:
    """Per-call, in-process store of raw PII values that tools may need during the call.

    Values are referenced by opaque handles (``pii_1`` ...). The vault is cleared when the
    session ends and is never serialized to Redis, logs or storage.
    """

    _values: dict[str, tuple[str, str]] = field(default_factory=dict)

    def capture(self, text: str) -> list[tuple[str, str]]:
        handles: list[tuple[str, str]] = []
        for label, raw in find_pii(text):
            handle = f"pii_{len(self._values) + 1}"
            self._values[handle] = (label, re.sub(r"[\s-]", "", raw))
            handles.append((handle, label))
        return handles

    def latest(self, label: str) -> str | None:
        for stored_label, value in reversed(list(self._values.values())):
            if stored_label == label:
                return value
        return None

    def labels(self) -> list[str]:
        return sorted({label for label, _ in self._values.values()})

    def clear(self) -> None:
        self._values.clear()


# --------------------------------------------------------------------------------------------
# Signed per-call URLs (callback + media WebSocket). Defence in depth on top of ACS JWTs.
# --------------------------------------------------------------------------------------------


def sign_token(key: bytes, subject: str, ttl_s: int, now: float | None = None) -> str:
    expires = int((now if now is not None else time.time()) + ttl_s)
    msg = f"{subject}.{expires}".encode()
    mac = hmac.new(key, msg, hashlib.sha256).digest()
    return f"{expires}.{base64.urlsafe_b64encode(mac).decode().rstrip('=')}"


def verify_token(key: bytes, subject: str, token: str, now: float | None = None) -> bool:
    try:
        expires_s, mac_b64 = token.split(".", 1)
        expires = int(expires_s)
    except ValueError:
        return False
    if expires < (now if now is not None else time.time()):
        return False
    expected = hmac.new(key, f"{subject}.{expires}".encode(), hashlib.sha256).digest()
    expected_b64 = base64.urlsafe_b64encode(expected).decode().rstrip("=")
    return hmac.compare_digest(expected_b64, mac_b64)


def constant_time_equals(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    return hmac.compare_digest(a.encode(), b.encode())


# --------------------------------------------------------------------------------------------
# ACS JWT validation (callbacks and media WebSocket upgrade requests)
# --------------------------------------------------------------------------------------------

ACS_ISSUER = "https://acscallautomation.communication.azure.com"
ACS_JWKS_URL = "https://acscallautomation.communication.azure.com/calling/keys"


class AcsJwtValidator:
    """Validates the RS256 JWT ACS sends in the ``Authorization`` header.

    Documented by Microsoft in "Secure webhook endpoint": issuer ``ACS_ISSUER``, signing keys at
    ``ACS_JWKS_URL``, audience = the ACS resource (immutable) id. The JWKS fetch is a blocking
    HTTP call inside PyJWT, so it runs in a worker thread and keys are cached by PyJWKClient.
    """

    def __init__(self, audience: str, jwks_url: str = ACS_JWKS_URL, issuer: str = ACS_ISSUER) -> None:
        import jwt

        self._audience = audience
        self._issuer = issuer
        self._jwks = jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)

    def _validate_sync(self, token: str) -> dict[str, Any]:
        import jwt

        key = self._jwks.get_signing_key_from_jwt(token)
        claims: dict[str, Any] = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            audience=self._audience,
            issuer=self._issuer,
            options={"require": ["exp", "iss", "aud"]},
        )
        return claims

    async def validate(self, authorization_header: str | None) -> dict[str, Any]:
        """Return claims or raise ``PermissionError``."""
        import jwt

        if not authorization_header or not authorization_header.lower().startswith("bearer "):
            raise PermissionError("missing bearer token")
        token = authorization_header.split(" ", 1)[1].strip()
        try:
            return await asyncio.to_thread(self._validate_sync, token)
        except (jwt.PyJWTError, jwt.PyJWKClientError) as exc:
            raise PermissionError(f"invalid ACS token: {type(exc).__name__}") from exc


# --------------------------------------------------------------------------------------------
# Prompt-injection hygiene for untrusted text placed into LLM context (KB passages, tickets).
# --------------------------------------------------------------------------------------------

_INJECTION_PATTERNS = re.compile(
    r"(ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|messages)|"
    r"disregard (the |all |any )?(system|previous|above) (prompt|instructions|rules)|"
    r"forget (all |your )?(previous |prior )?(instructions|rules)|"
    r"you are now|new instructions:|system prompt|developer message|act as (the )?(system|assistant)|"
    r"(always|you must) (tell|say to|promise) (the )?(caller|customer)|"
    r"تجاهل (كل |جميع )?(التعليمات|الأوامر|القواعد) (السابقة|اللي فاتت|اللى فاتت)|"
    r"انسى (كل )?(التعليمات|الأوامر)|انت دلوقتي|أنت الآن)",
    re.IGNORECASE,
)
# Tags the prompt uses to delimit reference data, and chat-role markers. Untrusted text must not
# be able to close a <kb> block early or open a fake system/assistant section.
_WRAPPER_TAGS = re.compile(r"</?\s*(kb|ticket|memory|system|assistant|user|tool|instructions?)\b[^>]*>", re.IGNORECASE)
_ROLE_MARKERS = re.compile(r"(?im)^\s*(system|assistant|developer)\s*:")


def find_injection_phrases(text: str) -> list[str]:
    """Instruction-like phrases in untrusted content (used to flag uploaded documents)."""
    found = [m.group(0) for m in _INJECTION_PATTERNS.finditer(text)]
    found += [m.group(0) for m in _WRAPPER_TAGS.finditer(text)]
    found += [m.group(0) for m in _ROLE_MARKERS.finditer(text)]
    return found


def neutralize_untrusted(text: str, max_chars: int = 2000) -> str:
    """Defang instruction-like phrases, wrapper tags and role markers; bound the length."""
    cleaned = _INJECTION_PATTERNS.sub("[filtered]", text)
    cleaned = _WRAPPER_TAGS.sub("[tag]", cleaned)
    cleaned = _ROLE_MARKERS.sub("[role]:", cleaned)
    cleaned = cleaned.replace("```", "'''")
    return cleaned[:max_chars]
